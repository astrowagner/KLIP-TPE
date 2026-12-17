"""KLIP and ADI engine: frame selection, angle-aware binning, high-pass filtering, annular KLIP,
derotation and noise-weighted combination.

Cubes are ``(n, ny, nx)`` for n frames of ny by nx pixels, and images ``(ny, nx)``.  The star is
at ``((nx-1)/2, (ny-1)/2)``, angles are in degrees, and rotations are counter-clockwise with x to
the right and y up.

Notes
-----
These routines succeed the IDL predecessor's ``multiklip.pro``, ``get_klip_basis_new.pro`` and
the processing chain of ``reduce_near_2.pro``.  That code rotates with IDL's ``rot(img, a)``,
which turns clockwise by ``a``, so its ``rot(img, -a)`` is :func:`rotate_ccw` ``(img, a)``.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

__all__ = ["frame_selection_mask", "bin_frames", "bin_groups", "bin_by_groups", "bin_angles", "bin_values",
           "highpass", "highpass_stack", "destripe", "rotate_ccw", "rotate_ccw_many", "derotate",
           "coverage_map", "group_mean", "group_bounds", "bins_with_data", "rotation_backend", "set_rotation_backend",
           "rotation_info",
           "nw_ang_comb", "nw_ang_comb_ref", "klip_basis", "zone_indices", "klip_annular", "klip_fm_zone",
           "arcdist_deg", "reference_mask", "unwrap_angles", "eig_floor", "EIG_TOL_IDL", "KLIPParams",
           "MEAN_SUBS", "check_mean_sub", "mean_flags", "mean_sub_of"]


# ----------------------------------------------------------------------------
# frame blocks on the job's threads
# ----------------------------------------------------------------------------
#: float64 bytes one block of frames may take per temporary array: about 5 frames of
#: 150 x 150, which stays in cache (larger blocks ran slower than frame by frame)
BLOCK_BYTES = 1_000_000


def frame_blocks(n: int, threads: int = 1, frame_px: int = 0) -> List[Tuple[int, int]]:
    """Split n frames into contiguous blocks for worker threads.

    Use it with :func:`run_blocks`.  There are two blocks per thread, and no block's float64 copy
    exceeds :data:`BLOCK_BYTES`, so a block stays in the CPU cache.

    Parameters
    ----------
    n : int
        Number of frames.  0 or less gives no blocks.
    threads : int, default 1
        Number of threads the blocks will run on.  1 gives one block unless ``frame_px`` caps its
        size.
    frame_px : int, default 0
        Number of pixels in one frame, which caps a block's size.  0 sets no cap.

    Returns
    -------
    blocks : list of tuple of int
        The ``(lo, hi)`` frame ranges, ``lo`` included and ``hi`` excluded, in order and covering
        all n frames.
    """
    n = int(n)
    if n <= 0:
        return []
    k = 1 if threads <= 1 else min(n, 2 * int(threads))
    if frame_px > 0:
        k = max(k, -(-n * int(frame_px) * 8 // BLOCK_BYTES))
    k = min(k, n)
    edges = np.linspace(0, n, k + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def run_blocks(fn, blocks: Sequence[Tuple[int, int]], threads: int = 1) -> None:
    """Call ``fn(lo, hi)`` for every block of frames, on the given number of threads.

    The threads come from the process-wide pool (:func:`klip_tpe.parallel.target_pool`).  Each
    block must write only its own frames.

    Parameters
    ----------
    fn : callable
        Function called as ``fn(lo, hi)`` for frames ``lo`` to ``hi - 1``.  Its return value is
        ignored.
    blocks : sequence of tuple of int
        The ``(lo, hi)`` frame ranges, as :func:`frame_blocks` gives them.
    threads : int, default 1
        Number of threads.  1 runs the blocks in turn in the calling thread.
    """
    blocks = list(blocks)
    if int(threads) <= 1 or len(blocks) <= 1:
        for lo, hi in blocks:
            fn(lo, hi)
        return
    from .parallel import target_pool
    list(target_pool(int(threads)).map(lambda b: fn(*b), blocks))


# ----------------------------------------------------------------------------
# angles on one branch
# ----------------------------------------------------------------------------
def unwrap_angles(angles) -> np.ndarray:
    """Put a sequence's angles on one continuous branch, by whole turns.

    Parallactic and roll angles are often stored in (-180, 180] or [0, 360), so a sequence that
    crosses the branch cut reads as two groups about 360 degrees apart.  The frame selection, the
    binning and the rotation a sequence spans all take differences of the angles as they are, so
    such a sequence must come onto one branch first.  The angles are cut at the largest gap round
    the circle and each moves by a whole number of turns, which changes no derotation.

    Parameters
    ----------
    angles : array_like, shape (n,)
        The angles, in degrees, in any order.  A NaN stays where it is.

    Returns
    -------
    unwrapped : ndarray, shape (n,)
        The angles in float64, each equal to its input modulo 360.  The input's values come back
        when they span less than 180 degrees, where no cut can lie inside them, and the first
        finite angle always keeps its value.

    Notes
    -----
    Two frames whose stored angles differ by less than 180 degrees differ by the same on the
    circle, so a sequence spanning less than half a turn needs nothing.  Past that, the largest gap
    is where the sequence does not go: a sequence through the cut at +-180 or 0/360 has it at the
    far side of the circle from the cut.
    """
    a = np.array(angles, dtype=float)
    fin = np.isfinite(a)
    if int(fin.sum()) < 2:
        return a
    v = a[fin]
    if float(np.ptp(v)) < 180.0:
        return a
    s = np.sort(np.mod(v, 360.0))
    gaps = np.diff(np.concatenate([s, s[:1] + 360.0]))
    start = s[(int(np.argmax(gaps)) + 1) % s.size]          # the first angle past the largest gap
    b = np.mod(v - start, 360.0) + start
    b += 360.0 * np.round((v[0] - b[0]) / 360.0)             # the first frame keeps its value
    a[fin] = b
    return a


# ----------------------------------------------------------------------------
# frame selection (near2_framesel)
# ----------------------------------------------------------------------------
def frame_selection_mask(nf: int, tags: Optional[Dict[str, np.ndarray]], corr_thresh: Optional[float],
                         noise_max: Optional[float], coronoise_max: Optional[float],
                         bin_: int, k_klip: int) -> np.ndarray:
    """Choose the frames to keep from per-frame quality tags.

    A frame is kept when its correlation is at least ``corr_thresh``, its background noise at most
    ``noise_max`` times the mean, and its residual noise at most ``coronoise_max`` times the mean.
    A NaN tag does not reject a frame.  The cut is skipped, keeping every frame, when it would keep
    fewer than ``max(bin_ * k_klip, 3)`` frames or reject none.

    Parameters
    ----------
    nf : int
        Number of frames.
    tags : dict of str to ndarray, or None
        Per-frame tags of length ``nf``: ``"corrs"`` (correlation with the reference PSF),
        ``"noises"`` (background noise) and ``"coronoise"`` (coronagraphic or PSF-fit residual
        noise).  None, or ``"corrs"`` missing or of another length, keeps every frame.
    corr_thresh : float or None
        Minimum correlation a frame needs.  None keeps every frame.
    noise_max : float or None
        Maximum background noise, as a multiple of the mean of ``tags["noises"]``.  None applies no
        background-noise cut.
    coronoise_max : float or None
        Maximum residual noise, as a multiple of the mean of ``tags["coronoise"]``.  None applies no
        residual-noise cut.
    bin_ : int
        Temporal binning factor that follows, used only in the floor on the frames kept.
    k_klip : int
        Number of KL modes the reduction uses, used only in the floor on the frames kept.

    Returns
    -------
    keep : ndarray of bool, shape (nf,)
        True for each frame to keep.
    """
    keep = np.ones(nf, bool)
    if not tags or corr_thresh is None:
        return keep
    corrs = np.asarray(tags.get("corrs", []), float)
    if corrs.size != nf:
        return keep
    keep &= corrs >= float(corr_thresh)
    for key, thr in (("noises", noise_max), ("coronoise", coronoise_max)):
        v = tags.get(key)
        if v is None or thr is None:
            continue
        v = np.asarray(v, float)
        if v.size == nf:
            keep &= (v <= float(thr) * np.nanmean(v)) | ~np.isfinite(v)
    nw = int(keep.sum())
    minkeep = max(int(round(max(bin_, 1))) * int(round(max(k_klip, 1))), 3)
    if nw < minkeep or nw == nf or nw == 0:
        return np.ones(nf, bool)
    return keep


# ----------------------------------------------------------------------------
# angle-aware temporal binning
# ----------------------------------------------------------------------------
#: what the binning does with a last bin of fewer than half ``bin`` frames (:func:`bin_groups`): "keep" it,
#: as the IDL predecessor does, or "fold" it into the bin before it, or share their frames evenly, where the
#: angle limit allows
BIN_TAILS = ("keep", "fold")


def check_bin_tail(tail: Optional[str]) -> str:
    """Return a rule for the last bin, checked.

    Parameters
    ----------
    tail : str or None
        "keep" or "fold" (:data:`BIN_TAILS`), any case.  None or empty is "keep".

    Returns
    -------
    tail : str
        The rule, in lower case.

    Raises
    ------
    ValueError
        If the rule is neither.
    """
    t = str(tail or "keep").strip().lower()
    if t not in BIN_TAILS:
        raise ValueError(f"bin_tail is one of {BIN_TAILS}, not {tail!r}")
    return t


def _bin_groups(angles: np.ndarray, bin_: int, dth_max: float, tail: str = "keep") -> np.ndarray:
    """Number the frames into bins of consecutive frames, the work of :func:`bin_groups`.

    A bin closes when it holds ``bin_`` frames or when the next frame would widen its span of
    parallactic angle past ``dth_max``.  The frames left at the end make a last bin of fewer frames, a
    noisier frame that enters every target's model as a reference.  Under ``tail="fold"`` a last bin of
    fewer than half ``bin_`` frames joins the bin before it, where their span of parallactic angle stays
    within ``dth_max``.  Where it does not, the two bins' frames make two bins of even size, where each
    keeps within it, and otherwise, as across a gap in the sequence, the short bin stays.  On NOMIC's
    Procyon_4 frames a last bin of 4 frames beside 24 of 16 nearly doubled the large-scale structure of
    an annulus' image, as dropping 4 frames at either end showed (a user's note of 2026-12-14).

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles of the n frames in time order, in degrees.
    bin_ : int
        Maximum number of frames in a bin.
    dth_max : float
        Maximum span of parallactic angle in a bin, in degrees.
    tail : {"keep", "fold"}, default "keep"
        What becomes of a last bin of fewer than half ``bin_`` frames (:data:`BIN_TAILS`).

    Returns
    -------
    grp : ndarray of int, shape (n,)
        Bin number of each frame, counting from 0.
    """
    grp = np.zeros(angles.size, int)
    g, cnt = 0, 0
    amn = amx = angles[0] if angles.size else 0.0
    for ii in range(angles.size):
        if cnt == 0:
            amn = amx = angles[ii]
        else:
            tmn, tmx = min(amn, angles[ii]), max(amx, angles[ii])
            if cnt >= bin_ or (tmx - tmn) > dth_max:
                g += 1
                cnt = 0
                amn = amx = angles[ii]
            else:
                amn, amx = tmn, tmx
        grp[ii] = g
        cnt += 1
    if tail == "fold" and g > 0 and 2 * cnt < bin_:
        # a last bin of cnt frames joins the bin before it where the angle limit allows, else the two bins'
        # frames make two even bins where each keeps within it
        both = np.flatnonzero(grp >= g - 1)
        ab = angles[both]
        h = (both.size + 1) // 2
        if float(ab.max() - ab.min()) <= dth_max:
            grp[both] = g - 1
        elif float(np.ptp(ab[:h])) <= dth_max and float(np.ptp(ab[h:])) <= dth_max:
            grp[both[:h]], grp[both[h:]] = g - 1, g
    return grp


def bin_angles(angles: np.ndarray, bin_: int, dth_max_deg: float, tail: str = "keep") -> np.ndarray:
    """Compute the mean parallactic angle of each bin of the angle-aware binning.

    Use it to count the references a binning leaves without binning any frames.  The angles are
    those :func:`bin_frames` computes before it drops the bins without data.

    Parameters
    ----------
    angles : ndarray
        Parallactic angles of the frames in time order, in degrees.
    bin_ : int
        Maximum number of frames per bin.  1 or less returns a copy of ``angles``.
    dth_max_deg : float
        Maximum span of parallactic angle in a bin, in degrees.
    tail : {"keep", "fold"}, default "keep"
        What becomes of a last bin of fewer than half ``bin_`` frames (:func:`bin_groups`).

    Returns
    -------
    bin_angles : ndarray
        Mean parallactic angle of each bin, in degrees.
    """
    angles = np.asarray(angles, float)
    b = int(round(max(bin_, 1)))
    if b <= 1 or angles.size == 0:
        return angles.copy()
    grp = _bin_groups(angles, b, dth_max_deg, check_bin_tail(tail))
    ng = grp.max() + 1
    return np.bincount(grp, weights=angles, minlength=ng) / np.bincount(grp, minlength=ng)


def bin_groups(angles: np.ndarray, bin_: int, dth_max_deg: float, tail: str = "keep") -> np.ndarray:
    """Assign each frame its bin number in the angle-aware binning.

    A bin holds at most ``bin_`` consecutive frames and closes early when the next frame would widen
    its span of parallactic angle past ``dth_max_deg``.  Under ``tail="fold"`` a last bin of fewer than
    half ``bin_`` frames joins the bin before it where the angle limit allows, which then holds up to one
    and a half times ``bin_``, or else shares the two bins' frames evenly with it (:func:`_bin_groups`).  Use
    it with :func:`bin_by_groups` to bin a second cube of the same frames as :func:`bin_frames` binned the
    first.

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles of the n frames in time order, in degrees.
    bin_ : int
        Maximum number of frames per bin.  1 or less puts every frame in a bin of its own.
    dth_max_deg : float
        Maximum span of parallactic angle in a bin, in degrees.
    tail : {"keep", "fold"}, default "keep"
        What becomes of a last bin of fewer than half ``bin_`` frames (:data:`BIN_TAILS`).

    Returns
    -------
    grp : ndarray of int, shape (n,)
        Bin number of each frame, counting from 0.
    """
    angles = np.asarray(angles, float)
    b = int(round(max(bin_, 1)))
    if b <= 1:
        return np.arange(angles.size)
    return _bin_groups(angles, b, dth_max_deg, check_bin_tail(tail))


def group_mean(frames: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Average the frames of one bin, as :func:`bin_by_groups` does.

    Parameters
    ----------
    frames : ndarray, shape (m, ny, nx)
        The bin's m frames, ny by nx pixels each.
    dtype : numpy dtype, default numpy.float32
        Precision of the sum and the mean.

    Returns
    -------
    mean : ndarray, shape (ny, nx)
        Mean frame.  A bin of one frame gives that frame itself, not a copy.
    """
    if frames.shape[0] > 1:
        return frames.mean(axis=0, dtype=None if np.dtype(dtype) == np.float32 else dtype)
    return frames[0]


def group_bounds(grp: np.ndarray) -> np.ndarray:
    """Find where each bin starts, from the frames' bin numbers.

    Parameters
    ----------
    grp : ndarray of int, shape (n,)
        Bin number of each of the n frames, as :func:`bin_groups` gives it.  The numbers must not
        decrease along the frames.

    Returns
    -------
    starts : ndarray of int
        ``[s_0, s_1, ..., n]``, the first frame of each bin and then n, so bin ``g`` holds frames
        ``s_g`` to ``s_(g+1) - 1``.  ``[0]`` when there are no frames.

    Raises
    ------
    ValueError
        If the bin numbers decrease somewhere.
    """
    grp = np.asarray(grp)
    if grp.size == 0:
        return np.zeros(1, int)
    if np.any(np.diff(grp) < 0):
        raise ValueError("bin groups must run along the frames")
    starts = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    return np.r_[starts, grp.size].astype(int)


def bin_by_groups(cube: np.ndarray, grp: np.ndarray, threads: int = 1, dtype=np.float32) -> np.ndarray:
    """Average the frames of each bin into one frame.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames, ny by nx pixels each.
    grp : ndarray of int, shape (n,)
        Bin number of each frame, as :func:`bin_groups` gives it.
    threads : int, default 1
        Number of threads the bins are spread over.
    dtype : numpy dtype, default numpy.float32
        Precision of the means.  float64 keeps frames that still carry a large background accurate.

    Returns
    -------
    binned : ndarray, shape (nbin, ny, nx)
        Mean frame of each of the nbin bins, in ``dtype``.
    """
    ng = int(grp.max()) + 1 if grp.size else 0
    bc = np.empty((ng,) + cube.shape[1:], dtype)

    def block(lo, hi):
        for g in range(lo, hi):
            w = np.flatnonzero(grp == g)
            bc[g] = group_mean(cube[w], dtype)
    run_blocks(block, frame_blocks(ng, threads), threads)
    return bc


def bins_with_data(bc: np.ndarray) -> np.ndarray:
    """Find the frames that hold data, those with a pixel that is neither NaN nor 0.

    The binning drops the frames that hold none.  The test looks at the pixels rather than the
    frame's sum, since a high-passed frame can sum to exactly 0 in float32.

    Parameters
    ----------
    bc : ndarray, shape (n, ny, nx)
        The n binned frames, ny by nx pixels each.

    Returns
    -------
    has_data : ndarray of bool, shape (n,)
        True for each frame with data.

    Notes
    -----
    Until 2026-11-10 the test was the frame's ``nansum``, as the IDL predecessor
    (``reduce_near_2.pro`` L1747-1761, ``bads``) tests its ``total``.  On one ALES search
    a bin's sum landed on 0 in 1 draw of 3000, and the injected cube lost a bin the clean cube kept.
    """
    out = np.zeros(len(bc), bool)
    for i, f in enumerate(bc):
        f = np.asarray(f)
        out[i] = bool(np.any(f[~np.isnan(f)] != 0))
    return out


def bin_frames(cube: np.ndarray, angles: np.ndarray, bin_: int, dth_max_deg: float,
               return_groups: bool = False, threads: int = 1, then=None, dtype=np.float32, bkeep=None,
               tail: str = "keep"):
    """Average consecutive frames into bins, then drop the bins without data.

    A bin holds at most ``bin_`` frames and closes early when the next frame would widen its span of
    parallactic angle past ``dth_max_deg``.  Use it to cut the number of frames before KLIP.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames in time order, ny by nx pixels each.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    bin_ : int
        Maximum number of frames per bin.  1 or less keeps every frame, as float32.
    dth_max_deg : float
        Maximum span of parallactic angle in a bin, in degrees.
    return_groups : bool, default False
        Whether to also return each frame's bin number and the mask of the bins kept, to bin a
        second cube of the same frames the same way.
    threads : int, default 1
        Number of threads the bins are spread over.
    then : callable or None, default None
        Function applied to the binned cube before the bins without data are found, such as a
        high-pass filter.
    dtype : numpy dtype, default numpy.float32
        Precision of the bin means.
    bkeep : ndarray of bool or None, default None
        Bins to keep in place of the test for data, such as those another cube of the same frames
        kept.  None keeps the bins with data (:func:`bins_with_data`).
    tail : {"keep", "fold"}, default "keep"
        What becomes of a last bin of fewer than half ``bin_`` frames (:func:`bin_groups`).

    Returns
    -------
    binned : ndarray, shape (nkeep, ny, nx)
        The nkeep bins kept.
    binned_angles : ndarray, shape (nkeep,)
        Mean parallactic angle of each bin kept, in degrees.
    grp : ndarray of int, shape (n,)
        [return_groups=True] Bin number of each input frame.
    keep : ndarray of bool
        [return_groups=True] True for each bin kept, one value per bin before the drop.

    Raises
    ------
    ValueError
        If ``bkeep`` does not have one value per bin.
    """
    angles = np.asarray(angles, float)
    grp = bin_groups(angles, bin_, dth_max_deg, tail)
    if int(round(max(bin_, 1))) <= 1:
        bc, ba = np.asarray(cube, np.float32), angles.copy()
    else:
        bc = bin_by_groups(cube, grp, threads=threads, dtype=dtype)
        ng = grp.max() + 1
        ba = np.bincount(grp, weights=angles, minlength=ng) / np.bincount(grp, minlength=ng)
    if then is not None:
        bc = then(bc)
    if bkeep is None:
        keep = bins_with_data(bc)
    else:
        keep = np.asarray(bkeep, bool)
        if keep.shape != (bc.shape[0],):
            raise ValueError(f"bkeep has {keep.size} bins, the binning {bc.shape[0]}")
    if return_groups:
        return bc[keep], ba[keep], grp, keep
    return bc[keep], ba[keep]


def bin_values(values: np.ndarray, grp: np.ndarray, bin_: int) -> np.ndarray:
    """Average a per-frame quantity over the bins, as :func:`bin_frames` averages the angles.

    Use it for each frame's true north, so a bin is derotated by its mean angle plus its mean north.
    The result has one value per bin before the bins without data are dropped, so index it with the
    ``keep`` that :func:`bin_frames` returns.

    Parameters
    ----------
    values : ndarray, shape (n,)
        The quantity's value for each of the n frames.
    grp : ndarray of int, shape (n,)
        Bin number of each frame.
    bin_ : int
        Binning factor.  1 or less returns a copy of ``values``.

    Returns
    -------
    means : ndarray
        Mean value of each bin.
    """
    v = np.asarray(values, float)
    if int(round(max(bin_, 1))) <= 1:
        return v.copy()
    ng = int(np.asarray(grp).max()) + 1
    return np.bincount(grp, weights=v, minlength=ng) / np.bincount(grp, minlength=ng)


# ----------------------------------------------------------------------------
# spatial high-pass (the unsharp mask the IDL predecessor makes with smooth())
# ----------------------------------------------------------------------------
def highpass(img: np.ndarray, width: int, nan_aware: bool = False) -> np.ndarray:
    """Subtract a boxcar-smoothed copy of an image from it, an unsharp mask.

    It removes structure wider than about ``width`` pixels, such as the stellar halo, before KLIP.
    The boxcar width is made odd, and the pixels within ``width // 2`` of the edges come out 0.

    Parameters
    ----------
    img : ndarray, shape (ny, nx) or (n, ny, nx)
        One image, or a stack of n images filtered one by one.
    width : int
        Width of the boxcar in pixels, raised by one when even.  1 or less returns the input
        unfiltered, as float32.
    nan_aware : bool, default False
        Whether to leave NaN pixels out of the boxcar average.  False lets a NaN spread through the
        average around it, and either way a NaN pixel stays NaN.

    Returns
    -------
    filtered : ndarray
        Filtered image, the shape of ``img``, in float32.
    """
    w = int(width)
    if w <= 1:
        return np.asarray(img, np.float32)
    return _highpass_frames(img, w, nan_aware)


def _highpass_frames(img: np.ndarray, width: int, nan_aware: bool) -> np.ndarray:
    """Filter one frame or a block of frames as :func:`highpass` does.

    Parameters
    ----------
    img : ndarray, shape (ny, nx) or (n, ny, nx)
        One frame, or a block of n frames filtered one by one.
    width : int
        Width of the boxcar in pixels, at least 2, raised by one when even.
    nan_aware : bool
        Whether to leave NaN pixels out of the boxcar average.

    Returns
    -------
    filtered : ndarray
        Filtered frame or frames, the shape of ``img``, in float32.
    """
    w = int(width)
    if w % 2 == 0:
        w += 1
    img = np.asarray(img, np.float64)
    size = (1,) * (img.ndim - 2) + (w, w)
    if nan_aware:
        fin = np.isfinite(img)
        num = ndimage.uniform_filter(np.where(fin, img, 0.0), size, mode="constant")
        den = ndimage.uniform_filter(fin.astype(float), size, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            sm = np.where(den > 0, num / den, np.nan)
    else:
        sm = ndimage.uniform_filter(img, size, mode="constant")
    h = w // 2
    out = img - sm
    out[..., :h, :] = 0.0
    out[..., -h:, :] = 0.0
    out[..., :, :h] = 0.0
    out[..., :, -h:] = 0.0
    # NaN pixels stay NaN (smooth without /nan propagates them anyway)
    out[~np.isfinite(img)] = np.nan
    return out.astype(np.float32)


def highpass_stack(cube: np.ndarray, width: int, nan_aware: bool = False, threads: int = 1) -> np.ndarray:
    """Apply :func:`highpass` to every frame of a cube, spread over threads.

    The frames are filtered a block at a time so the threads can run at once.  Each frame comes out
    as :func:`highpass` gives it.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames, ny by nx pixels each.
    width : int
        Width of the boxcar in pixels.  1 or less returns the cube unfiltered, as float32.
    nan_aware : bool, default False
        Whether to leave NaN pixels out of the boxcar average.
    threads : int, default 1
        Number of threads.

    Returns
    -------
    filtered : ndarray, shape (n, ny, nx)
        Filtered cube, in float32.
    """
    cube = np.asarray(cube)
    if int(width) <= 1:
        return np.asarray(cube, np.float32)
    out = np.empty(cube.shape, np.float32)
    if cube.shape[0] == 0:
        return out

    def block(lo, hi):
        out[lo:hi] = _highpass_frames(cube[lo:hi], width, nan_aware)
    run_blocks(block, frame_blocks(cube.shape[0], threads, int(np.prod(cube.shape[1:]))), threads)
    return out


# ----------------------------------------------------------------------------
# row / column destriping (reduce_near_2 L1672-1677: destripe(img, 90) then destripe(img, 0))
# ----------------------------------------------------------------------------
def destripe(img: np.ndarray, angle_deg: float, clip_level: float = 0.0, max_iter: int = 5) -> np.ndarray:
    """Subtract a robust offset from every column or row of an image.

    Use it to remove detector stripes.  With ``angle_deg`` 90 each column loses the median of its
    finite pixels, with 0 each row.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image.  NaN pixels stay NaN.
    angle_deg : float
        Direction of the stripes in degrees, 90 for columns and 0 for rows.  Other multiples of 90
        map onto these, and any other angle raises ValueError.
    clip_level : float, default 0.0
        Clipping threshold in sigma, 1.4826 times the median absolute deviation, for leaving bright
        pixels out of a stripe's median.  0 takes the plain median.
    max_iter : int, default 5
        Maximum number of clipping rounds when ``clip_level`` is positive.

    Returns
    -------
    destriped : ndarray, shape (ny, nx)
        Destriped image, in float32.

    Notes
    -----
    The IDL predecessor (``reduce_near_2.pro`` L1672-1677) calls a ``destripe.pro`` that was not
    available.  This is the standard robust median destriper it is assumed to be.
    """
    img = np.asarray(img, np.float64)
    a = float(angle_deg) % 180.0
    if abs(a - 90.0) < 1e-6:
        axis = 0            # per column: median over rows
    elif a < 1e-6:
        axis = 1            # per row: median over columns
    else:
        raise ValueError("destripe: only angles of 0 or 90 degrees are supported")
    work = img.copy()
    with np.errstate(all="ignore"):
        med = np.nanmedian(work, axis=axis, keepdims=True)
        if clip_level > 0:
            for _ in range(int(max_iter)):
                dev = np.abs(work - med)
                mad = np.nanmedian(dev, axis=axis, keepdims=True) * 1.4826
                bad = dev > clip_level * np.where(mad > 0, mad, np.inf)
                if not bad.any():
                    break
                work = np.where(bad, np.nan, work)
                new = np.nanmedian(work, axis=axis, keepdims=True)
                new = np.where(np.isfinite(new), new, med)
                if np.allclose(new, med, equal_nan=True):
                    med = new
                    break
                med = new
    med = np.where(np.isfinite(med), med, 0.0)
    return (img - med).astype(np.float32)


# ----------------------------------------------------------------------------
# rotation
# ----------------------------------------------------------------------------
#: How NaN input pixels enter the bilinear stencil of :func:`rotate_ccw`.
#: ``"zero"`` (default) reproduces the IDL predecessor's ``rot(img, -a, /interp)`` as measured
#: on its NEAR production images: a NaN neighbor contributes 0, so a pixel whose stencil is partly
#: outside the KLIP zone is damped toward 0 instead of dropped (the zone rim stays
#: smooth, ~1 px of "coverage" is gained at the rim); the output is NaN only where no
#: finite input pixel contributes.  ``"propagate"`` NaNs any pixel whose stencil touches
#: a NaN (strict; gives a noisy 1-2 px rim of few-frame coverage after derotation).
ROT_NAN_MODE = "zero"

#: the libraries :func:`rotate_ccw` can rotate with, bilinearly either way
ROTATION_BACKENDS = ("auto", "scipy", "opencv")
_ROT: Dict[str, Any] = {"backend": None, "cv2": None, "why": "", "checked": False}


def _cv_warp(cv2, img: np.ndarray, ca: float, sa: float) -> np.ndarray:
    """Rotate an image with OpenCV's bilinear ``warpAffine``, sampling where :func:`_rotation_coords` does.

    Parameters
    ----------
    cv2 : module
        The imported OpenCV module.
    img : ndarray, shape (ny, nx)
        Image without NaN pixels, which the callers replace.
    ca : float
        Cosine of the rotation angle.
    sa : float
        Sine of the rotation angle.

    Returns
    -------
    rotated : ndarray, shape (ny, nx)
        Rotated image, in float64.  Pixels whose sample falls outside the image are 0.
    """
    ny, nx = img.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    M = np.array([[ca, sa, cx - ca * cx - sa * cy], [-sa, ca, cy + sa * cx - ca * cy]], np.float64)
    out = cv2.warpAffine(np.ascontiguousarray(img, np.float32), M, (nx, ny),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0.0)
    return np.asarray(out, np.float64)


def _opencv_check():
    """Check whether OpenCV is installed and rotates as scipy's bilinear interpolation does.

    It rotates a smooth test image with both at three angles and accepts OpenCV when they agree to
    1e-4 of the image's peak.  OpenCV 5 agrees to float32 rounding, and OpenCV 4, which rounds its
    sample positions to 1/32 px, does not.  The answer is worked out once and kept.

    Returns
    -------
    cv2 : module or None
        The OpenCV module when it passes, else None.
    why : str
        Version of OpenCV that passed, or the reason it did not.
    _ROT : dict
        Its ``checked``, ``cv2`` and ``why`` set on the first call, which later calls return.
    """
    if _ROT["checked"]:
        return _ROT["cv2"], _ROT["why"]
    _ROT["checked"] = True
    try:
        import cv2
    except Exception as exc:              # noqa: BLE001 - absent, or a broken install
        _ROT["cv2"], _ROT["why"] = None, f"OpenCV is not installed ({exc.__class__.__name__})"
        return _ROT["cv2"], _ROT["why"]
    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    img = (np.exp(-0.5 * ((xx - 30.3) ** 2 + (yy - 35.7) ** 2) / 9.0)
           + 0.5 * np.exp(-0.5 * ((xx - 20.0) ** 2 + (yy - 41.0) ** 2) / 4.0))
    worst = 0.0
    try:
        for ang in (13.7, -41.2, 97.3):
            a = np.deg2rad(ang)
            ca, sa = float(np.cos(a)), float(np.sin(a))
            xs, ys = _rotation_coords(n, n, ca, sa)
            inside = (xs >= 0) & (xs <= n - 1) & (ys >= 0) & (ys <= n - 1)
            ref = ndimage.map_coordinates(img, [ys, xs], order=1, mode="constant", cval=0.0)
            got = _cv_warp(cv2, img, ca, sa)
            worst = max(worst, float(np.max(np.abs(got - ref)[inside])) / float(img.max()))
    except Exception as exc:              # noqa: BLE001
        _ROT["cv2"], _ROT["why"] = None, f"OpenCV {getattr(cv2, '__version__', '?')} failed the check ({exc!r})"
        return _ROT["cv2"], _ROT["why"]
    if worst > 1e-4:
        _ROT["cv2"], _ROT["why"] = None, (f"OpenCV {cv2.__version__} rotates to {worst:.0e} of the peak: it rounds "
                                          f"the sample positions, as OpenCV 5 does not")
    else:
        _ROT["cv2"], _ROT["why"] = cv2, f"OpenCV {cv2.__version__}"
    return _ROT["cv2"], _ROT["why"]


def set_rotation_backend(name: str = "auto") -> str:
    """Choose the library :func:`rotate_ccw` rotates frames with.

    Both interpolate bilinearly.  OpenCV's ``warpAffine`` is about 5 times faster than scipy's
    ``map_coordinates`` on a 150 x 150 frame and gives the same numbers to float32 rounding.  The
    choice also goes into the environment variable ``KLIP_TPE_ROTATE``, so worker processes started
    later rotate alike, and OpenCV is set to one thread.

    Parameters
    ----------
    name : {"auto", "scipy", "opencv"}, default "auto"
        Library to use.  "opencv" falls back to scipy with a RuntimeWarning when OpenCV is not
        usable, and "auto" takes OpenCV when it passes :func:`_opencv_check`, else scipy.

    Returns
    -------
    backend : str
        Library now in use, "scipy" or "opencv".
    _ROT : dict
        Its ``backend`` set to the library chosen.
    KLIP_TPE_ROTATE : environment variable
        Set to the library chosen, for the worker processes started later.

    Raises
    ------
    ValueError
        If ``name`` is not one of the three.
    """
    key = str(name or "auto").strip().lower()
    if key not in ROTATION_BACKENDS:
        raise ValueError(f"rotation backend {name!r}: one of {', '.join(ROTATION_BACKENDS)}")
    use = "scipy"
    if key in ("auto", "opencv"):
        cv2, why = _opencv_check()
        if cv2 is not None:
            use = "opencv"
            try:
                cv2.setNumThreads(1)
            except Exception:             # noqa: BLE001
                pass
        elif key == "opencv":
            warnings.warn(f"rotation: {why}; rotating with scipy", RuntimeWarning, stacklevel=2)
    _ROT["backend"] = use
    os.environ["KLIP_TPE_ROTATE"] = use
    return use


def rotation_backend() -> str:
    """Return the library :func:`rotate_ccw` rotates with.

    The first call reads the environment variable ``KLIP_TPE_ROTATE`` ("auto", "scipy" or "opencv",
    default "auto") and passes it to :func:`set_rotation_backend`.

    Returns
    -------
    backend : str
        "scipy" or "opencv".
    """
    if _ROT["backend"] is None:
        set_rotation_backend(os.environ.get("KLIP_TPE_ROTATE", "auto"))
    return _ROT["backend"]


def rotation_info() -> str:
    """Return the rotation library and its version, for a run's record.

    Returns
    -------
    info : str
        Library and version, such as "opencv 5.0.0" or "scipy 1.15.3".
    """
    if rotation_backend() == "opencv" and _ROT["cv2"] is not None:
        return f"opencv {_ROT['cv2'].__version__}"
    import scipy
    return f"scipy {scipy.__version__}"


def rotate_ccw(img: np.ndarray, angle_deg: float, cval: float = np.nan, order: int = 1,
               nan_mode: Optional[str] = None) -> np.ndarray:
    """Rotate an image counter-clockwise about the star with bilinear interpolation.

    The center of rotation is ``((nx-1)/2, (ny-1)/2)``, where klip-tpe keeps the star, and
    counter-clockwise is with x to the right and y up.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, ny by nx pixels.  NaN pixels are handled as ``nan_mode`` says.
    angle_deg : float
        Rotation angle, counter-clockwise, in degrees.  0 returns a copy.
    cval : float, default numpy.nan
        Value of output pixels whose sample falls outside the image.
    order : int, default 1
        Spline order of the interpolation, 1 for bilinear.  Higher orders always go through scipy.
    nan_mode : {"zero", "propagate"} or None, default None
        "zero" counts a NaN neighbor as 0, giving NaN only where no finite pixel contributes.
        "propagate" gives NaN wherever a NaN pixel contributes.  None takes :data:`ROT_NAN_MODE`,
        which is "zero".

    Returns
    -------
    rotated : ndarray, shape (ny, nx)
        Rotated image, in float64.
    """
    img = np.asarray(img, float)
    if angle_deg == 0.0:
        return img.copy()
    mode = nan_mode or ROT_NAN_MODE
    ny, nx = img.shape
    a = np.deg2rad(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    xs, ys = _rotation_coords(ny, nx, ca, sa)
    fin = np.isfinite(img)
    inside = (xs >= 0) & (xs <= nx - 1) & (ys >= 0) & (ys <= ny - 1)
    cv = _ROT["cv2"] if order == 1 and rotation_backend() == "opencv" else None
    if order == 1 and fin.all():
        # Every bilinear stencil of a point inside the frame lies on finite input pixels,
        # so the validity weight below would be 1 there and mark nothing: skip it.  A
        # finite input is every rotation nw_ang_comb makes, three per frame.
        out = _cv_warp(cv, img, ca, sa) if cv is not None else \
            ndimage.map_coordinates(img, [ys, xs], order=1, mode="constant", cval=0.0)
    elif cv is not None:
        out = _cv_warp(cv, np.where(fin, img, 0.0), ca, sa)
        w = _cv_warp(cv, fin.astype(np.float32), ca, sa)
    else:
        out = ndimage.map_coordinates(np.where(fin, img, 0.0), [ys, xs], order=order, mode="constant", cval=0.0)
        # stencil validity: 1 where every contributing input pixel is finite and inside
        w = ndimage.map_coordinates(fin.astype(float), [ys, xs], order=order, mode="constant", cval=0.0)
    if not (order == 1 and fin.all()):
        if mode == "propagate":
            out[(w < 1.0 - 1e-6) & inside] = np.nan
        else:                                  # "zero": NaN neighbors count as 0, no-coverage -> NaN
            out[(w <= 1e-6) & inside] = np.nan
    out[~inside] = cval
    return out


def rotate_ccw_many(img: np.ndarray, angles_deg: Sequence[float], cval: float = np.nan) -> np.ndarray:
    """Rotate one image by each of several angles, as :func:`rotate_ccw` does one angle at a time.

    A finite image is sampled for all the angles in one interpolation call, and an image with a NaN
    pixel is rotated angle by angle.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, ny by nx pixels.
    angles_deg : sequence of float
        The n rotation angles, counter-clockwise, in degrees.
    cval : float, default numpy.nan
        Value of output pixels whose sample falls outside the image.

    Returns
    -------
    rotated : ndarray, shape (n, ny, nx)
        Rotated images, plane ``j`` equal to ``rotate_ccw(img, angles_deg[j], cval=cval)``.
    """
    img = np.asarray(img, float)
    n = len(angles_deg)
    ny, nx = img.shape
    if n == 0:
        return np.empty((0, ny, nx))
    if not np.isfinite(img).all():
        return np.stack([rotate_ccw(img, angles_deg[j], cval=cval) for j in range(n)])
    ca, sa = np.ones(n), np.zeros(n)
    zero = np.zeros(n, bool)
    for j in range(n):
        ang = angles_deg[j]
        if ang == 0.0:
            zero[j] = True                     # rotate_ccw returns a copy, no interpolation
            continue
        a = np.deg2rad(ang)
        ca[j], sa[j] = np.cos(a), np.sin(a)
    xs, ys = _rotation_coords(ny, nx, ca[:, None, None], sa[:, None, None])
    inside = (xs >= 0) & (xs <= nx - 1) & (ys >= 0) & (ys <= ny - 1)
    cv = _ROT["cv2"] if rotation_backend() == "opencv" else None
    if cv is not None:
        out = np.stack([img if zero[j] else _cv_warp(cv, img, float(ca[j]), float(sa[j])) for j in range(n)])
    else:
        out = ndimage.map_coordinates(img, [ys, xs], order=1, mode="constant", cval=0.0)
    out[~inside] = cval
    if zero.any():
        out[zero] = img
    return out


def _rotation_coords(ny: int, nx: int, ca, sa) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the input position a counter-clockwise rotation samples for each output pixel.

    Parameters
    ----------
    ny : int
        Number of rows in the image.
    nx : int
        Number of columns in the image.
    ca : float or ndarray
        Cosine of the angle, a number for one rotation or an (n, 1, 1) array for n of them.
    sa : float or ndarray
        Sine of the angle, shaped as ``ca``.

    Returns
    -------
    xs : ndarray, shape (ny, nx) or (n, ny, nx)
        The x position sampled for each output pixel.
    ys : ndarray
        The y position sampled for each output pixel, shaped as ``xs``.
    """
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    dx, dy = _centred_grid(ny, nx)
    xs = cx + ca * dx + sa * dy
    ys = cy - sa * dx + ca * dy
    return xs, ys


_GRIDS: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def _centred_grid(ny: int, nx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return each pixel's offset from the frame center ``((nx-1)/2, (ny-1)/2)``, cached per shape.

    Parameters
    ----------
    ny : int
        Number of rows in the frame.
    nx : int
        Number of columns in the frame.

    Returns
    -------
    dx : ndarray, shape (ny, nx)
        The x offset of each pixel, read-only.
    dy : ndarray, shape (ny, nx)
        The y offset of each pixel, read-only.
    _GRIDS : dict
        The grids kept by shape, emptied before a 17th shape is added.
    """
    g = _GRIDS.get((ny, nx))
    if g is None:
        yy, xx = np.mgrid[0:ny, 0:nx]
        g = (xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)
        for arr in g:
            arr.setflags(write=False)
        if len(_GRIDS) >= 16:
            _GRIDS.clear()
        _GRIDS[(ny, nx)] = g
    return g


def derotate(cube: np.ndarray, angles: np.ndarray, truenorth=0.0, threads: int = 1) -> np.ndarray:
    """Rotate each frame to north up.

    Frame ``i`` turns counter-clockwise by ``angles[i] + truenorth`` about the star.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames to rotate, ny by nx pixels each.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    truenorth : float or ndarray, default 0.0
        True-north offset added to each frame's angle, in degrees.  One value, or one per frame.
    threads : int, default 1
        Number of threads the frames are spread over.

    Returns
    -------
    derot : ndarray, shape (n, ny, nx)
        Derotated frames, in float32.  Pixels rotated in from outside the frame are NaN.

    Raises
    ------
    ValueError
        If ``truenorth`` has one value per frame but not n of them.
    """
    out = np.empty_like(cube, dtype=np.float32)
    per = np.ndim(truenorth) > 0
    if per:
        tn = np.asarray(truenorth, float).ravel()
        if tn.shape[0] != cube.shape[0]:
            raise ValueError(f"derotate: {tn.shape[0]} true-north values for {cube.shape[0]} frames")

    def block(lo, hi):
        for i in range(lo, hi):
            out[i] = rotate_ccw(cube[i], float(angles[i]) + (float(tn[i]) if per else truenorth))
    run_blocks(block, frame_blocks(cube.shape[0], threads), threads)
    return out


#: Most frames of a sequence :func:`coverage_map` turns, spread evenly over the sequence
COVERAGE_FRAMES = 180


def coverage_map(cube: np.ndarray, angles: np.ndarray, truenorth=0.0, threads: int = 1,
                 max_frames: Optional[int] = COVERAGE_FRAMES) -> np.ndarray:
    """Return the fraction of the frames that hold data at each pixel of the north-up image.

    A frame holds data at a pixel when its finite pixels reach that pixel once it is turned north up
    as :func:`derotate` turns it, which is where the frame's derotated residuals are finite.  Frames
    whose edge lies within the field, such as NOMIC's beyond 3", cover the outer circles only in part,
    and each sky pixel there is covered by some frames and not by others.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames, ny by nx pixels each, NaN where they hold no data.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    truenorth : float or ndarray, default 0.0
        True-north offset added to each frame's angle, in degrees.  One value, or one per frame.
    threads : int, default 1
        Number of threads the frames are spread over.
    max_frames : int or None, default COVERAGE_FRAMES
        Most frames turned, spread evenly over the sequence.  The edge moves little from one frame to
        the next, so a sample gives the fractions to about ``1 / max_frames``.  None turns every frame.

    Returns
    -------
    coverage : ndarray, shape (ny, nx)
        The fraction of the frames, from 0 to 1, in float32.  The corners a square frame turns away
        from are below 1 even for frames without NaN.

    Raises
    ------
    ValueError
        If ``truenorth`` has one value per frame but not n of them.
    """
    cube = np.asarray(cube)
    n, ny, nx = cube.shape
    if n == 0:
        return np.zeros((ny, nx), np.float32)
    per = np.ndim(truenorth) > 0
    tn = np.asarray(truenorth, float).ravel() if per else None
    if per and tn.shape[0] != n:
        raise ValueError(f"coverage_map: {tn.shape[0]} true-north values for {n} frames")
    idx = np.arange(n)
    if max_frames is not None and n > int(max_frames):
        idx = np.unique(np.round(np.linspace(0, n - 1, int(max_frames))).astype(int))
    blocks = frame_blocks(idx.size, threads)
    part = np.zeros((len(blocks), ny, nx), np.int32)
    slot = {b: k for k, b in enumerate(blocks)}

    def block(lo, hi):
        acc = part[slot[(lo, hi)]]
        for j in range(lo, hi):
            i = int(idx[j])
            mask = np.where(np.isfinite(cube[i]), 1.0, np.nan)
            turned = rotate_ccw(mask, float(angles[i]) + (float(tn[i]) if per else float(truenorth)))
            acc += np.isfinite(turned)
    run_blocks(block, blocks, threads)
    return (part.sum(axis=0) / float(idx.size)).astype(np.float32)


#: The least fraction of a turned mask's bilinear stencil a frame must hold for it to count as having
#: data at a pixel (:func:`residual_counts`, :func:`nw_ang_comb`), after a user's note of 2026-11-27
MASK_ON = 1.0 - 1e-3


def turn_mask(mask: np.ndarray, angle_deg: float) -> np.ndarray:
    """Turn a frame's data mask counter-clockwise about the star, as :func:`rotate_ccw` turns its frame.

    The turn is bilinear, and pixels whose sample falls outside the frame take 0.  It always goes
    through scipy, whatever :func:`rotation_backend` says, so the CPU and the card
    (:func:`klip_tpe.klip_gpu.rotate`) count the same frames at every pixel.

    Parameters
    ----------
    mask : ndarray of bool or float, shape (ny, nx)
        The mask, 1 or True where the frame holds data.
    angle_deg : float
        Rotation angle, counter-clockwise, in degrees.  0 returns the mask as float.

    Returns
    -------
    turned : ndarray, shape (ny, nx)
        The turned mask, from 0 to 1, in float64.  A pixel counts as covered where it is at least
        :data:`MASK_ON`.
    """
    m = np.asarray(mask, float)
    if angle_deg == 0.0:
        return m.copy()
    ny, nx = m.shape
    a = np.deg2rad(angle_deg)
    xs, ys = _rotation_coords(ny, nx, np.cos(a), np.sin(a))
    out = ndimage.map_coordinates(m, [ys, xs], order=1, mode="constant", cval=0.0)
    out[~((xs >= 0) & (xs <= nx - 1) & (ys >= 0) & (ys <= ny - 1))] = 0.0
    return out


def residual_counts(res: np.ndarray, angles: np.ndarray, truenorth=0.0, zone: Optional[np.ndarray] = None,
                    threads: int = 1) -> Tuple[Optional[np.ndarray], int]:
    """Count the residual frames that hold data at each pixel of the north-up image.

    A frame holds data at a pixel when its residuals, turned north up as :func:`derotate` turns them,
    cover the pixel's whole bilinear stencil (:func:`turn_mask`, :data:`MASK_ON`).  The residuals'
    NaN inside the reduction zone count, which are the frame's own NaN and what the masked KLIP fit
    leaves out, and so does the part of the frame a turn brings in from outside it.  The zone's own
    edge does not count, so frames without NaN in the zone hold data across it and on the pixel
    around it.  A frame without a finite pixel, such as a target dropped for too few references,
    counts nowhere and is not among the frames.

    Parameters
    ----------
    res : ndarray, shape (n, ny, nx)
        The residual frames, as they are derotated, NaN outside the zone.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    truenorth : float or ndarray, default 0.0
        True-north offset added to each frame's angle, in degrees.  One value, or one per frame.
    zone : ndarray of bool or None, default None
        The reduction zone, True inside, in the frames' geometry.  None counts every NaN.
    threads : int, default 1
        Number of threads the frames are spread over.

    Returns
    -------
    counts : ndarray or None
        Number of frames with data at each pixel, shape (ny, nx), in float32.  None when every frame
        holds data over the whole zone and every turn keeps the zone and a pixel around it inside the
        frame, so that each pixel the image has counts every frame.
    n_frames : int
        Number of frames with a finite pixel.

    Notes
    -----
    It gives the partitions' coverage weights and expected noise (:func:`klip_tpe.reducer.pixel_weights`),
    after a user's note of 2026-11-27.
    """
    masks, n_frames = residual_masks(res, angles, truenorth, zone, threads)
    if masks is None:
        return None, n_frames
    return masks.sum(axis=0, dtype=np.int32).astype(np.float32), n_frames


def residual_masks(res: np.ndarray, angles: np.ndarray, truenorth=0.0, zone: Optional[np.ndarray] = None,
                   threads: int = 1) -> Tuple[Optional[np.ndarray], int]:
    """Find where each residual frame holds data in the north-up image, by :func:`residual_counts`' rule.

    Parameters
    ----------
    res : ndarray, shape (n, ny, nx)
        The residual frames, as they are derotated, NaN outside the zone.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    truenorth : float or ndarray, default 0.0
        True-north offset added to each frame's angle, in degrees.  One value, or one per frame.
    zone : ndarray of bool or None, default None
        The reduction zone, True inside, in the frames' geometry.  None counts every NaN.
    threads : int, default 1
        Number of threads the frames are spread over.

    Returns
    -------
    masks : ndarray of bool or None
        True where each frame holds data, shape (n, ny, nx), and False throughout a frame without a
        finite pixel.  None when every frame with a finite pixel holds data at each pixel the image has,
        where :func:`residual_counts` gives None.
    n_frames : int
        Number of frames with a finite pixel.

    Raises
    ------
    ValueError
        If ``truenorth`` has one value per frame but not n of them.

    Notes
    -----
    The noise-weighted combination's variance takes them (:func:`nw_ang_comb`'s ``data``), so that it
    leaves out the zone's own edge as the counts do, after a user's note of 2026-11-28.
    """
    res = np.asarray(res)
    n, ny, nx = res.shape
    fin = np.isfinite(res)
    has = fin.reshape(n, -1).any(axis=1)
    frames = np.flatnonzero(has)
    if zone is None:
        zone = np.ones((ny, nx), bool)
    zone = np.asarray(zone, bool)
    holes = (~fin[frames] & zone[None]).reshape(frames.size, ny * nx).any(axis=1)
    per = np.ndim(truenorth) > 0
    tn = np.asarray(truenorth, float).ravel() if per else None
    if per and tn.shape[0] != n:
        raise ValueError(f"residual_masks: {tn.shape[0]} true-north values for {n} frames")
    ang = np.asarray(angles, float) + (tn if per else float(truenorth))
    if zone.any():
        dx, dy = _centred_grid(ny, nx)
        reach = float(np.hypot(dx, dy)[zone].max()) + 1.5
    else:
        reach = 0.0
    inside = reach <= 0.5 * (min(nx, ny) - 1)
    if not holes.any() and inside:
        return None, int(frames.size)
    masks = np.zeros((n, ny, nx), bool)
    ones = np.ones((ny, nx))

    def block(lo, hi):
        for j in range(lo, hi):
            t = int(frames[j])
            if not holes[j] and inside:
                masks[t] = True
                continue
            masks[t] = turn_mask((fin[t] | ~zone) if holes[j] else ones, float(ang[t])) >= MASK_ON
    run_blocks(block, frame_blocks(frames.size, threads), threads)
    return masks, int(frames.size)


#: Most values :func:`residual_noise` takes its median from, spread evenly over the frames and pixels
NOISE_VALUES = 1 << 20


def residual_noise(dr: np.ndarray, max_values: int = NOISE_VALUES) -> float:
    """Return a partition's noise per frame, from its derotated residual frames.

    It is 1.4826 times the median absolute deviation of the frames' values at the pixels where every
    frame holds data, or at every finite value when no pixel has all of them.  A sample of at most
    ``max_values`` values, taken at a fixed stride, gives the median.

    Parameters
    ----------
    dr : ndarray, shape (n, ny, nx)
        The derotated residual frames.
    max_values : int, default NOISE_VALUES
        Most values the median is taken from.

    Returns
    -------
    sigma : float
        The noise per frame, NaN with fewer than 10 values.

    Notes
    -----
    It gives the inverse-variance partition weights and the expected noise
    (:func:`klip_tpe.reducer.pixel_weights`), after a user's note of 2026-11-27.
    """
    dr = np.asarray(dr)
    fin = np.isfinite(dr)
    allfin = fin.all(axis=0)
    v = dr[:, allfin].ravel() if allfin.any() else dr[fin]
    if v.size > max_values:
        v = v[::int(np.ceil(v.size / float(max_values)))]
    if v.size < 10:
        return float("nan")
    v = v.astype(np.float64)
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# ----------------------------------------------------------------------------
# noise-weighted ADI combination (nw_ang_comb.pro)
# ----------------------------------------------------------------------------
def nw_ang_comb(derot_cube: np.ndarray, angles: np.ndarray, ref_cube: Optional[np.ndarray] = None,
                threads: int = 1, nan_var: bool = False, data: Optional[np.ndarray] = None) -> np.ndarray:
    """Combine derotated frames into one image, each pixel weighted by its inverse variance.

    This is the noise-weighted ADI combination.  Each pixel's variance over time is measured in the
    pupil frame, floored at 1e-6 of the median variance, and rotated with each frame.  A frame that
    is NaN at a pixel gives no weight there.

    Parameters
    ----------
    derot_cube : ndarray, shape (n, ny, nx)
        The n derotated frames, ny by nx pixels each.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees, used to turn the frames back to the pupil
        frame.  A true-north offset common to all frames can be left out.
    ref_cube : ndarray or None, default None
        Derotated cube of the same shape whose variance sets the weights, such as the science
        residuals when combining KLIP-FM model frames.  None weighs ``derot_cube`` by its own
        variance.
    threads : int, default 1
        Number of threads for the rotations.
    nan_var : bool, default False
        Whether each pixel's variance is taken over the frames with data there alone.  A frame has data
        at a pupil pixel when its mask in ``data``, or else its finite pixels, turned back with it, cover
        the pixel's whole bilinear stencil (:func:`turn_mask`, :data:`MASK_ON`), and a pixel with fewer
        than 3 such frames takes the median variance of the others.  False takes it over every frame
        with NaN as 0, as runs made before 2026-11-28 do, which comes out about f times too small where a
        fraction f of the frames hold data, so those frames' edge pixels were weighted up.
    data : ndarray of bool or None, default None
        Where each derotated frame holds data, shape (n, ny, nx), for ``nan_var``.  The masks of
        :func:`residual_masks` leave out the reduction zone's own edge, where the frames' finite pixels,
        taken when this is None, end too.

    Returns
    -------
    image : ndarray, shape (ny, nx)
        Combined image, NaN where no frame has data.  A single frame comes back as it is.

    Notes
    -----
    The variance over the frames with data dates from 2026-11-28 (a user's note of 2026-11-27).  Where
    every frame has data it is the variance of before, to the bit.  The reducers pass the masks of
    :func:`residual_masks`, so that the zone's own edge is not a lack of data (a user's note of
    2026-11-28).
    """
    n = derot_cube.shape[0]
    if n == 1:
        return np.asarray(derot_cube[0], float)
    src = derot_cube if ref_cube is None else ref_cube
    A = np.empty(derot_cube.shape, np.float64)

    def back(cube, dst):
        def block(lo, hi):
            for i in range(lo, hi):
                dst[i] = rotate_ccw(np.where(np.isfinite(cube[i]), cube[i], 0.0), -float(angles[i]), cval=0.0)
        return block
    run_blocks(back(derot_cube, A), frame_blocks(n, threads), threads)
    A[~np.isfinite(A)] = 0.0
    if ref_cube is None:
        V = A
    else:
        V = np.empty(derot_cube.shape, np.float64)
        run_blocks(back(src, V), frame_blocks(n, threads), threads)
        V[~np.isfinite(V)] = 0.0
    var = np.var(V, axis=0, ddof=1)
    # the floor from the variance over every frame, so that nan_var changes no weight where every frame
    # holds data, the zone's edge included
    pos = var[var > 0]
    vfloor = float(np.median(pos)) * 1e-6 if pos.size else 1e-30
    if nan_var:
        var = _var_on_data(V, src if data is None else np.asarray(data, bool), angles, var, threads)
    var = np.maximum(var, vfloor)
    num = np.zeros(A.shape[1:])
    den = np.zeros(A.shape[1:])
    cov = np.isfinite(derot_cube)

    def weigh(i):
        """frame i's weighted image and weight, back in the sky frame"""
        Ai = rotate_ccw(A[i], float(angles[i]), cval=0.0)
        Vi = np.maximum(rotate_ccw(var, float(angles[i]), cval=0.0), vfloor)
        Ai[~np.isfinite(Ai)] = 0.0
        Vi[~np.isfinite(Vi)] = vfloor
        inv = cov[i] / Vi
        return Ai * inv, inv
    if int(threads) <= 1:
        for i in range(n):
            wi, inv = weigh(i)
            num += wi
            den += inv
    else:
        # a span of frames at a time on the threads, then added up in frame order
        span = max(2 * int(threads), int(BLOCK_BYTES // max(A[0].nbytes, 1)))
        for s0 in range(0, n, span):
            s1 = min(s0 + span, n)
            wimg = np.empty((s1 - s0,) + A.shape[1:])
            winv = np.empty((s1 - s0,) + A.shape[1:])

            def fwd(lo, hi, s0=s0, wimg=wimg, winv=winv):
                for i in range(s0 + lo, s0 + hi):
                    wimg[i - s0], winv[i - s0] = weigh(i)
            run_blocks(fwd, frame_blocks(s1 - s0, threads), threads)
            for j in range(s1 - s0):
                num += wimg[j]
                den += winv[j]
    out = num / np.maximum(den, 1e-30)
    out[den <= 0] = np.nan
    return out


def _var_on_data(V: np.ndarray, src: np.ndarray, angles: np.ndarray, var: np.ndarray, threads: int = 1) -> np.ndarray:
    """Return each pupil pixel's variance over the frames that hold data there, for :func:`nw_ang_comb`.

    Parameters
    ----------
    V : ndarray, shape (n, ny, nx)
        The frames turned back to the pupil, NaN as 0.
    src : ndarray, shape (n, ny, nx)
        Where the derotated frames hold data, as a bool mask, or the frames themselves, NaN where a
        frame has no data.
    angles : ndarray, shape (n,)
        Each frame's angle, in degrees.
    var : ndarray, shape (ny, nx)
        The variance over every frame, kept where every frame has data.
    threads : int, default 1
        Number of threads for the turns.

    Returns
    -------
    var : ndarray, shape (ny, nx)
        The variance over the frames with data, ``(sum (V - m)^2) / (count - 1)`` with ``m`` their mean,
        and the median of the others' where fewer than 3 frames have data.
    """
    n = V.shape[0]
    on = np.empty(V.shape, bool)
    is_mask = src.dtype == bool

    def block(lo, hi):
        for i in range(lo, hi):
            on[i] = turn_mask(src[i] if is_mask else np.isfinite(src[i]), -float(angles[i])) >= MASK_ON
    run_blocks(block, frame_blocks(n, threads), threads)
    cnt = on.sum(axis=0)
    part = cnt < n
    if not part.any():
        return var
    out = var.copy()
    Vp, op, cp = V[:, part], on[:, part], cnt[part]
    mean = (Vp * op).sum(axis=0) / np.maximum(cp, 1)
    vp = (((Vp - mean) ** 2) * op).sum(axis=0) / np.maximum(cp - 1, 1)
    out[part] = vp
    few = cnt < 3
    good = ~few & (out > 0)
    if few.any():
        out[few] = float(np.median(out[good])) if good.any() else 0.0
    return out


def nw_ang_comb_ref(in_cube: np.ndarray, angles: np.ndarray, ref_cube: np.ndarray) -> np.ndarray:
    """Combine one derotated cube with the noise weights of another, as :func:`nw_ang_comb` does.

    Use it to combine derotated KLIP-FM model frames with the weights of the derotated science
    residuals.

    Parameters
    ----------
    in_cube : ndarray, shape (n, ny, nx)
        The n derotated frames to combine.  Its NaN pixels set the coverage.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    ref_cube : ndarray, shape (n, ny, nx)
        Derotated frames whose variance sets the weights.

    Returns
    -------
    image : ndarray, shape (ny, nx)
        Combined image.
    """
    return nw_ang_comb(in_cube, angles, ref_cube=ref_cube)


# ----------------------------------------------------------------------------
# KLIP core
# ----------------------------------------------------------------------------
def _eig_desc(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eigen-decompose a symmetric matrix, the largest eigenvalue first.

    Parameters
    ----------
    C : ndarray, shape (m, m)
        Symmetric matrix.

    Returns
    -------
    lam : ndarray, shape (m,)
        Eigenvalues, from the largest to the smallest.
    V : ndarray, shape (m, m)
        Eigenvectors as columns, in the order of ``lam``.
    """
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    return lam[order], V[:, order]


#: The IDL predecessor's eigenvalue cut (``get_klip_basis_new.pro``), absolute: a KL mode whose
#: eigenvalue lies below it is dropped.  Runs made before 2026-11-25 keep it
#: (``RunConfig.klip_eig_cut = "absolute"``).
EIG_TOL_IDL = 1e-6


def eig_floor(lam: np.ndarray, tol: Optional[float] = None) -> float:
    """Return the eigenvalue at or below which a KL mode is dropped.

    With ``tol`` None it is the round-off floor of the eigen-decomposition, ``m eps lam_max`` for an
    ``m x m`` covariance in float64, which ``scipy.linalg.pinvh`` also takes as zero.  An eigenvalue at
    or below it cannot be told from 0, and every mode above it is kept, whatever the data's units.  In
    520 random rank-deficient covariances the null eigenvalue came out at a median 1 % of it and never
    above 26 %.

    Parameters
    ----------
    lam : ndarray
        Eigenvalues of the covariance matrix, in any order.
    tol : float or None, default None
        An absolute cut in place of the floor, such as :data:`EIG_TOL_IDL`.

    Returns
    -------
    floor : float
        The cut, ``tol`` itself when it is given.

    Notes
    -----
    Until 2026-11-25 every mode with an eigenvalue below 1e-6 was dropped, the IDL predecessor's
    absolute cut.  Frames of small values, such as a cube in units of the star's peak, then lost
    modes that were asked for, and from about 1e-7 of a cube in counts none was left (the audit of
    2026-11-25).  pyKLIP drops eigenvalues at or below 0, and VIP's SVD drops none.
    """
    if tol is not None:
        return float(tol)
    lam = np.asarray(lam, float)
    top = float(np.max(lam)) if lam.size else 0.0
    return max(top, 0.0) * lam.size * float(np.finfo(np.float64).eps)


def _keep_modes(lam: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
    """Return which KL modes a cut keeps.

    Parameters
    ----------
    lam : ndarray
        Eigenvalues of the covariance matrix.
    tol : float or None, default None
        The absolute cut, None for the round-off floor (:func:`eig_floor`).

    Returns
    -------
    keep : ndarray of bool
        True for each mode kept.  The floor keeps an eigenvalue above it, and an absolute cut one at
        or above it, as the IDL predecessor's ``get_klip_basis_new.pro`` does.
    """
    lam = np.asarray(lam, float)
    if tol is None:
        return lam > eig_floor(lam)
    return (lam >= float(tol)) & (lam > 0)


def _basis_scale(lam: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
    """Compute each KL mode's normalization ``1 / sqrt(lam)``, 0 for the modes dropped.

    Parameters
    ----------
    lam : ndarray
        Eigenvalues of the references' covariance matrix, the largest first.
    tol : float or None, default None
        The absolute cut, below which a mode gets a scale of 0.  None drops only the eigenvalues at or
        below the round-off floor (:func:`eig_floor`).

    Returns
    -------
    scale : ndarray
        Scale of each mode, one per eigenvalue.
    """
    keep = _keep_modes(lam, tol)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(keep, 1.0 / np.sqrt(np.where(keep, lam, 1.0)), 0.0)


#: the KLIP's mean subtraction (``mean_sub``, a user's note of 2026-12-16): nothing, each frame's mean
#: over the zone (``spat_mean``), the references' mean frame (``temp_mean``), or both.  The two orders of
#: "both" give the same frames, since the target and its references are centered on the same pixels.
MEAN_SUBS = ("none", "spatial", "temporal", "both")
#: other names a mean setting is given by, as the notes of 2026-12-16 wrote them
MEAN_SUB_ALIASES = {"spat": "spatial", "temp": "temporal", "spat_temp": "both", "temp_spat": "both",
                    "off": "none", "no": "none", "false": "none"}


def check_mean_sub(mean_sub: Any) -> str:
    """Return a mean setting by its name in :data:`MEAN_SUBS`, checked.

    Parameters
    ----------
    mean_sub : str or None
        "none", "spatial", "temporal" or "both", any case, or a name of :data:`MEAN_SUB_ALIASES` such as
        "spat_temp".  None or empty is "none".

    Returns
    -------
    mean_sub : str
        The setting's name.

    Raises
    ------
    ValueError
        If the name is none of these.
    """
    t = str(mean_sub or "none").strip().lower()
    t = MEAN_SUB_ALIASES.get(t, t)
    if t not in MEAN_SUBS:
        raise ValueError(f"mean_sub is one of {MEAN_SUBS}, not {mean_sub!r}")
    return t


def mean_flags(mean_sub: Any) -> Tuple[bool, bool]:
    """Return the ``spat_mean`` and ``temp_mean`` flags of a mean setting.

    Parameters
    ----------
    mean_sub : str or None
        The setting (:func:`check_mean_sub`).

    Returns
    -------
    spat_mean : bool
        Whether each frame's mean over the zone is subtracted.
    temp_mean : bool
        Whether the references' mean frame is subtracted.
    """
    t = check_mean_sub(mean_sub)
    return t in ("spatial", "both"), t in ("temporal", "both")


def mean_sub_of(spat_mean: Any, temp_mean: Any) -> str:
    """Return the mean setting two flags make.

    Parameters
    ----------
    spat_mean : bool
        Whether each frame's mean over the zone is subtracted.
    temp_mean : bool
        Whether the references' mean frame is subtracted.

    Returns
    -------
    mean_sub : str
        Its name in :data:`MEAN_SUBS`.
    """
    return MEAN_SUBS[int(bool(spat_mean)) + 2 * int(bool(temp_mean))]


def _center_target(T: np.ndarray, R: np.ndarray, spat_mean: bool, temp_mean: bool) -> np.ndarray:
    """Center target frames as :func:`_klip_basis_eig` centers the references they are fitted on.

    ``spat_mean`` takes each target frame's mean over its pixels, and ``temp_mean`` the mean frame of the
    references as they are decomposed.  With both, those are the references each on its own mean, whose
    mean frame is the raw references' mean frame less their grand mean.  Until 2026-12-17 the target took
    the raw references' mean frame then, and each residual kept minus the references' grand mean over the
    zone, which no mode can take out (a user's note of 2026-12-16).

    Parameters
    ----------
    T : ndarray, shape (t, p)
        The target frames, p pixels each.
    R : ndarray, shape (m, p)
        The raw references on the same pixels.
    spat_mean : bool
        Whether the references are each taken on their own mean.
    temp_mean : bool
        Whether their mean frame is taken out.

    Returns
    -------
    T : ndarray, shape (t, p)
        The target frames, centered, a new array.
    """
    T = T.copy()
    if spat_mean:
        T -= T.mean(axis=1, keepdims=True)
    if temp_mean:
        mu = R.mean(axis=0, keepdims=True)
        if spat_mean:
            mu = mu - R.mean()
        T -= mu
    return T


def _center_refs(R: np.ndarray, spat_mean: bool, temp_mean: bool) -> np.ndarray:
    """Center reference frames as :func:`_klip_basis_eig` decomposes them.

    Parameters
    ----------
    R : ndarray, shape (m, p)
        The reference frames, p pixels each, in float64.
    spat_mean : bool
        Whether to subtract each frame's mean over its pixels.
    temp_mean : bool
        Whether to subtract the frames' mean frame, after that.

    Returns
    -------
    R : ndarray, shape (m, p)
        The frames, centered, a new array when either flag is set.
    """
    if spat_mean:
        R = R - R.mean(axis=1, keepdims=True)
    if temp_mean:
        R = R - R.mean(axis=0, keepdims=True)
    return R


def _klip_basis_eig(R: np.ndarray, k: int, spat_mean: bool = False, temp_mean: bool = False,
                    tol: Optional[float] = None, only_k: bool = False):
    """Compute the KL modes of a set of reference frames, with the eigen-decomposition behind them.

    Parameters
    ----------
    R : ndarray, shape (m, p) or (p,)
        Pixels of the m reference frames, p pixels each, or of one frame.
    k : int
        Number of modes to return, clamped to 1 to m.
    spat_mean : bool, default False
        Whether to subtract each frame's mean over its pixels first.
    temp_mean : bool, default False
        Whether to subtract the frames' mean frame first.
    tol : float or None, default None
        The absolute cut, below which a mode is a row of zeros.  None drops only the eigenvalues at or
        below the round-off floor (:func:`eig_floor`).
    only_k : bool, default False
        Whether to form only the first ``k`` modes.  False forms all m and keeps the first ``k``,
        the same modes though not always to the bit.

    Returns
    -------
    Z : ndarray, shape (k, p)
        KL modes as rows.
    lam : ndarray
        Eigenvalues of ``R R^T``, the largest first, before the ``tol`` cut.
    V : ndarray
        Eigenvectors of ``R R^T`` as columns, in the order of ``lam``.
    R : ndarray
        Reference frames as decomposed, in float64, with the means subtracted when asked.
    """
    R = np.asarray(R, np.float64)
    if R.ndim == 1:
        R = R[None, :]
    R = _center_refs(R, spat_mean, temp_mean)
    M = R.shape[0]
    k = int(min(max(k, 1), M))
    lam, V = _eig_desc(R @ R.T)
    scale = _basis_scale(lam, tol)
    if only_k:
        Z = (V[:, :k] * scale[None, :k]).T @ R
    else:
        Z = ((V * scale[None, :]).T @ R)[:k]          # all M modes, the first k kept
    return Z, lam, V, R


def klip_basis(R: np.ndarray, k: int, spat_mean: bool = False, temp_mean: bool = False,
               tol: Optional[float] = None) -> np.ndarray:
    """Compute the KL basis of a set of reference frames (Soummer et al. 2012).

    It eigen-decomposes ``R R^T`` in float64, drops the eigenvalues at or below the round-off floor
    (:func:`eig_floor`) or below ``tol``, and forms the modes ``Z_j = R^T v_j / sqrt(lam_j)``, where
    ``v_j`` and ``lam_j`` are the j-th eigenvector and eigenvalue.

    Parameters
    ----------
    R : ndarray, shape (m, p)
        Pixels of the m reference frames, p pixels each.
    k : int
        Number of modes to return, clamped to 1 to m.
    spat_mean : bool, default False
        Whether to subtract each frame's mean over its pixels first.
    temp_mean : bool, default False
        Whether to subtract the frames' mean frame first.
    tol : float or None, default None
        The absolute cut, below which a mode is a row of zeros, such as :data:`EIG_TOL_IDL`.  None
        drops only the eigenvalues at or below the round-off floor.

    Returns
    -------
    Z : ndarray, shape (min(k, m), p)
        The first ``min(k, m)`` modes, as rows of unit norm.
    """
    return _klip_basis_eig(R, k, spat_mean, temp_mean, tol)[0]


ZONE_ANGLES = ("ccw", "getzone2015")
#: How :func:`klip_annular` treats NaN in the fit (:attr:`KLIPParams.nan_fit`)
NAN_FITS = ("masked", "zero")


def zone_indices(shape: Tuple[int, int], inrad: float, outrad: float, a0_deg: float, a1_deg: float,
                 center: Optional[Tuple[float, float]] = None, angles: str = "ccw") -> np.ndarray:
    """Return the pixels of an annular sector, as flat indices into an image.

    A pixel belongs when its distance ``r`` from ``center`` has ``inrad <= r <= outrad`` and its
    azimuth lies from ``a0_deg`` to ``a1_deg``, both ends included.

    Parameters
    ----------
    shape : tuple of int
        Shape of the image, ``(ny, nx)``.
    inrad : float
        Inner radius of the sector, in pixels.
    outrad : float
        Outer radius of the sector, in pixels.
    a0_deg : float
        First azimuth of the sector, in degrees.
    a1_deg : float
        Last azimuth of the sector, in degrees.
    center : tuple of 2 floats or None, default None
        The ``(x, y)`` position the radii and azimuths are measured from.  None takes
        ``(nx/2, ny/2)``, half a pixel from the star at ``((nx-1)/2, (ny-1)/2)``.
    angles : {"ccw", "getzone2015"}, default "ccw"
        Azimuth convention.  "ccw" counts counter-clockwise from +x over [0, 360), and
        "getzone2015" counter-clockwise from -x over (0, 360].

    Returns
    -------
    idx : ndarray of int
        Flat indices ``row * nx + column`` of the sector's pixels, in increasing order.

    Raises
    ------
    ValueError
        If ``angles`` is not one of the two.

    Notes
    -----
    "getzone2015" reproduces the sectors of the IDL predecessor's 2015 ``getzone`` routine, the
    same pixels in the same order.
    """
    ny, nx = shape
    if center is None:
        center = (nx / 2.0, ny / 2.0)
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - center[0], yy - center[1])
    if angles == "getzone2015":
        ang = np.rad2deg(np.arctan2(yy - center[1], xx - center[0])) + 180.0
    elif angles == "ccw":
        ang = np.rad2deg(np.arctan2(yy - center[1], xx - center[0])) % 360.0
    else:
        raise ValueError(f"zone angles are one of {ZONE_ANGLES}, not {angles!r}")
    m = (r >= inrad) & (r <= outrad) & (ang >= a0_deg) & (ang <= a1_deg)
    return np.flatnonzero(m.ravel())


def arcdist_deg(inrad: float, outrad: float, lam_over_d_px: float) -> float:
    """Compute the field rotation that moves a source by lambda/D at an annulus' middle radius.

    Multiply ``angsep``, in lambda/D, by it to get degrees.

    Parameters
    ----------
    inrad : float
        Inner radius of the annulus, in pixels.
    outrad : float
        Outer radius of the annulus, in pixels.
    lam_over_d_px : float
        lambda/D in pixels.

    Returns
    -------
    arcdist : float
        Field rotation in degrees, ``360 * lam_over_d_px / (2 pi r_mid)`` for the middle radius
        ``r_mid = (inrad + outrad) / 2``, at least 1 px.
    """
    mid = inrad + abs(outrad - inrad) / 2.0
    mid = max(mid, 1.0)
    return 360.0 * lam_over_d_px / (2.0 * np.pi * mid)


def reference_mask(angles: np.ndarray, target: int, angsep_deg: float, anglemax: float) -> np.ndarray:
    """Select the frames that may serve as references for a target frame, by the ADI rule.

    A frame qualifies when its parallactic angle differs from the target's by at least
    ``angsep_deg`` and at most ``anglemax`` degrees.  The target itself never does.

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles of the n frames, in degrees.
    target : int
        Index of the target frame.
    angsep_deg : float
        Minimum difference of angle, in degrees.
    anglemax : float
        Maximum difference of angle, in degrees.

    Returns
    -------
    mask : ndarray of bool, shape (n,)
        True for each frame that qualifies.
    """
    dpa = np.abs(angles - angles[target])
    m = (dpa >= angsep_deg) & (dpa <= anglemax)
    m[target] = False
    return m


@dataclass
class KLIPParams:
    """Settings for one annular KLIP PSF subtraction (Soummer et al. 2012) by :func:`klip_annular`.

    The subtraction runs in an annulus around the star, the zone, optionally cut into azimuthal
    sectors with a KL basis each.  The cube holds n frames of ny by nx pixels.

    Attributes
    ----------
    k_klip : int, default 10
        Number of KL modes in the PSF model.  0 subtracts nothing.
    inrad : float, default 0.0
        Inner radius of the zone, in pixels.  Pixels inside it come out NaN.
    outrad : float, default 70.0
        Outer radius of the zone, in pixels.  Pixels beyond it come out NaN.
    n_ang : int, default 1
        Number of equal azimuthal sectors in the zone.
    fast : bool, default False
        Whether to build one KL basis per sector from all frames, the target included, instead of
        one per target frame from the references ``angsep`` and ``anglemax`` allow.  It is faster
        and self-subtracts more.
    angsep : float, default 0.0
        Minimum field rotation between a target frame and its references, in lambda/D at the
        zone's middle radius.
    anglemax : float, default 360.0
        Maximum field rotation between a target frame and its references, in degrees.
    n_min_ref : int, default 10
        Minimum number of references for a target frame when ``fast`` is False.  A frame with
        fewer comes out NaN, unless that would leave fewer than ``max(n_min_ref, ceil(n/4))``
        frames, and then none is dropped.
    spat_mean : bool, default False
        Whether to subtract each frame's mean over the sector before the projection.
    temp_mean : bool, default False
        Whether to subtract the references' mean frame from the target and the references before
        the projection.  With ``spat_mean`` too, the target takes the mean frame of the references
        each on its own mean, as they are decomposed (:func:`_center_target`), since 2026-12-17.
        :func:`mean_flags` gives the two flags of a setting of :data:`MEAN_SUBS`.
    k_scan : bool, default False
        Whether to return the residuals for every number of KL modes from 1 to ``k_klip``, as a
        first axis of length ``k_klip``.
    zone_center : tuple of 2 floats or None, default None
        The ``(x, y)`` pixel the zone's radii and sectors are measured from.  None takes
        ``(nx/2, ny/2)``, half a pixel from the star at ``((nx-1)/2, (ny-1)/2)``.
    threads : int, default 1
        Number of CPU threads that share the target frames when ``fast`` is False.
    ref_lib : ReferenceLibrary or None, default None
        Library of RDI reference frames ranked by similarity to each target frame
        (:class:`klip_tpe.reflib.ReferenceLibrary`).  With one, each target takes its best matches
        from the ``ref_cube`` given to :func:`klip_annular`.
    ref_keep : dict of str to int, or None, default None
        Number of frames each group of ``ref_lib`` gives each target, as ``{group: count}``.  A
        group left out gives its most.
    gram : {"target", "zone"}, default "target"
        How the per-target projection is computed when ``fast`` is False.  "target" builds each
        target's KL modes from its references, and "zone" projects through the sector's Gram
        matrix, computed once, which is faster and equal to rounding.
    arc_radii : tuple of 2 floats or None, default None
        The ``(inner, outer)`` radii in pixels whose middle sets where ``angsep`` converts to
        degrees.  None takes ``inrad`` and ``outrad``.
    zone_angles : {"ccw", "getzone2015"}, default "ccw"
        Axis the sector azimuths are counted from.  "ccw" counts counter-clockwise from +x, and
        "getzone2015" counter-clockwise from -x.
    keep_nan : bool, default True
        Whether a target frame's NaN pixels come out NaN.  The projection takes them as 0, which
        leaves minus the PSF model there, and True puts NaN back, so a pixel without data stays without
        data through the combination.  False keeps the zero-filled residuals, as before 2026-11-21.
    eig_tol : float or None, default None
        The eigenvalue cut of the KL modes.  None drops only the eigenvalues at or below the round-off
        floor of the decomposition (:func:`eig_floor`), whatever the data's units.  A number drops the
        modes below it, absolute, as the IDL predecessor's :data:`EIG_TOL_IDL` and runs made before
        2026-11-25 do.
    nan_fit : {"masked", "zero"}, default "masked"
        How the fit treats NaN.  "masked" fits each target, zone by zone, on the pixels where the target
        and every one of its references hold data, and leaves the zone's other pixels NaN for it.
        "zero" takes NaN as 0 in the basis and the projection, as runs made before 2026-11-28 do, and
        without NaN it is the same fit.
    nan_min_px : int, default 50
        Fewest pixels of a zone a masked fit takes.  With fewer, the zone stays NaN for the target.

    Notes
    -----
    "getzone2015" reproduces the sectors of the IDL predecessor's 2015 ``getzone`` routine.  The masked
    fit dates from 2026-11-28 (a user's note of 2026-11-27).
    """
    k_klip: int = 10
    inrad: float = 0.0
    outrad: float = 70.0
    n_ang: int = 1
    fast: bool = False
    angsep: float = 0.0          # in lambda/D of arc at the annulus mid radius
    anglemax: float = 360.0      # deg
    n_min_ref: int = 10
    spat_mean: bool = False
    temp_mean: bool = False
    k_scan: bool = False
    zone_center: Optional[Tuple[float, float]] = None
    threads: int = 1             # per-target work of the slow path spread over this many threads
    #: searched reference library (:mod:`klip_tpe.reflib`).  With one, ``ref_cube`` is a
    #: POOL rather than a fixed basis: every target frame gets its own best-matched subset
    #: of it, so RDI runs per target instead of from one shared basis.
    ref_lib: Optional[Any] = None
    ref_keep: Optional[Dict[str, int]] = None
    #: how the per-target path forms a target's reference covariance.  ``"target"``: from
    #: the references' pixels, ``R R^T`` for every target, all M modes formed and the first k
    #: kept, as always.  ``"zone"``: one Gram matrix ``G = D D^T`` per zone (the pool's under
    #: a searched library), each target's covariance read off it as ``G[refs, refs]``, and
    #: the target projected on its first k modes through ``G[t, refs]`` without forming them
    #: (:func:`klip_annular`).  The same KLIP to float64 rounding but not to the bit, since the
    #: Gram's dot products are summed in another order.  The fast path forms only its k modes.
    gram: str = "target"
    #: ``(inner, outer)`` px of the annulus whose mid radius turns ``angsep`` into degrees of
    #: rotation, when the zone reaches beyond it (``zone_in`` / ``zone_out`` of the reducer);
    #: None: the zone's own ``inrad`` and ``outrad``
    arc_radii: Optional[Tuple[float, float]] = None
    #: how the sectors' angles are measured about ``zone_center`` (:func:`zone_indices`)
    zone_angles: str = "ccw"
    #: whether a target's NaN pixels come out NaN rather than as minus the PSF model
    keep_nan: bool = True
    #: the eigenvalue cut: None the round-off floor (eig_floor), a number an absolute cut (EIG_TOL_IDL)
    eig_tol: Optional[float] = None
    #: NaN in the fit: "masked", each target on the pixels where it and all its references hold data,
    #: or "zero", NaN as 0, as runs made before 2026-11-28
    nan_fit: str = "masked"
    #: fewest pixels of a zone a masked fit takes, else the zone stays NaN for the target
    nan_min_px: int = 50


#: The FM's eigenvalue cut under an absolute cut, and the fraction of an eigenvalue by which two must
#: differ for the perturbation to divide by their difference (``multiklip.pro`` L365-403)
_FM_TOL = 1e-6


def _fm_valid(lam: np.ndarray, tol: Optional[float] = None) -> np.ndarray:
    """Return which modes the forward model keeps.

    Parameters
    ----------
    lam : ndarray
        Eigenvalues of the references' covariance matrix.
    tol : float or None, default None
        The absolute cut, None for the round-off floor (:func:`eig_floor`).

    Returns
    -------
    valid : ndarray of bool
        True for an eigenvalue above the cut.  Under an absolute cut the FM drops an eigenvalue equal
        to it, where the basis keeps it, as the IDL predecessor's ``multiklip.pro`` does.
    """
    lam = np.asarray(lam, float)
    return lam > eig_floor(lam, tol)


def klip_fm_zone(R: np.ndarray, Mref: Optional[np.ndarray], T: np.ndarray, Mtar: np.ndarray, k: int,
                 fm_selfsub: bool = True, eig: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None,
                 tol: Optional[float] = None, spat_mean: bool = False, temp_mean: bool = False) -> np.ndarray:
    """Forward-model a planet through KLIP in one zone (KLIP-FM, Pueyo 2016, to first order).

    The forward model includes the planet's over-subtraction and its self-subtraction, the change of
    the KL modes the planet in the references causes.  With the references' KL modes ``Z_k`` and
    their first-order change ``dZ_k``::

        FM = Mtar - sum_k [ <Mtar, Z_k> Z_k + <T, dZ_k> Z_k + <T, Z_k> dZ_k ]

    where ``<a, b>`` is a dot product over the zone's pixels.

    Parameters
    ----------
    R : ndarray, shape (nref, npx)
        Pixels of the nref reference frames in the zone, npx of them, NaN replaced by 0.
    Mref : ndarray or None
        Planet model in the reference frames, shape (nref, npx).  None, for a planet-free RDI
        library, leaves the KL modes unperturbed.
    T : ndarray, shape (ntar, npx)
        Pixels of the ntar target frames in the zone, before any mean is subtracted.
    Mtar : ndarray, shape (ntar, npx)
        Planet model in the target frames.
    k : int
        Number of KL modes.  0 returns ``Mtar``, less the means asked for.
    fm_selfsub : bool, default True
        Whether to include the self-subtraction terms, the two with ``dZ_k``.  False keeps only the
        over-subtraction, as a diagnostic.
    eig : tuple or None, default None
        Decomposition of ``R R^T`` already made for this ``R``, centered as asked, as its eigenvalues
        (the largest first), its eigenvectors, and its first ``k`` modes or None.  None decomposes again.
    tol : float or None, default None
        The eigenvalue cut, None for the round-off floor (:func:`eig_floor`) and a number for an
        absolute cut such as :data:`EIG_TOL_IDL`.
    spat_mean : bool, default False
        Whether KLIP subtracts each frame's mean over the zone (:attr:`KLIPParams.spat_mean`).
    temp_mean : bool, default False
        Whether KLIP subtracts the references' mean frame (:attr:`KLIPParams.temp_mean`).

    Returns
    -------
    fm : ndarray, shape (ntar, npx)
        Forward-modeled planet.

    Notes
    -----
    The first-order change comes from ``dC = R Mref^T + Mref R^T``, with ``l_k`` and ``u_k`` the
    eigenvalues and eigenvectors of ``R R^T`` and ``Z_k = R^T u_k / sqrt(l_k)``:
    ``dl_k = u_k . dC u_k``, ``du_k = sum_{j != k} (u_j . dC u_k) / (l_k - l_j) u_j`` over
    eigenvalues that differ by more than 1e-6 of ``|l_k|``, and
    ``dZ_k = -dl_k / (2 l_k) Z_k + (R^T du_k + Mref^T u_k) / sqrt(l_k)``.  The IDL predecessor
    does the same in ``multiklip.pro`` L365-403 (one basis) and L494-527 (per target), with 1e-6
    of ``max(|l_k|, 1)``, which an absolute ``tol`` keeps.  With the round-off floor every cut
    scales with the data, so a cube times ``s`` gives the forward model times ``s``.

    With ``spat_mean`` or ``temp_mean``, the references, the targets and the model in each are first
    centered as KLIP centers them (:func:`_klip_basis_eig`, :func:`_center_target`).  Each centering is
    linear, so the model in the centered frames is the model centered the same way, and the expansion
    above holds for them.  Until 2026-12-17 the forward model decomposed the raw frames under either
    flag, and so modeled KLIP without the means subtracted.
    """
    R = np.asarray(R, np.float64)
    T = np.asarray(T, np.float64)
    Mtar = np.asarray(Mtar, np.float64)
    if spat_mean or temp_mean:
        T = _center_target(T, R, spat_mean, temp_mean)
        R = _center_refs(R, spat_mean, temp_mean)
        if Mref is not None:
            Mref = np.asarray(Mref, np.float64)
            Mtar = _center_target(Mtar, Mref, spat_mean, temp_mean)
            Mref = _center_refs(Mref, spat_mean, temp_mean)
        elif spat_mean:
            # no model in the references, so their mean frame holds none
            Mtar = Mtar - Mtar.mean(axis=1, keepdims=True)
    nref = R.shape[0]
    nmod = int(min(max(k, 0), nref))
    if nmod == 0:
        return Mtar.copy()
    if eig is None:
        lam, U = _eig_desc(R @ R.T)
    else:
        lam, U = eig[0], eig[1]
    valid = _fm_valid(lam, tol)
    scale = np.where(valid, 1.0 / np.sqrt(np.where(valid, lam, 1.0)), 0.0)
    if eig is not None and eig[2] is not None:
        Zb = eig[2]
    else:
        Zb = ((U * scale[None, :]).T @ R)[:nmod]                # (nmod, npx)
    dZb = np.zeros_like(Zb)
    if Mref is not None and fm_selfsub:
        Mref = np.asarray(Mref, np.float64)
        G = R @ Mref.T
        dA = G + G.T                                            # symmetric dC
        Tk = dA @ U                                             # column k2 = dC u_k
        proj = U.T @ Tk                                         # proj[j, k2] = u_j . dC u_k
        idx = np.arange(nref)
        for k2 in range(nmod):
            if not valid[k2]:
                continue
            u_k = U[:, k2]
            dlam = proj[k2, k2]
            ddl = lam[k2] - lam
            # two eigenvalues closer than 1e-6 of this one are taken as one, and the IDL predecessor's
            # absolute cut floors that at 1e-6
            gap = _FM_TOL * (abs(lam[k2]) if tol is None else max(abs(lam[k2]), 1.0))
            ok = (idx != k2) & (np.abs(ddl) > gap)
            coef = np.where(ok, proj[:, k2] / np.where(ok, ddl, 1.0), 0.0)
            du = U @ coef
            term = du @ R + u_k @ Mref
            dZb[k2] = -dlam / (2.0 * lam[k2]) * Zb[k2] + term / np.sqrt(lam[k2])
    sM = Mtar @ Zb.T                                            # <M_i, Z_k>
    FM = Mtar - sM @ Zb                                         # over-subtraction
    if fm_selfsub and Mref is not None:
        sS = T @ Zb.T                                           # <S_i, Z_k>
        aS = T @ dZb.T                                          # <S_i, dZ_k>
        FM = FM - aS @ Zb - sS @ dZb                            # self-subtraction (perturbation)
    return FM


def klip_annular(cube: np.ndarray, angles: np.ndarray, p: KLIPParams, lam_over_d_px: float,
                 log=None, fm_cube: Optional[np.ndarray] = None, ref_cube: Optional[np.ndarray] = None,
                 fm_ref_cube: Optional[np.ndarray] = None, fm_selfsub: bool = True):
    """Run annular KLIP PSF subtraction on a cube and return each frame's residuals.

    For every target frame and every sector of the zone, it projects the frame onto the first
    ``p.k_klip`` KL modes of its references and subtracts that PSF model.  The modes come from one
    basis per sector (``p.fast``) or from each target's own references, chosen by the ADI rule
    (:func:`reference_mask`).  The residuals are neither derotated nor combined.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n science frames, ny by nx pixels each, not derotated, with the star at
        ``((nx-1)/2, (ny-1)/2)``.  Under ``p.nan_fit`` "masked" each target is fit, zone by zone, on the
        pixels where it and every one of its references hold data, and the zone's other pixels come out
        NaN for it.  Under "zero" NaN pixels enter the PSF model as 0, and with ``p.keep_nan`` a target's
        NaN pixels come out NaN.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.  Only the differences matter, so a constant
        offset such as true north can be left out.
    p : KLIPParams
        Settings of the subtraction.
    lam_over_d_px : float
        lambda/D in pixels, which converts ``p.angsep`` to degrees (:func:`arcdist_deg`).
    log : callable or None, default None
        Function called with a message when ``p.k_klip`` is capped (see Notes).  None stays silent.
    fm_cube : ndarray or None, default None
        Planet model cube aligned with ``cube``, for KLIP-FM.  Its forward-modeled residuals come
        back as a third output, and it does not go with ``p.k_scan``.
    ref_cube : ndarray or None, default None
        Reference frames for RDI, shape (m, ny, nx), or for ARDI the concatenation
        ``[ref, science]``.  The KL basis then comes from these frames, one basis for all targets
        unless ``p.ref_lib`` selects from them per target.  None takes the references from ``cube``.
    fm_ref_cube : ndarray or None, default None
        Planet model in ``ref_cube``, zeros for planet-free reference frames.  None leaves the modes
        unperturbed when ``ref_cube`` is given and takes ``fm_cube`` otherwise.
    fm_selfsub : bool, default True
        Whether to include KLIP-FM's self-subtraction terms.  False keeps only the
        over-subtraction, as a diagnostic.

    Returns
    -------
    residuals : ndarray, shape (n, ny, nx) or (k_klip, n, ny, nx)
        Residual frames in float32, with a first axis over the number of KL modes when
        ``p.k_scan``.  Pixels outside the zone, frames dropped for too few references and, with
        ``p.keep_nan``, the target's own NaN pixels are NaN.
    info : dict
        How the subtraction ran.  Its keys are listed under Notes.
    fm_residuals : ndarray, shape (n, ny, nx)
        [fm_cube given] Forward-modeled planet frames, in float32.

    Raises
    ------
    ValueError
        If ``p.gram`` is unknown, if ``fm_cube`` comes with ``p.k_scan`` or does not match ``cube``,
        or if ``ref_cube``'s frames are not the science frames' size.

    Notes
    -----
    ``info`` holds the path taken (``fast``, ``auto_fast``, ``rdi``, ``klip_gram``,
    ``library_as_adi``), ``arcdist`` (degrees of field rotation per lambda/D), the frame counts
    (``n_frames``, ``n_basis_frames``), the modes used (``k_requested``, ``k_effective``,
    ``k_capped``), each target's reference count before and after the fallback to all frames
    (``nref``, ``nref_used``) and the frames dropped (``dropped``, ``n_dropped``).  The per-target
    path also reports ``n_starved`` and ``drop_enabled``, and a searched library ``ref_keep`` and
    ``ref_metric``.  With ``p.keep_nan``, ``nan_target_px`` counts the target pixels in the zones that
    went back to NaN.  ``nan_fit`` names the NaN rule, and under "masked" ``masked_fits`` counts the
    (target, zone) pairs fit on part of the zone, ``masked_short`` those left NaN for fewer than
    ``p.nan_min_px`` pixels, and ``masked_px`` the target pixels with data the rule left out because a
    reference lacks data there.

    The masked fit (a user's note of 2026-11-27) leaves each target's model to the pixels where all its
    references hold data.  Zero-filled, a reference's NaN edge enters the basis as a step to 0, and a
    target pixel outside some references' data gets a model biased toward 0.  On the shared basis of the
    fast path the references are every basis frame, so each target is fit where it and all of them hold
    data, the targets with the same pixels on one basis.  On the zone Gram a target whose zone holds
    NaN in it or a reference is fit from its references' pixels, as the per-target path fits it.
    Without NaN the masked fit is the zero-filled one, to the bit.

    The per-target path (``p.fast`` False) drops targets with fewer than ``p.n_min_ref``
    references, unless that would leave fewer than ``max(n_min_ref, ceil(n/4))`` targets, and falls
    back to all other frames when fewer than 4 qualify.  With ``p.angsep`` 0 and ``p.anglemax`` past
    the sequence's PA span every target's references are all the other frames, so the fast path
    runs (``info['auto_fast']``).  A basis built from the science frames themselves (fast, no RDI)
    caps ``k_klip`` at n - 1, since n modes would subtract every frame from itself.

    The reducer then high-passes the residuals again, derotates them (:func:`derotate`) and combines
    them, by default with :func:`nw_ang_comb`::

        res, info = klip_annular(cube, angles, KLIPParams(k_klip=10, inrad=8, outrad=30), lam_over_d_px)
        image = nw_ang_comb(derotate(res, angles, truenorth), angles)
    """
    n, ny, nx = cube.shape
    angles = np.asarray(angles, float)
    k = int(max(p.k_klip, 0))
    fast = bool(p.fast)
    do_fm = fm_cube is not None
    gram = str(getattr(p, "gram", "target") or "target").lower()
    if gram not in ("target", "zone"):
        raise ValueError(f"KLIPParams.gram is 'target' or 'zone', not {getattr(p, 'gram', None)!r}")
    nan_fit = str(getattr(p, "nan_fit", "zero") or "zero").lower()
    if nan_fit not in NAN_FITS:
        raise ValueError(f"KLIPParams.nan_fit is one of {NAN_FITS}, not {getattr(p, 'nan_fit', None)!r}")
    masked = nan_fit == "masked"
    min_px = max(int(getattr(p, "nan_min_px", 50) or 0), 1)
    if do_fm and p.k_scan:
        raise ValueError("KLIP-FM is fixed-k: not supported with k_scan")
    if do_fm and fm_cube.shape != cube.shape:
        raise ValueError("fm_cube must be frame-aligned with cube")
    rdi = ref_cube is not None
    use_lib = rdi and p.ref_lib is not None
    lib_as_adi = False
    if use_lib and p.ref_lib.is_plain_adi(dict(p.ref_keep or {})):
        # the counts leave nothing but the rotating sequence itself: that is the ADI
        # reduction, taken as the ADI code takes it, so no reference frames means exactly
        # no reference frames
        use_lib, rdi, lib_as_adi = False, False, True
    if rdi:
        if ref_cube.shape[1:] != (ny, nx):
            raise ValueError("ref_cube must have the science frame size")
        # A fixed reference cube is one basis for every target (refsel=0 + /fast in the
        # IDL predecessor).  A searched library is not: each target keeps its own
        # best-matched subset, so the basis changes frame to frame and the per-target path
        # has to run.
        fast = not use_lib
    paspan = float(angles.max() - angles.min()) if n >= 2 else 0.0
    auto_fast = False
    # The auto-fast shortcut says: with no angular exclusion asked for, a per-target basis
    # would be the same frames for every target, so build it once.  That reasoning fails
    # the moment a searched library is in play -- there the per-target basis differs by
    # construction -- so the shortcut has to stand down.
    if not fast and not use_lib and p.angsep <= 0 and p.anglemax >= paspan:
        fast, auto_fast = True, True
    a_in, a_out = (p.inrad, p.outrad) if p.arc_radii is None else (float(p.arc_radii[0]), float(p.arc_radii[1]))
    arc = arcdist_deg(a_in, a_out, lam_over_d_px)
    angsep_deg = p.angsep * abs(arc)
    # A shared basis built from the frames it is about to subtract (fast/auto_fast without
    # RDI: R = D) spans those frames exactly, so mode n annihilates every one of them and
    # the residual is float64 round-off -- an image of ~1e-15 whose S/N is the ratio of two
    # round-off numbers, i.e. an O(1) RANDOM draw that an optimizer will happily chase.
    # klip_basis silently clamps k to the row count, so nothing errors and nothing warns.
    # The per-target path is safe (reference_mask drops the target) and so is RDI (the basis
    # frames are not the target frames); only this combination has to be capped.
    k_req, k_capped = k, False
    if fast and not rdi and n >= 2 and k >= n:
        k, k_capped = n - 1, True
        if log is not None:
            log(f"  k_klip={k_req} >= {n} basis frames and the basis is built from the science "
                f"frames themselves: capped to {k} (k={k_req} would subtract every frame from "
                f"itself and leave only round-off)")
    info = {"fast": fast, "auto_fast": auto_fast, "arcdist": arc, "n_frames": n, "n_dropped": 0,
            "rdi": rdi, "n_basis_frames": int(ref_cube.shape[0]) if rdi else n, "fm": do_fm,
            "library_as_adi": lib_as_adi,
            "k_requested": int(k_req), "k_effective": int(k), "k_capped": bool(k_capped),
            "fm_selfsub": bool(fm_selfsub) if do_fm else None, "klip_gram": gram, "nan_fit": nan_fit}
    # the masked fit's counts, per target so the threads write apart: (target, zone) pairs fitted on a
    # subset of the zone, those left NaN for too few pixels, and the pixels with data the rule left out
    m_fit, m_short, m_lost = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)

    def _masked_info():
        if masked:
            info.update(masked_fits=int(m_fit.sum()), masked_short=int(m_short.sum()),
                        masked_px=int(m_lost.sum()))

    # A k-scan returns one image per requested k, and that count must NOT depend on the cap:
    # a PartitionedReducer stacks the per-partition scans, and two channels whose binned
    # frame counts differ by one would cap differently and produce stacks of different
    # length ("all input arrays must have the same shape").  Slices past the cap repeat the
    # capped result, which is what the non-scan path returns for those k anyway.
    shape_out = (k_req, n, ny, nx) if p.k_scan else (n, ny, nx)
    out = np.full(shape_out, np.nan, np.float32)
    flat = cube.reshape(n, ny * nx)
    fm_flat = fm_cube.reshape(n, ny * nx) if do_fm else None
    fm_out = np.full((n, ny, nx), np.nan, np.float32) if do_fm else None
    ref_flat = ref_cube.reshape(ref_cube.shape[0], ny * nx) if rdi else None
    fmref_flat = fm_ref_cube.reshape(fm_ref_cube.shape[0], ny * nx) if (rdi and fm_ref_cube is not None) else None

    zones = []
    for jj in range(int(max(p.n_ang, 1))):
        a0 = jj * 360.0 / p.n_ang
        a1 = min((jj + 1) * 360.0 / p.n_ang, 360.0)
        idx = zone_indices((ny, nx), p.inrad, p.outrad, a0, a1, p.zone_center, p.zone_angles)
        if idx.size:
            zones.append(idx)

    def _basis(R):
        # the modes, eigenvalues and eigenvectors.  The zone mode forms only the k modes it uses.
        if k == 0:
            return np.zeros((0, R.shape[1])), None, None
        Z, lam, V, _ = _klip_basis_eig(R, k, p.spat_mean, p.temp_mean, tol=p.eig_tol, only_k=(gram == "zone"))
        return Z, lam, V

    def _fm_eig(R, Z, lam, V):
        # The basis' decomposition, handed to klip_fm_zone so it is not made twice.  Both decompose
        # the references centered as asked, and the FM takes the basis' modes only where its
        # eigenvalue cut keeps the same ones (an absolute cut's differ at lambda == tol).
        if lam is None:
            return None
        nmod = min(k, R.shape[0])
        valid = _fm_valid(lam, p.eig_tol)[:nmod]
        sf = np.where(valid, 1.0 / np.sqrt(np.where(valid, lam[:nmod], 1.0)), 0.0)
        return lam, V, (Z[:nmod] if np.array_equal(_basis_scale(lam, p.eig_tol)[:nmod], sf) else None)

    def _project(T, Z, kk):
        # T (t, N), Z (m, N) orthonormal rows -> residuals for modes 0..kk-1
        if kk == 0:
            return T.copy()
        S = T @ Z[:kk].T
        return T - S @ Z[:kk]

    def _zero_nan(A):
        return np.where(np.isfinite(A), A, 0.0)

    def _nan_back():
        # a target pixel without data came out as minus the PSF model: put its NaN back
        if not getattr(p, "keep_nan", True):
            return
        nbad = 0
        for idx in zones:
            bad = ~np.isfinite(flat[:, idx])
            if not bad.any():
                continue
            nbad += int(bad.sum())
            for arr in ([out[kk] for kk in range(out.shape[0])] if p.k_scan else [out]) + \
                    ([fm_out] if fm_out is not None else []):
                o = arr.reshape(n, ny * nx)
                sub = o[:, idx]
                sub[bad] = np.nan
                o[:, idx] = sub
        info["nan_target_px"] = nbad

    def _fast_masked(idx):
        # The masked fit on the shared basis: target t on P = the pixels where it and every basis frame
        # hold data, the targets with the same P on one basis.  For ADI the basis frames are the targets
        # themselves, so P is the pixels every frame holds, the same for all.
        Draw = flat[:, idx].astype(np.float64)
        Rraw = ref_flat[:, idx].astype(np.float64) if rdi else Draw
        Pt = np.isfinite(Draw) & np.isfinite(Rraw).all(axis=0)[None, :]
        uniq, inv = np.unique(Pt, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        o = out.reshape(n, ny * nx) if not p.k_scan else None
        for u in range(uniq.shape[0]):
            P, ts = uniq[u], np.flatnonzero(inv == u)
            if int(P.sum()) < min_px:
                m_short[ts] += 1
                continue
            m_fit[ts] += int(not P.all())
            m_lost[ts] += (np.isfinite(Draw[ts]) & ~P[None, :]).sum(axis=1)
            cols = idx[P]
            R = Rraw[:, P]
            Z, lam, V = _basis(R)
            T = _center_target(Draw[ts][:, P], R, p.spat_mean, p.temp_mean)
            kk_max = min(Z.shape[0], k)
            if p.k_scan:
                S = T @ Z.T
                for kk in range(k_req):
                    m = min(kk + 1, kk_max)
                    out[kk].reshape(n, ny * nx)[np.ix_(ts, cols)] = T - S[:, :m] @ Z[:m] if m else T
            else:
                o[np.ix_(ts, cols)] = _project(T, Z, kk_max)
            if do_fm:
                fm_all = _zero_nan(fm_flat[:, idx].astype(np.float64))
                if not rdi:
                    Mref = fm_all[:, P]                           # ADI: refs == science frames
                elif fmref_flat is not None:
                    Mref = _zero_nan(fmref_flat[:, idx].astype(np.float64))[:, P]
                else:
                    Mref = None
                fm_out.reshape(n, ny * nx)[np.ix_(ts, cols)] = klip_fm_zone(
                    R, Mref, Draw[ts][:, P], fm_all[ts][:, P], k, fm_selfsub, eig=_fm_eig(R, Z, lam, V),
                    tol=p.eig_tol, spat_mean=p.spat_mean, temp_mean=p.temp_mean)

    if fast:
        nbasis = ref_flat.shape[0] if rdi else n
        info["nref"] = np.full(n, nbasis - (0 if rdi else 1))
        info["nref_used"] = info["nref"].copy()
        info["dropped"] = np.zeros(n, bool)
        for idx in zones:
            if masked and not (np.isfinite(flat[:, idx]).all() and (not rdi or np.isfinite(ref_flat[:, idx]).all())):
                _fast_masked(idx)
                continue
            D = _zero_nan(flat[:, idx].astype(np.float64))          # science frames in the zone
            R = _zero_nan(ref_flat[:, idx].astype(np.float64)) if rdi else D
            Z, lam, V = _basis(R)
            T = _center_target(D, R, p.spat_mean, p.temp_mean)
            kk_max = min(Z.shape[0], k)
            if p.k_scan:
                S = T @ Z.T
                for kk in range(k_req):
                    m = min(kk + 1, kk_max)                 # past the cap: repeat the cap
                    res = T - S[:, :m] @ Z[:m] if m else T.copy()
                    o = out[kk].reshape(n, ny * nx)
                    o[:, idx] = res
            else:
                res = _project(T, Z, kk_max)
                o = out.reshape(n, ny * nx)
                o[:, idx] = res
            if do_fm:
                Mtar = _zero_nan(fm_flat[:, idx].astype(np.float64))
                if not rdi:
                    Mref = Mtar                                   # ADI: refs == science frames
                elif fmref_flat is not None:
                    Mref = _zero_nan(fmref_flat[:, idx].astype(np.float64))
                else:
                    Mref = None                                   # RDI without a ref model: no self-sub
                fo = fm_out.reshape(n, ny * nx)
                fo[:, idx] = klip_fm_zone(R, Mref, D, Mtar, k, fm_selfsub, eig=_fm_eig(R, Z, lam, V),
                                          tol=p.eig_tol, spat_mean=p.spat_mean, temp_mean=p.temp_mean)
        _nan_back()
        _masked_info()
        return (out, info, fm_out) if do_fm else (out, info)

    # ---- per-target (slow) path -------------------------------------------
    keep = dict(p.ref_keep or {}) if use_lib else {}
    if use_lib:
        if p.ref_lib.n_target != n:
            raise ValueError(f"reference library was built for {p.ref_lib.n_target} target "
                             f"frames, this cube has {n}")
        # the census before any fallback, as reference_mask's is: a rotation group counts
        # the rows the ADI rule admits, so the starved-target rule reads the same number
        # with and without a library
        nref = np.array([p.ref_lib.select(t, keep, angsep_deg, p.anglemax, census=True).size for t in range(n)])
        info["ref_keep"] = {g.name: int(keep.get(g.name, g.max_keep)) for g in p.ref_lib.groups}
        info["ref_metric"] = p.ref_lib.metric
    else:
        nref = np.array([reference_mask(angles, t, angsep_deg, p.anglemax).sum() for t in range(n)])
    nstarv = int((nref < p.n_min_ref).sum())
    do_drop = (n - nstarv) >= max(p.n_min_ref, int(np.ceil(0.25 * n)))
    info["n_starved"] = nstarv
    info["drop_enabled"] = bool(do_drop)
    info["nref"] = nref
    nref_used = nref.copy()
    dropped = np.zeros(n, bool)
    zone_data = [flat[:, idx].astype(np.float64) for idx in zones]
    #: where the BASIS rows come from -- the library pool under a searched library, the
    #: science cube itself otherwise.  ``refs`` indexes whichever of the two it is.
    basis_flat = ref_flat if use_lib else flat
    basis_zone = [basis_flat[:, idx].astype(np.float64) for idx in zones] if use_lib else zone_data
    n_basis = basis_flat.shape[0]
    # the masked fit: which frames hold data at each pixel of each zone, and the zones with any NaN
    zone_fin = [np.isfinite(D) for D in zone_data] if masked else []
    basis_fin = ([np.isfinite(BD) for BD in basis_zone] if use_lib else zone_fin) if masked else []
    zone_nan = [not (zf.all() and bf.all()) for zf, bf in zip(zone_fin, basis_fin)]
    # gram="zone": one Gram matrix per zone, made before the targets.  A target's covariance
    # is the submatrix of it at its references, its products with them are its row, and its
    # projection on the first k modes is a weighted sum of the reference frames, so no target
    # forms its covariance or its modes from the pixels.  temp_mean centers on each target's
    # own reference set, which no single Gram holds, so it keeps the per-target path.
    zone_gram = gram == "zone" and k > 0 and not p.temp_mean
    info["klip_gram"] = "zone" if zone_gram else "target"
    zgram = []
    if zone_gram:
        for D, BD in zip(zone_data, basis_zone):
            zd = _zero_nan(D)
            if p.spat_mean:
                zd = zd - zd.mean(axis=1, keepdims=True)     # each frame's own mean, as klip_basis takes it
            if use_lib:
                bzd = _zero_nan(BD)
                if p.spat_mean:
                    bzd = bzd - bzd.mean(axis=1, keepdims=True)
                zgram.append((zd, bzd, bzd @ bzd.T, zd @ bzd.T))
            else:
                G = zd @ zd.T
                zgram.append((zd, zd, G, G))

    def _fm_models(t, refs, idx):
        # the planet model in the references and in the target, as the FM takes them
        mflat = fmref_flat if (use_lib and fmref_flat is not None) else fm_flat
        if use_lib and fmref_flat is None:
            Mref = None            # library RDI with no model in the references
        else:
            Mref = _zero_nan(mflat[refs][:, idx].astype(np.float64))
        return Mref, _zero_nan(fm_flat[t:t + 1, idx].astype(np.float64))

    def _zone_target(t, r, zi, idx, D, BD, refs):
        zd, bzd, G, X = zgram[zi]
        T = zd[t]                                       # zero-filled (and centered), as T below
        kk_max = min(k, r.size)
        if kk_max == 0:
            res = T[None, :]
            lam = V = None
        else:
            lam, V = _eig_desc(G[np.ix_(r, r)])
            Vk = V[:, :kk_max]
            # T's coefficient on mode m is (G[t, r] . v_m) / sqrt(lambda_m), and mode m is
            # R^T v_m / sqrt(lambda_m): the projection is w . R with w = V_k c
            c = (X[t, r] @ Vk) * _basis_scale(lam, p.eig_tol)[:kk_max] ** 2
            if p.k_scan:
                W = np.zeros((kk_max, bzd.shape[0]))
                W[:, r] = np.cumsum(Vk * c[None, :], axis=1).T     # row m: the weights of modes 0..m
                res = T[None, :] - W @ bzd
            else:
                w = np.zeros(bzd.shape[0])
                w[r] = Vk @ c
                res = (T - w @ bzd)[None, :]
        if p.k_scan:
            for kk in range(k_req):
                out[kk, t].reshape(-1)[idx] = res[min(kk, res.shape[0] - 1)]
        else:
            out[t].reshape(-1)[idx] = res[0]
        if do_fm:
            Mref, Mtar = _fm_models(t, refs, idx)
            if p.spat_mean or lam is None:
                # the FM takes the raw frames and centers them, which the centered Gram does not hold
                R = _zero_nan(BD[refs])
                fm = klip_fm_zone(R, Mref, _zero_nan(D[t:t + 1]), Mtar, k, fm_selfsub, tol=p.eig_tol,
                                  spat_mean=p.spat_mean, temp_mean=p.temp_mean)
            else:
                R = bzd[r]
                valid = _fm_valid(lam, p.eig_tol)
                sf = np.where(valid, 1.0 / np.sqrt(np.where(valid, lam, 1.0)), 0.0)
                Zb = (V[:, :kk_max] * sf[None, :kk_max]).T @ R
                fm = klip_fm_zone(R, Mref, zd[t:t + 1], Mtar, k, fm_selfsub, eig=(lam, V, Zb), tol=p.eig_tol)
            fm_out[t].reshape(-1)[idx] = fm[0]

    def _masked_target(t, refs, zi, idx, D, BD, P):
        # target t on P, the zone's pixels where it and every one of its references hold data; the
        # rest of the zone stays NaN for it
        if int(P.sum()) < min_px:
            m_short[t] += 1
            return
        m_fit[t] += 1
        m_lost[t] += int((zone_fin[zi][t] & ~P).sum())
        cols = idx[P]
        R = BD[refs][:, P]
        Z, lam, V = _basis(R)
        T = D[t:t + 1][:, P]
        Star = T.copy()                   # the raw target, as the FM takes it below
        T = _center_target(T, R, p.spat_mean, p.temp_mean)
        kk_max = min(Z.shape[0], k)
        if p.k_scan:
            S = T @ Z.T
            for kk in range(k_req):
                m = min(kk + 1, kk_max)
                out[kk, t].reshape(-1)[cols] = (T - S[:, :m] @ Z[:m] if m else T)[0]
        else:
            out[t].reshape(-1)[cols] = _project(T, Z, kk_max)[0]
        if do_fm:
            Mref, Mtar = _fm_models(t, refs, idx)
            fm_out[t].reshape(-1)[cols] = klip_fm_zone(R, None if Mref is None else Mref[:, P], Star, Mtar[:, P], k,
                                                       fm_selfsub, eig=_fm_eig(R, Z, lam, V), tol=p.eig_tol,
                                                       spat_mean=p.spat_mean, temp_mean=p.temp_mean)[0]

    def _target(t):
        if do_drop and nref[t] < p.n_min_ref:
            dropped[t] = True
            return                        # frame stays NaN
        if use_lib:
            refs = p.ref_lib.mask(t, keep, n_basis, angsep_deg, p.anglemax)
            if refs.sum() < 2:
                # every eligible frame, rather than a basis of one: the counts came from
                # the optimizer and a starved draw should score badly, not crash
                refs = np.zeros(n_basis, bool)
                for g in p.ref_lib.groups:
                    refs[p.ref_lib.eligible(t, g)] = True
        else:
            refs = reference_mask(angles, t, angsep_deg, p.anglemax)
            if refs.sum() < 4:
                refs = np.ones(n, bool)
                refs[t] = False
        nref_used[t] = int(refs.sum())
        r = np.flatnonzero(refs) if zone_gram else None
        for zi, (idx, D, BD) in enumerate(zip(zones, zone_data, basis_zone)):
            if masked and zone_nan[zi]:
                P = zone_fin[zi][t] & basis_fin[zi][refs].all(axis=0)
                if not P.all():
                    _masked_target(t, refs, zi, idx, D, BD, P)
                    continue
            if zone_gram:
                _zone_target(t, r, zi, idx, D, BD, refs)
                continue
            R = _zero_nan(BD[refs])
            Z, lam, V = _basis(R)
            T = _zero_nan(D[t:t + 1].copy())
            Star = T.copy()               # raw target (the FM uses the un-adjusted stellar frame, L493)
            T = _center_target(T, R, p.spat_mean, p.temp_mean)
            kk_max = min(Z.shape[0], k)
            if p.k_scan:
                S = T @ Z.T
                for kk in range(k_req):
                    m = min(kk + 1, kk_max)                 # past the cap: repeat the cap
                    out[kk, t].reshape(-1)[idx] = (T - S[:, :m] @ Z[:m] if m else T)[0]
            else:
                out[t].reshape(-1)[idx] = _project(T, Z, kk_max)[0]
            if do_fm:
                Mref, Mtar = _fm_models(t, refs, idx)
                fm_out[t].reshape(-1)[idx] = klip_fm_zone(R, Mref, Star, Mtar, k, fm_selfsub,
                                                          eig=_fm_eig(R, Z, lam, V), tol=p.eig_tol,
                                                          spat_mean=p.spat_mean, temp_mean=p.temp_mean)[0]

    nthr = int(max(getattr(p, "threads", 1), 1))
    if nthr > 1 and n > 1:
        # targets write disjoint frames of ``out`` -> thread safe; BLAS pinned to 1 thread each
        from .parallel import single_blas_thread, target_pool
        with single_blas_thread():
            list(target_pool(nthr).map(_target, range(n)))
    else:
        for t in range(n):
            _target(t)
    info["n_dropped"] = int(dropped.sum())
    info["nref_used"] = nref_used
    info["dropped"] = dropped
    _nan_back()
    _masked_info()
    return (out, info, fm_out) if do_fm else (out, info)
