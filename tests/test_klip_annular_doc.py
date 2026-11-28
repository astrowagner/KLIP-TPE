"""``klip_annular``'s inputs and outputs, as its docstring and docs/BACKENDS.md give them.

From Vivek Vijayakumar's question of 2026-11-11, whether the function's inputs and outputs are
documented anywhere.  What must hold:

* The residuals are float32 ``(n, ny, nx)``, or ``(k_klip, n, ny, nx)`` with ``k_scan``: NaN
  outside the zones and in dropped frames, finite inside, where an input NaN gives a finite
  residual.
* ``info`` holds the documented keys on both paths, and the per-target path its two more.
* With ``fm_cube`` a third, frame-aligned element comes back.
* Only the angles' differences matter: an offset gives the same residuals.
* The documented chain, ``nw_ang_comb(derotate(res, angles, truenorth), angles)``, is what the
  reducer's ``_subtract`` gives without its second high-pass.
* Every field of ``KLIPParams`` has an entry in its docstring, of 1 to 3 sentences, as the
  documentation rule of ``tests/test_docstrings.py`` asks.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np

from klip_tpe.injection import GaussianPSF
from klip_tpe.klip import KLIPParams, derotate, klip_annular, nw_ang_comb, zone_indices
from klip_tpe.reducer import KLIPReducer, ReductionRequest
from klip_tpe.synthetic import synthetic_klip_dataset

DOCUMENTED = {"fast", "auto_fast", "rdi", "klip_gram", "library_as_adi", "arcdist", "n_frames", "n_basis_frames",
              "k_requested", "k_effective", "k_capped", "fm", "fm_selfsub", "nref", "nref_used", "dropped",
              "n_dropped"}


def _data(n=24, size=61):
    """Make a small synthetic ADI dataset.

    Parameters
    ----------
    n : int, default 24
        Number of frames.
    size : int, default 61
        Width and height of each frame, in pixels.

    Returns
    -------
    ds : object
        The dataset :func:`klip_tpe.synthetic.synthetic_klip_dataset` gives.
    cube : ndarray, shape (n, size, size)
        Its frames, in float32.
    ang : ndarray, shape (n,)
        Its parallactic angles, in degrees.
    """
    ds = synthetic_klip_dataset(nframes=n, size=size, pa_span=40, seed=2)
    return ds, np.asarray(ds.cube, np.float32), np.asarray(ds.angles, float)


def test_the_documented_inputs_and_outputs():
    """Check the shapes, NaN pattern and ``info`` keys the docstring of ``klip_annular`` documents."""
    _, cube, ang = _data()
    cube = cube.copy()
    cube[:, 30, 45] = np.nan                            # a pixel inside the zone, NaN in every frame
    cube[::3, 22, 40] = np.nan                          # and one NaN in some frames
    n, ny, nx = cube.shape
    inside = np.zeros(ny * nx, bool)
    inside[zone_indices((ny, nx), 8, 25, 0, 360)] = True
    inside = inside.reshape(ny, nx)
    for fast in (False, True):
        # the zero-filled fit and its keep_nan; the masked fit, the default, below
        p = KLIPParams(k_klip=5, inrad=8, outrad=25, n_ang=2, fast=fast, angsep=0.5, anglemax=90, n_min_ref=3,
                       nan_fit="zero")
        res, info = klip_annular(cube, ang, p, 4.0)
        assert res.dtype == np.float32 and res.shape == (n, ny, nx)
        kept = ~np.asarray(info["dropped"], bool)
        assert kept.any() and np.isnan(res[:, ~inside]).all()
        fin = np.isfinite(cube[kept][:, inside])
        assert np.isfinite(res[kept][:, inside][fin]).all(), "finite inside the zones, where the target has data"
        assert np.isnan(res[kept][:, inside][~fin]).all(), "NaN where the target was NaN (keep_nan)"
        assert info["nan_target_px"] == int((~np.isfinite(cube[:, inside])).sum())
        old, _ = klip_annular(cube, ang, KLIPParams(**{**p.__dict__, "keep_nan": False}), 4.0)
        assert np.isfinite(old[kept][:, inside]).all(), "zero-filled, finite where the input was NaN too"
        assert np.isnan(res[~kept]).all()
        # the masked fit leaves out, besides the target's own NaN, the pixels a reference lacks
        m, minfo = klip_annular(cube, ang, KLIPParams(**{**p.__dict__, "nan_fit": "masked"}), 4.0)
        assert not np.isfinite(m[kept][:, inside][~fin]).any()
        assert np.isfinite(m[kept][:, inside]).sum() < fin.sum()
        assert minfo["nan_fit"] == "masked" and minfo["masked_fits"] > 0 and minfo["masked_px"] > 0
        assert DOCUMENTED <= set(info), DOCUMENTED - set(info)
        assert info["n_frames"] == n and np.asarray(info["nref"]).shape == (n,)
        if not fast:
            assert {"n_starved", "drop_enabled"} <= set(info)
        # only the angles' differences matter
        res2, _ = klip_annular(cube, ang + 37.0, p, 4.0)
        assert np.array_equal(res, res2, equal_nan=True)
    scan, _ = klip_annular(cube, ang, KLIPParams(k_klip=4, inrad=8, outrad=25, k_scan=True, n_min_ref=3), 4.0)
    assert scan.shape == (4, n, ny, nx) and scan.dtype == np.float32
    out = klip_annular(cube, ang, KLIPParams(k_klip=4, inrad=8, outrad=25, n_min_ref=3), 4.0,
                       fm_cube=np.zeros_like(cube))
    assert len(out) == 3 and out[2].shape == (n, ny, nx) and out[2].dtype == np.float32


def test_the_documented_chain_is_the_reducers():
    """Check that the documented chain gives the image the reducer's ``_subtract`` gives."""
    ds, cube, ang = _data()
    red = KLIPReducer(ds, pxscale=0.05, lam_m=3.8e-6, diam_m=8.2, injection_model=GaussianPSF(3.0, star_flux=1e4),
                      fwhm_px=3.0, outrad_cap=28)
    p = KLIPParams(k_klip=6, inrad=8, outrad=25, n_ang=1, angsep=0.5, anglemax=90, n_min_ref=3)
    img, fm_img, info = red._subtract(cube, ang, p, {"comb_type": "nwadi", "fm_selfsub": True, "post_hp": False},
                                      0, ReductionRequest({}), None, None, None, {})
    res, _ = klip_annular(cube, ang, p, red.lam_over_d_px)
    doc = nw_ang_comb(derotate(res, ang, red.truenorth), ang)
    assert fm_img is None and img.shape == cube.shape[1:]
    assert np.array_equal(np.asarray(img, float), np.asarray(doc, float), equal_nan=True)


def _doc_entries(doc: str):
    """Read the ``name : type`` entries of a numpydoc docstring, each with its description.

    Parameters
    ----------
    doc : str
        The docstring.

    Returns
    -------
    out : dict of str to str
        Description of each entry, its lines joined by spaces.
    """
    lines = doc.splitlines()
    out = {}
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*)(\w+) : ", ln)
        if not m:
            continue
        ind = len(m.group(1))
        body = []
        for nxt in lines[i + 1:]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= ind:
                break
            body.append(nxt.strip())
        out[m.group(2)] = " ".join(b for b in body if b)
    return out


def test_every_klipparams_field_is_explained_in_one_to_three_sentences():
    """Check that every field of ``KLIPParams`` has an entry of 1 to 3 sentences."""
    from klip_tpe.klip import KLIPParams
    entries = _doc_entries(KLIPParams.__doc__)
    for f in dataclasses.fields(KLIPParams):
        assert f.name in entries, f"KLIPParams.{f.name} has no entry in the docstring"
        n = len([x for x in re.split(r"(?<=[.!?])\s+", entries[f.name]) if x])
        assert 1 <= n <= 3, f"KLIPParams.{f.name}: {n} sentences"
