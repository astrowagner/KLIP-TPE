"""The pyKLIP backend (https://pyklip.readthedocs.io).

* :class:`PyKLIPReducer` sends the search's prepared cube through
  ``pyklip.parallelized.klip_parallelized``, in ADI, RDI or ADI+RDI with the ``klip``, ``nmf`` or
  ``empca`` algorithm.  The derotation and combination are this package's own, so the conventions
  match the other backends.  The searched parameters map onto pyKLIP's:

  ==============  ==========================================================
  ``k_klip``       ``numbasis`` (a k-scan asks for ``numbasis = 1..k`` in one call)
  ``n_ang``        ``subsections``
  ``inrad/outrad`` ``IWA`` and ``OWA``, with ``annuli = n_annuli`` (default 1)
  ``angsep``       ``movement = max(angsep * lambda/D, 1e-6)`` px, 0 for the frame itself only
  ``anglemax``     ``maxrot``
  ``bin, filter, corr_thresh, noise_max, coronoise_max``  handled before pyKLIP
  ==============  ==========================================================

* :func:`dataset_from_pyklip` turns any ``pyklip.instruments.Instrument.Data`` object (GPI, CHARIS,
  JWST from spaceKLIP, GenericData and others) into :class:`~klip_tpe.reducer.Dataset` objects.  The
  frames are centered again on a common pixel, cropped and split into partitions, by default one per
  ``filenums`` group, an exposure or a roll, or none with ``partition_by=None``.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from ..klip import derotate, nw_ang_comb
from ..reducer import Dataset, KLIPParams, KLIPReducer

__all__ = ["PyKLIPReducer", "dataset_from_pyklip", "MIN_MOVEMENT_PX"]

#: Smallest ``movement`` handed to pyKLIP.  Its reference selection is ``moves >= movement``
#: with no other exclusion, so 0 puts the target frame in its own basis (see ``_subtract``);
#: 1e-6 px excludes only frames with no motion at all.
MIN_MOVEMENT_PX = 1e-6


def _require_pyklip():
    """Import pyKLIP and set it up for a search.

    It checks pyKLIP against this numpy (:func:`_check_pyklip_numpy`), quiets its progress bars
    (:func:`_quiet_pyklip_progress`) and chooses how its worker pools start (:func:`_pyklip_start_method`).

    Raises
    ------
    ImportError
        If pyklip is missing, or needs a newer numpy than this environment has.
    """
    try:
        import pyklip.parallelized as par  # noqa: F401
        import pyklip.klip as pk
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyKLIPReducer needs pyklip: pip install pyklip") from exc
    _check_pyklip_numpy(pk)
    _quiet_pyklip_progress(par)
    _pyklip_start_method(par)


def _pyklip_start_method(par) -> None:
    """Choose how pyKLIP starts the worker pool it builds for every reduction.

    ``klip_parallelized`` creates a new ``multiprocessing.Pool`` on each call, so a search starts
    workers thousands of times.  They come from a ``forkserver``, one server process with numpy,
    scipy and pyklip imported, the workers forked from it, on Linux and macOS alike (Windows keeps
    ``spawn``).  ``KLIP_TPE_PYKLIP_START`` overrides, with ``spawn``, ``fork`` or ``forkserver``.
    The arithmetic does not change, only how the workers come to exist.

    Parameters
    ----------
    par : module
        ``pyklip.parallelized``, whose ``mp`` this replaces with a :class:`_NoMainContext`.

    Returns
    -------
    par : module
        Its ``mp`` replaced with a :class:`_NoMainContext` of the start method chosen, and ``_klip_tpe_start`` set
        to the method's name, unless that method is already set.

    Notes
    -----
    Under ``spawn``, macOS's default, each worker is a new interpreter that imports numpy, scipy and
    pyklip first.  A three-draw MIRI evaluation then took 18.0 and 12.6 s against 8.7 and 4.0 s from
    the forkserver.  Under ``fork``, Linux's default until Python 3.14, each worker is forked from the
    run's own process while its other threads run, the heartbeat, the panel pipes and the reduction
    pools.  A worker forked while another thread holds a lock starts with that lock taken for good, and
    pyKLIP's ``join()`` then waits for it forever.  Tutorial 03 hung that way twice on patrick, at
    evaluations 295 and 151 of its forward-modeled search (FLIP note, 2026-11-20).  The forkserver is a
    single-threaded process, so its workers start clean.  Its pools never import the run's main script
    (:class:`_NoMainContext`), so a script without an ``if __name__ == "__main__":`` guard, such as a
    tutorial run as a script, works too.
    """
    name = os.environ.get("KLIP_TPE_PYKLIP_START", "").strip().lower()
    if not name:
        name = "spawn" if sys.platform == "win32" else "forkserver"
    if getattr(par, "_klip_tpe_start", None) == name:
        return
    import multiprocessing
    ctx = multiprocessing.get_context(name)
    if name == "forkserver":
        # this module too, for the workers' initializer (_pool_worker_init), so no worker imports it
        ctx.set_forkserver_preload(["numpy", "scipy.ndimage", "pyklip.parallelized", "klip_tpe.backends.pyklip"])
    par.mp = _NoMainContext(ctx)
    par._klip_tpe_start = name


#: one pool at a time hides the main module, so two threads never restore each other's
_MAIN_LOCK = threading.Lock()


@contextlib.contextmanager
def _main_hidden():
    """Hide the main module's ``__file__`` and ``__spec__`` from the processes started meanwhile.

    A ``forkserver`` or ``spawn`` worker imports the parent's main script first, as ``__mp_main__``,
    found by those two attributes.  Without them the worker leaves the main module alone, as it does
    for an interactive session or a notebook.

    Yields
    ------
    None
        The attributes are back when the block ends, however it ends.
    """
    m = sys.modules.get("__main__")
    if m is None:
        yield
        return
    has_file = "__file__" in vars(m)
    path = vars(m).get("__file__")
    spec = getattr(m, "__spec__", None)
    try:
        if has_file:
            del m.__file__
        m.__spec__ = None
        yield
    finally:
        if has_file:
            m.__file__ = path
        m.__spec__ = spec


def _pool_worker_init(init, initargs) -> None:
    """Start a pyKLIP pool worker: SIGINT ignored, then pyKLIP's own initializer.

    A Ctrl-C goes to the run's whole process group.  A worker that takes it as ``KeyboardInterrupt``
    dies inside the pool, which never gives its task to another worker, so pyKLIP's wait for that task
    never returns and the run stays stuck.  A worker that ignores it finishes its task, and the
    ``KeyboardInterrupt`` reaches the run's main thread alone, as with klip-tpe's own workers
    (:func:`klip_tpe.parallel._worker_main`).

    Parameters
    ----------
    init : callable or None
        pyKLIP's initializer, ``_tpool_init``, None for none.
    initargs : tuple
        Its arguments, the shared arrays.
    """
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if init is not None:
        init(*initargs)


class _NoMainContext:
    """A multiprocessing context whose pools' workers never import the run's main script, and ignore a Ctrl-C.

    pyKLIP's workers run pyklip's own functions on shared arrays and need nothing from the script that
    started the run.  A ``forkserver`` or ``spawn`` worker would import that script first, which runs a
    script without an ``if __name__ == "__main__":`` guard again inside the worker, and the pool never
    starts.  So a pool is made with the main module out of sight (:func:`_main_hidden`), and without
    ``maxtasksperchild``, since a worker started later to replace one would import the script.  Its
    workers ignore SIGINT (:func:`_pool_worker_init`), since a worker killed by a Ctrl-C loses its task
    for good.  Everything else is the context's own.

    Parameters
    ----------
    ctx : multiprocessing.context.BaseContext
        The context.
    """

    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, name: str):
        """Return the context's own attribute.

        Parameters
        ----------
        name : str
            The attribute.

        Returns
        -------
        value : object
            The context's attribute.
        """
        return getattr(self._ctx, name)

    def Pool(self, processes=None, initializer=None, initargs=(), maxtasksperchild=None, **kwargs):
        """Return the context's pool, its workers started with the main module out of sight and SIGINT ignored.

        Parameters
        ----------
        processes : int or None, default None
            Number of workers, None for the context's default.
        initializer : callable or None, default None
            Function each worker runs first, pyKLIP's ``_tpool_init``, after it ignores SIGINT.
        initargs : tuple, default ()
            The initializer's arguments.
        maxtasksperchild : int or None, default None
            Ignored, since a worker started to replace one would import the run's main script.
        kwargs : dict
            The pool's other keyword arguments.

        Returns
        -------
        pool : multiprocessing.pool.Pool
            The pool, its workers running.
        """
        with _MAIN_LOCK, _main_hidden():
            return self._ctx.Pool(processes, _pool_worker_init, (initializer, tuple(initargs)), **kwargs)


def _quiet_pyklip_progress(par) -> None:
    """Turn off pyklip's progress bar of each call.

    ``klip_parallelized`` waits for its workers inside ``trange(len(outputs))`` whatever ``verbose`` says,
    so a search that calls it hundreds of times draws hundreds of bars.  In a terminal that is scrolling
    noise, and in a notebook with ipywidgets each bar is a widget whose state is saved into the file.
    Tutorial 03 grew from 2 to 7 MB (426 widgets) the day ipywidgets appeared.  The bars are replaced by
    disabled ones on the pyklip module itself, once, and ``KLIP_TPE_PYKLIP_PROGRESS=1`` keeps them.

    Parameters
    ----------
    par : module
        ``pyklip.parallelized``.

    Returns
    -------
    par : module
        Its ``trange`` and ``tqdm`` replaced by disabled bars and ``_klip_tpe_quiet`` set, once, unless
        ``KLIP_TPE_PYKLIP_PROGRESS`` is set or tqdm is missing.
    """
    if getattr(par, "_klip_tpe_quiet", False) or os.environ.get("KLIP_TPE_PYKLIP_PROGRESS"):
        return
    try:
        from tqdm import tqdm as _tqdm
    except ImportError:                                           # pragma: no cover
        return

    def _trange(*a, **k):
        k.setdefault("disable", True)
        return _tqdm(range(*a), **k)

    def _tq(*a, **k):
        k.setdefault("disable", True)
        return _tqdm(*a, **k)
    par.trange, par.tqdm = _trange, _tq
    par._klip_tpe_quiet = True


def _check_pyklip_numpy(pk=None) -> None:
    """Refuse a pyklip that needs a newer numpy than this environment has.

    pyklip 2.9 and later call ``numpy.reshape(..., copy=False)``, a keyword of numpy 2.1 and later, and
    declare no numpy version.  With an older numpy every rotation and alignment raises ``TypeError``, which
    inside a search is every evaluation failing the same way.  Paper run D spent 350 evaluations on it on
    2026-09-17 and ended with "run complete" and no winner.  So it is probed once, at construction.

    Parameters
    ----------
    pk : module or None, default None
        ``pyklip.klip``, None to import it.

    Raises
    ------
    ImportError
        If pyklip calls ``numpy.reshape(copy=...)`` and numpy is older than 2.1, with what to install.
    """
    try:
        np.reshape(np.zeros(2), (2,), copy=False)
        return                                                    # numpy >= 2.1: nothing to check
    except TypeError:
        pass
    if pk is None:
        import pyklip.klip as pk
    try:
        import inspect
        uses = "copy=" in inspect.getsource(pk)
    except (OSError, TypeError):                                  # no source (zipapp, frozen): assume the worst
        uses = True
    if uses:
        import pyklip
        raise ImportError(
            f"pyklip {getattr(pyklip, '__version__', '?')} calls numpy.reshape(copy=...), which needs "
            f"numpy >= 2.1, and this environment has numpy {np.__version__}: every reduction would fail "
            f"with \"reshape() got an unexpected keyword argument 'copy'\".  Either upgrade numpy "
            f"(pip install 'numpy>=2.1') or use pyklip <= 2.8.4 (pip install 'pyklip<2.9')."
        )


class PyKLIPReducer(KLIPReducer):
    """KLIP, NMF or empca subtraction by pyKLIP, on the search's prepared cube.

    Its extra defaults stay fixed unless the search space holds them: ``algo`` (``"klip"``, ``"nmf"`` or
    ``"empca"``), ``mode`` (``"ADI"``, ``"RDI"`` or ``"ADI+RDI"``, RDI needing ``Dataset.ref_cube``),
    ``n_annuli`` (radial divisions of the zone), ``annuli_spacing``, ``corr_smooth``, ``numthreads`` and
    ``minrot``.  ``comb_type`` is ``"nwadi"`` (the default, the built-in reducer's noise-weighted
    combination), ``"mean"`` or ``"median"``.

    Parameters
    ----------
    data : Dataset
        The pre-processed frames.
    pxscale : float
        Plate scale, in arcsec per pixel.
    lam_m : float
        Wavelength, in meters.
    diam_m : float
        Telescope diameter, in meters.
    kw : dict
        Other arguments of :class:`~klip_tpe.reducer.KLIPReducer`.

    Attributes
    ----------
    name : str
        ``"pyklip"``.
    supports_kscan : bool
        True, the KL modes asked for in one call.
    supports_fm : bool
        False, since pyKLIP gives this package no forward model here.

    Raises
    ------
    ImportError
        If pyklip is missing, or needs a newer numpy (:func:`_require_pyklip`).
    """

    name = "pyklip"
    supports_kscan = True
    supports_fm = False

    def __init__(self, data: Dataset, pxscale: float, lam_m: float, diam_m: float, **kw):
        _require_pyklip()
        super().__init__(data, pxscale=pxscale, lam_m=lam_m, diam_m=diam_m, **kw)
        self.defaults.setdefault("algo", "klip")
        self.defaults.setdefault("mode", "ADI")
        self.defaults.setdefault("n_annuli", 1)
        self.defaults.setdefault("annuli_spacing", "constant")
        self.defaults.setdefault("corr_smooth", 1)
        self.defaults.setdefault("numthreads", 1)
        self.defaults.setdefault("minrot", 0.0)
        #: pyKLIP's OWN reference selection, searched (:meth:`set_native_library`)
        self._native_lib: Optional[Dict[str, Any]] = None

    # -- pyKLIP's own library, searched ---------------------------------------------
    def set_native_library(self, *, partition, modes: Sequence[str] = ("ADI", "RDI", "ADI+RDI"),
                           default_mode: str = "ADI+RDI") -> None:
        """Search pyKLIP's own reference selection instead of a fixed one.

        pyKLIP 2.10 already ranks references.  For each target frame and sector, its ADI+RDI keeps the
        ``maxnumbasis`` most correlated frames of the other roll and the reference library together
        (``parallelized._klip_section_multifile_perfile``).  Left unset, ``maxnumbasis`` is ``max(numbasis)``,
        ``k_klip``, so one number set both the KL truncation and the library's size.  This makes the library
        two searched dimensions of its own:

        * ``mode``, which pools: ``ADI`` the other roll only, ``RDI`` the reference star only, ``ADI+RDI``
          both, ranked together,
        * ``maxnumbasis``, how many of those pools' most correlated frames each target keeps, apart from
          ``k_klip``.

        It is the pyKLIP counterpart of :meth:`~klip_tpe.reducer.KLIPReducer.set_reference_library`, which this
        backend cannot apply: one count across the chosen pools rather than one per pool, but ranked per sector
        rather than per annulus.

        Parameters
        ----------
        partition : sequence
            Each science frame's roll label, which sizes the other roll's pool.
        modes : sequence of str, default ("ADI", "RDI", "ADI+RDI")
            The pools to choose among.  Those without references are left out.
        default_mode : str, default "ADI+RDI"
            The seeded configuration's mode, the last possible one when it has no references.

        Returns
        -------
        _native_lib : dict
            The pools' sizes (``n_alt``, ``n_ref``), the modes kept and the default mode, which
            :meth:`reference_params` reads.

        Raises
        ------
        ValueError
            If the labels do not match the science frames, or no mode has references.
        """
        part = np.asarray(list(partition))
        n_sci = int(self.data.cube.shape[0])
        if part.size != n_sci:
            raise ValueError(f"native library: {part.size} partition labels for {n_sci} science frames")
        _, counts = np.unique(part, return_counts=True)
        n_ref = 0 if self.data.ref_cube is None else int(np.asarray(self.data.ref_cube).shape[0])
        n_alt = int(min(n_sci - c for c in counts)) if counts.size > 1 else 0
        ok = [m for m in modes
              if not (("RDI" in m and n_ref == 0) or (m.startswith("ADI") and n_alt == 0))]
        if not ok:
            raise ValueError("native library: no mode has references (no reference star and one roll)")
        if default_mode not in ok:
            default_mode = ok[-1]
        self._native_lib = {"n_alt": n_alt, "n_ref": n_ref, "modes": list(ok),
                            "default_mode": str(default_mode)}

    def reference_pool(self, params: Dict[str, Any], outrad: float) -> Optional[int]:
        """Return the most references any target can have under a configuration, None where it is not known.

        pyKLIP picks references with ``moves >= movement``, so the frames at a target's own angle are never among
        them, and clips ``numbasis`` to the references it keeps, ``maxnumbasis`` of them (``max(numbasis)``
        unless searched).  ADI counts the bins at another angle than the target's, the most of any target, RDI
        the reference star's frames, and ADI+RDI both.  ``angsep`` and ``anglemax`` only take references away.
        A frame cut can move the bins' angles, so where one is possible and a bin holds several frames, ADI
        counts every other bin.

        Parameters
        ----------
        params : dict
            The configuration's parameters for this partition, the reducer's defaults filling the rest.
        outrad : float
            The annulus' outer radius, in pixels, which sets the bins' span of angle.

        Returns
        -------
        pool : int or None
            The number.
        """
        p = dict(self.defaults)
        p.update(params or {})
        n_ref = 0 if self.data.ref_cube is None else int(np.asarray(self.data.ref_cube).shape[0])
        mode = str(p.get("mode", "ADI")).upper()
        if "RDI" in mode and n_ref == 0:
            mode = "ADI"                                  # as _subtract falls back
        bang = self._bins_for_pool(p, outrad)
        bin_ = int(max(round(float(p.get("bin", 1) or 1)), 1))
        if bang.size == 0:
            adi = 0
        elif self.data.tags is not None and bin_ > 1:
            adi = int(bang.size - 1)
        else:
            d = np.abs((bang[:, None] - bang[None, :] + 180.0) % 360.0 - 180.0)
            adi = int((d > 1e-7).sum(axis=1).max())
        return {"ADI": adi, "RDI": n_ref}.get(mode, adi + n_ref)

    def reference_params(self):
        """Return the searched dimensions of pyKLIP's own library, when it is searched.

        Returns
        -------
        params : list of Param
            ``mode`` and ``maxnumbasis``, empty without :meth:`set_native_library`.  Never the ``nkeep_*``
            counts, which this backend cannot apply.
        """
        s = getattr(self, "_native_lib", None)
        if s is None:
            return []
        from ..space import Param, kgrid
        pool = max(int(s["n_alt"] + s["n_ref"]), 1)
        grid = sorted({float(v) for v in kgrid(pool)} | {float(pool)})
        return [Param("mode", 0, len(s["modes"]) - 1, "categorical", choices=list(s["modes"]),
                      default=s["default_mode"], doc="pyKLIP pools: ADI / RDI / ADI+RDI"),
                Param("maxnumbasis", 1, pool, "int", grid=grid, default=None,
                      doc="most-correlated frames kept per target and sector (pyKLIP maxnumbasis)")]

    def _subtract(self, bcube, bang, kp: KLIPParams, p, filt, req, mcube, ref_basis, fm_ref, meta):
        """Subtract the PSF with pyKLIP, then derotate and combine with this package's routines.

        Parameters
        ----------
        bcube : ndarray, shape (nb, ny, nx)
            The prepared frames, injected, selected, high-pass filtered and binned.
        bang : ndarray, shape (nb,)
            Parallactic angle of each frame, in degrees.
        kp : KLIPParams
            The KLIP settings.
        p : dict
            The request's parameters, with this backend's own.
        filt : int
            Width of the high-pass box, in pixels, for the reference cube.
        req : ReductionRequest
            The request, not used here.
        mcube : ndarray or None
            The KLIP-FM model cube, not used here.
        ref_basis : ndarray or None
            Reference frames for the basis, not used here: RDI takes ``Dataset.ref_cube``.
        fm_ref : ndarray or None
            The planet model in ``ref_basis``, not used here.
        meta : dict
            The reduction's notes, given ``rdi_note`` when RDI falls back to ADI.

        Returns
        -------
        image : ndarray, shape (ny, nx) or (k_klip, ny, nx)
            The combined image, or one per number of KL modes with ``kp.k_scan``.
        fm_image : None
            No forward model.
        info : dict
            ``backend``, ``algo``, ``mode``, ``movement_px`` and ``maxnumbasis``.
        meta : dict
            Changed in place, with ``rdi_note`` when RDI falls back to ADI.

        Notes
        -----
        pyKLIP picks references with ``moves >= movement`` and nothing else, so at ``movement = 0`` the target
        frame, and every frame at the same angle, is in its own basis.  In ADI and ADI+RDI the frame is then
        subtracted from itself, and a companion comes back at round-off (paper run D: a peak of 3e-7 in ADI
        and 2e-6 in ADI+RDI, against 2.8 in RDI).  The built-in reducer's ``angsep = 0`` means the target frame
        alone is left out, so ``movement`` has a floor of :data:`MIN_MOVEMENT_PX`.  pyKLIP also keeps at most
        ``maxnumbasis`` references and clips ``numbasis`` to them, so ``maxnumbasis`` is held at ``k_klip`` or
        above.
        """
        import pyklip.parallelized as par
        n, ny, nx = bcube.shape
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        centers = np.tile([cx, cy], (n, 1)).astype(float)
        numbasis = np.arange(1, kp.k_klip + 1) if kp.k_scan else np.array([kp.k_klip])
        mode = str(p["mode"]).upper()
        psflib = None
        if "RDI" in mode:
            ref = self._reference_cube(filt, meta)            # Dataset.ref_cube, high-passed like the science
            if ref is None:
                mode = "ADI"
                meta["rdi_note"] = "no reference cube: mode fell back to ADI"
            else:
                from pyklip.instruments.Instrument import GenericData
                from pyklip.rdi import PSFLibrary
                ref = np.asarray(ref, np.float32)
                sci_names = np.array([f"sci{i}" for i in range(n)])
                lib_imgs = np.concatenate([ref, bcube], axis=0)
                names = np.concatenate([np.array([f"ref{i}" for i in range(ref.shape[0])]), sci_names])
                gdata = GenericData(np.asarray(bcube, np.float32), centers, parangs=np.asarray(bang, float),
                                    filenames=sci_names)
                lib = PSFLibrary(lib_imgs, (cx, cy), names, compute_correlation=True)
                lib.prepare_library(gdata)          # science frames excluded from their own library
                psflib = dict(psf_library=lib.master_library, psf_library_corr=lib.correlation,
                              psf_library_good=lib.isgoodpsf)
        # pyKLIP selects reference frames with ``moves >= movement`` and nothing else, so at
        # movement = 0 the target frame -- and every frame at the same PA -- is in its own KL
        # basis: in ADI and ADI+RDI the frame is then subtracted from itself and a companion
        # comes back at the level of round-off (paper run D: peak 3e-7 in ADI, 2e-6 in
        # ADI+RDI, against 2.8 in RDI, which made the search's "election" of RDI a foregone
        # conclusion).  The built-in reducer's angsep = 0 means "exclude the target frame
        # only", so give pyKLIP the same: a floor just above zero keeps out exactly the
        # frames with no motion at all -- the frame itself and, on a roll pair, its
        # same-roll twins -- and no others.
        movement = max(float(kp.angsep) * self.lam_over_d_px, MIN_MOVEMENT_PX)
        # pyKLIP keeps at most maxnumbasis references and clips numbasis to what it kept, so a
        # maxnumbasis below k_klip would quietly make k_klip inert; the guard keeps it above,
        # and so does this.  None/0 = pyKLIP's own default, max(numbasis).
        mnb = p.get("maxnumbasis")
        mnb = None if mnb in (None, 0) else int(max(round(float(mnb)), int(kp.k_klip)))
        out = par.klip_parallelized(np.asarray(bcube, np.float32), centers, np.asarray(bang, float),
                                       np.ones(n), np.zeros(n, int), kp.inrad, OWA=kp.outrad, mode=mode,
                                       annuli=int(p["n_annuli"]), subsections=int(kp.n_ang), movement=movement,
                                       numbasis=numbasis, aligned_center=[cx, cy],
                                       numthreads=int(p["numthreads"]) or None, minrot=float(p["minrot"]),
                                       maxrot=float(kp.anglemax), annuli_spacing=str(p["annuli_spacing"]),
                                       corr_smooth=float(p["corr_smooth"]), algo=str(p["algo"]), verbose=False,
                                       maxnumbasis=mnb, **(psflib or {}))
        sub = np.asarray(out[0], np.float32)                  # (b, n, ny, nx), aligned, not derotated
        ct = p["comb_type"]

        def _combine(dr):
            if ct == "median":
                return np.nanmedian(dr, axis=0)
            if ct == "mean":
                return np.nanmean(dr, axis=0)
            return nw_ang_comb(dr, bang)

        imgs = [_combine(derotate(sub[b], bang, self.truenorth)) for b in range(sub.shape[0])]
        img = np.stack(imgs) if kp.k_scan else imgs[0]
        return img, None, {"backend": "pyklip", "algo": p["algo"], "mode": mode, "movement_px": movement,
                           "maxnumbasis": mnb}

    def describe(self) -> Dict[str, Any]:
        """Return the reducer's setup, with the backend's name.

        Returns
        -------
        setup : dict
            :meth:`klip_tpe.reducer.KLIPReducer.describe`'s, with ``backend``.
        """
        d = super().describe()
        d.update(backend="pyklip")
        return d


def dataset_from_pyklip(data, crop_half: Optional[int] = None, partition_by: Optional[str] = "filenums",
                        name: str = "pyklip", texp_per_frame: Optional[float] = None,
                        tags_fn: Optional[Callable[[Any, np.ndarray], Optional[Dict[str, np.ndarray]]]] = None,
                        include_psflib: bool = True, wv_index: Optional[int] = None,
                        fill_nan: bool = True) -> Dict[str, Dataset]:
    """Turn a pyKLIP ``Data`` object into datasets, one per partition.

    The frames (``data.input``) are shifted, bilinearly, so that each star center (``data.centers``) lands
    on the common pixel ``((nx - 1) / 2, (ny - 1) / 2)`` of a cut-out of side ``2 crop_half``.
    ``data.PAs`` are the parallactic angles, since pyKLIP derotates counter-clockwise by PA, as this
    package does.

    Parameters
    ----------
    data : pyklip.instruments.Instrument.Data
        The pyKLIP data.
    crop_half : int or None, default None
        Half the cut-out's side, in pixels, None for the largest square that fits.
    partition_by : str or None, default "filenums"
        ``"roll"`` for one partition per distinct position angle, the natural unit for JWST, where each
        exposure of a roll is its own filenum, ``"filenums"`` for one per exposure, ``"filenames"`` or any
        other attribute of ``data``, None for one dataset.
    name : str, default "pyklip"
        Start of the partitions' names.
    texp_per_frame : float or None, default None
        Exposure time per frame, None to weight a partition by its number of frames.
    tags_fn : callable or None, default None
        Function ``tags_fn(data, index) -> {"corrs", "noises", "coronoise"}`` giving the frames' quality
        tags, None for none.
    include_psflib : bool, default True
        Whether to attach ``data.psflib``'s master frames as ``Dataset.ref_cube`` for RDI, when present.
    wv_index : int or None, default None
        The channel of multi-wavelength data, None for every frame.  No spectral collapse is done here.
    fill_nan : bool, default True
        Whether the science frames' NaN pixels, those without data and those the shift reaches from
        beyond a frame's edge, become 0, which KLIP counts as data, as they always have.  False keeps
        them NaN for the reducer, which leaves them out of the high-pass and keeps them NaN in the
        residuals (``hp_nan_aware``, ``keep_target_nan``), as the reference frames always are.

    Returns
    -------
    datasets : dict of str to Dataset
        The partitions, by name.
    """
    from scipy import ndimage
    imgs = np.asarray(data.input, np.float32)
    centers = np.asarray(data.centers, float)
    pas = np.asarray(data.PAs, float)
    wvs = np.asarray(getattr(data, "wvs", np.ones(len(imgs))), float)
    sel = np.arange(len(imgs))
    if wv_index is not None:
        uw = np.unique(wvs)
        sel = np.flatnonzero(wvs == uw[int(wv_index)])
    ny, nx = imgs.shape[-2:]
    if crop_half is None:
        cxs, cys = centers[sel, 0], centers[sel, 1]
        crop_half = int(np.floor(min(cxs.min(), cys.min(), nx - 1 - cxs.max(), ny - 1 - cys.max())))
    h = int(crop_half)
    c = h - 0.5

    def _recentre(frame, cx, cy):
        out = np.empty((2 * h, 2 * h), np.float32)
        ix, iy = int(np.floor(cx - c)), int(np.floor(cy - c))          # integer origin of the cut-out
        fx, fy = (cx - c) - ix, (cy - c) - iy                           # residual sub-pixel shift
        pad = 1
        y0, x0 = iy - pad, ix - pad
        sub = np.full((2 * h + 2 * pad, 2 * h + 2 * pad), np.nan, np.float32)
        ys, xs = slice(max(y0, 0), min(y0 + sub.shape[0], ny)), slice(max(x0, 0), min(x0 + sub.shape[1], nx))
        sub[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = frame[ys, xs]
        fin = np.isfinite(sub)
        sub0 = np.where(fin, sub, 0.0)
        shifted = ndimage.shift(sub0, (-fy, -fx), order=1, mode="constant", cval=0.0)
        w = ndimage.shift(fin.astype(np.float32), (-fy, -fx), order=1, mode="constant", cval=0.0)
        shifted = np.where(w > 0.999, shifted / np.maximum(w, 1e-6), np.nan)
        out[:] = shifted[pad:pad + 2 * h, pad:pad + 2 * h]
        return out

    key = None
    if partition_by == "roll":                       # group by position angle (rounded to 0.1 deg)
        key = np.round(pas[sel], 1)
    elif partition_by:
        key = np.asarray(getattr(data, partition_by))[sel]
    if key is None:
        groups = [("", sel)]
    else:
        uniq = np.unique(key)
        # short, stable names: roll1, roll2, ... for the roll grouping, the key itself otherwise
        labels = [f"roll{i + 1}" for i in range(len(uniq))] if partition_by == "roll" else [str(k) for k in uniq]
        groups = [(lab, sel[key == k]) for lab, k in zip(labels, uniq)]
    out: Dict[str, Dataset] = {}
    ref_cube = None
    if include_psflib and getattr(data, "psflib", None) is not None:
        try:
            lib = data.psflib
            ref_imgs = np.asarray(lib.master_library, np.float32)
            rc = np.asarray(lib.aligned_center, float)
            ref_cube = np.stack([_recentre(f, rc[0], rc[1]) for f in ref_imgs])
        except Exception:
            ref_cube = None
    for gname, idx in groups:
        cube = np.stack([_recentre(imgs[i], centers[i, 0], centers[i, 1]) for i in idx])
        if fill_nan:
            cube = np.where(np.isfinite(cube), cube, 0.0).astype(np.float32)
        tags = tags_fn(data, idx) if tags_fn else None
        pid = f"{name}{gname}" if gname else name
        meta = {"source": "pyklip", "partition_by": partition_by, "crop_half": h,
                "filenames": [str(f) for f in np.asarray(getattr(data, "filenames", np.array([""] * len(imgs))))[idx][:5]]}
        texp = float(len(idx) * texp_per_frame) if texp_per_frame else float(len(idx))
        out[pid] = Dataset(cube, pas[idx], tags, texp=texp, name=pid, meta=meta, ref_cube=ref_cube)
    return out
