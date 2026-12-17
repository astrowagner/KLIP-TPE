"""klip-tpe's NEAR-style reduction of one night on the card (CuPy), step by step.

It is the chain ``gpu_bench.py`` and ``gpu_validate.py`` have run since 2026-10-12, lifted out of
the benchmark so a reducer can call it: the frames' selection, the injection of sources, the
high-pass, the binning, annular KLIP in the Gram-matrix formulation, the residuals' high-pass, the
derotation and the noise-weighted combination.  Everything runs on the device, and the night's
image comes back.

The numerics are as validated (``gpu_benchmark_plan.md`` sections 6, 9 and 12, and
``gpu_validate.py --check`` on every run, within 1e-5 of the image noise): frames in float32 on the
device, the high-pass in the frames' precision, the Gram matrix in float64, the eigendecomposition
in float64 with cuSOLVER's batched divide-and-conquer solver (``eigh="xbatched64"``), the
projection, derotation and combination in float64, and the eigenvalue cut of
``klip.klip_annular``, the round-off floor ``n_ref eps lam_max`` or for runs made before 2026-11-25
the absolute 1e-6 (``eig_tol``, :func:`kept_modes`).

New here, the per-target eigenproblems are solved on each target's own ``n_ref x n_ref``
sub-matrix, the targets grouped into size classes (``compact`` the class step, 0 the benchmark's
padded M x M stack).  They give the same eigenpairs to rounding for (n_ref/M)^3 of the work.

Without CuPy the same code runs on NumPy and SciPy (``Backend("numpy")``), for tests.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EIG_TOL = 1e-6          # the IDL predecessor's absolute eigenvalue cut, which runs made before 2026-11-25 keep


def kept_modes(xp, lam, nref, eig_tol: Optional[float] = None):
    """Return which of each eigenproblem's top eigenpairs the KLIP keeps.

    Parameters
    ----------
    xp : module
        The array module, NumPy or CuPy.
    lam : array, shape (P, k)
        Each problem's top eigenvalues, the largest first.
    nref : array_like of int, shape (P,)
        Each problem's number of references, the size of its covariance.
    eig_tol : float or None, default None
        An absolute cut, such as :data:`EIG_TOL`, above which an eigenvalue is kept.  None keeps each
        eigenvalue above its problem's round-off floor ``n_ref eps lam_max``, as
        :func:`klip_tpe.klip.eig_floor` does on the CPU.

    Returns
    -------
    kept : array of bool, shape (P, k)
        True for each mode kept.
    """
    if eig_tol is not None:
        return lam > float(eig_tol)
    n = xp.asarray(np.asarray(nref, np.float64))[:, None]
    return lam > xp.maximum(lam[:, :1], 0.0) * n * float(np.finfo(np.float64).eps)


def center_problems(xp, A, x):
    """Center each eigenproblem on its references' mean frame, the KLIP's ``temp_mean``, in place.

    Problem p holds the Gram matrix of its references, ``A_p = G * x_p x_p^T`` with ``x_p`` its 0/1 mask
    of the M frames.  The references less their mean frame have the Gram matrix ``H_p A_p H_p``, with
    ``H_p = diag(x_p) - x_p x_p^T / m_p`` and ``m_p`` the number of references.

    Parameters
    ----------
    xp : module
        The array module, NumPy or CuPy.
    A : array, shape (P, M, M)
        The problems' matrices, zero outside each one's references, float64.  Changed in place.
    x : array, shape (P, M)
        Each problem's references, 1 or 0, float64.

    Returns
    -------
    A : array, shape (P, M, M)
        The same array, centered.
    a : array, shape (P, M)
        ``A_p x_p`` before the centering, which :func:`center_rows` takes.
    s : array, shape (P,)
        ``x_p^T A_p x_p``, likewise.
    """
    mi = 1.0 / xp.maximum(x.sum(axis=1), 1.0)
    a = xp.einsum("pij,pj->pi", A, x)
    s = (a * x).sum(axis=1)
    am = a * mi[:, None]
    A -= am[:, :, None] * x[:, None, :]
    A -= x[:, :, None] * am[:, None, :]
    A += ((s * mi * mi)[:, None] * x)[:, :, None] * x[:, None, :]
    return A, a, s


def center_rows(xp, g, x, a, s):
    """Center the targets' products with their references as :func:`center_problems` centers the references.

    Target t, a frame less the mean frame of its references, has the products ``H (G[t] - G x / m)`` with
    the references less theirs.

    Parameters
    ----------
    xp : module
        The array module.
    g : array, shape (T, M)
        ``G[t] * x``, each target's products with its references.
    x : array, shape (T, M)
        Each target's references, 1 or 0.
    a : array, shape (T, M)
        ``A x`` of each target's problem (:func:`center_problems`).
    s : array, shape (T,)
        ``x^T A x`` of each target's problem.

    Returns
    -------
    g : array, shape (T, M)
        The centered products.
    """
    mi = 1.0 / xp.maximum(x.sum(axis=1), 1.0)
    return g - a * mi[:, None] - x * ((g.sum(axis=1) - s * mi) * mi)[:, None]


def center_weights(xp, W, x):
    """Turn the weights of the centered references into those of the frames, the KLIP's ``temp_mean``.

    With the references less their mean frame, a target's residual is ``D[t] - (x / m + H W) @ D``: the
    mean frame is ``(x / m) @ D``, and the modes' share of the references less it is ``W @ H D``.

    Parameters
    ----------
    xp : module
        The array module.
    W : array, shape (T, M)
        Each target's weights of the centered references, zero outside them.
    x : array, shape (T, M)
        Each target's references, 1 or 0.

    Returns
    -------
    W : array, shape (T, M)
        The weights of the frames.
    """
    mi = 1.0 / xp.maximum(x.sum(axis=1), 1.0)
    return x * mi[:, None] + W - x * ((x * W).sum(axis=1) * mi)[:, None]


# ----------------------------------------------------------------------------- backend
class Backend:
    """NumPy and SciPy, or CuPy and cupyx, behind one name.

    Parameters
    ----------
    name : {"cupy", "numpy"}, default "cupy"
        The backend.

    Attributes
    ----------
    xp : module
        The array module, ``cupy`` or ``numpy``.
    ndi : module
        The ndimage module.
    is_gpu : bool
        Whether the arrays live on the card.
    """

    def __init__(self, name: str = "cupy"):
        self.name = name
        if name == "cupy":
            import cupy as cp                      # noqa: WPS433
            import cupyx                           # noqa: WPS433
            import cupyx.scipy.ndimage as cndi     # noqa: WPS433
            self.xp, self.ndi, self._cupyx, self.cp = cp, cndi, cupyx, cp
            self.is_gpu = True
        else:
            import scipy.ndimage as sndi           # noqa: WPS433
            self.xp, self.ndi, self._cupyx, self.cp = np, sndi, None, None
            self.is_gpu = False
        self._xsyev = None

    def sync(self) -> None:
        """Wait for the card to finish its work, on the card only.
        """
        if self.is_gpu:
            self.cp.cuda.Device().synchronize()

    def asnumpy(self, a):
        """Return an array on the host.

        Parameters
        ----------
        a : array_like
            The array.

        Returns
        -------
        array : ndarray
            The array as NumPy.
        """
        return self.cp.asnumpy(a) if self.is_gpu else np.asarray(a)

    def to_dev(self, a, dtype=None):
        """Return an array on the device.

        Parameters
        ----------
        a : array_like
            The array.
        dtype : dtype or None, default None
            Its type on the device.  None keeps its own.

        Returns
        -------
        array : ndarray or cupy.ndarray
            The array on the device.
        """
        a = np.asarray(a) if dtype is None else np.asarray(a, dtype)
        return self.xp.asarray(a)

    def scatter_add(self, target_flat, idx, vals) -> None:
        """Add values into a flat array at indices, repeated indices adding up.

        Parameters
        ----------
        target_flat : ndarray or cupy.ndarray
            The flat array, changed in place.
        idx : ndarray or cupy.ndarray
            The indices.
        vals : ndarray or cupy.ndarray
            The values.
        """
        if self.is_gpu:
            self._cupyx.scatter_add(target_flat, idx, vals)
        else:
            np.add.at(target_flat, idx, vals)

    def free_pool(self) -> None:
        """Give the CuPy memory pool's free blocks back to the card, on the card only.
        """
        if self.is_gpu:
            self.cp.get_default_memory_pool().free_all_blocks()

    def device_name(self) -> str:
        """Return the card's name, or "numpy" on the host.

        Returns
        -------
        name : str
            The name.
        """
        if not self.is_gpu:
            return "numpy"
        props = self.cp.cuda.runtime.getDeviceProperties(self.cp.cuda.Device().id)
        name = props["name"]
        return name.decode() if isinstance(name, bytes) else str(name)

    def eigh(self, A, mode: str = "xbatched64"):
        """Eigendecompose a C-contiguous stack of symmetric matrices.

        ``"xbatched64"`` and ``"xbatched32"`` use cuSOLVER's batched divide-and-conquer
        (``cusolverDnXsyevBatched``), and ``"jacobi64"`` and ``"jacobi32"`` ``cupy.linalg.eigh`` on the
        stack (``cusolverDn<t>syevjBatched``).  On NumPy every mode is ``numpy.linalg.eigh``.

        Parameters
        ----------
        A : array, shape (N, n, n)
            The stack, which may be overwritten.
        mode : str, default "xbatched64"
            The solver, its last two characters giving the precision.

        Returns
        -------
        w : array, shape (N, n)
            The eigenvalues, ascending.
        V : array, shape (N, n, n)
            The eigenvectors, ``V[i][:, j]`` the j-th of matrix ``i``.
        _xsyev : XsyevBatched or None
            The batched solver, made at the first ``xbatched`` call on a card and kept.
        """
        xp = self.xp
        dt = xp.float64 if mode.endswith("64") else xp.float32
        A = xp.ascontiguousarray(A, dtype=dt)
        if not self.is_gpu:
            return np.linalg.eigh(A)
        if mode.startswith("xbatched"):
            if self._xsyev is None:
                self._xsyev = XsyevBatched(self.cp)
            return self._xsyev.eigh(A)
        return xp.linalg.eigh(A)


class XsyevBatched:
    """``cusolverDnXsyevBatched`` through ctypes, which eigendecomposes a contiguous stack of symmetric matrices in one call.

    The solver is a batched divide-and-conquer (cuSOLVER >= 11.7.1, CUDA >= 12.6.2).  The library is
    the one CuPy has loaded, found by its soname, and the handle is CuPy's.

    Parameters
    ----------
    cp : module
        CuPy.

    Raises
    ------
    RuntimeError
        If the library is not found, has no ``cusolverDnXsyevBatched``, or a cuSOLVER call fails.
    """

    CUDA_R_32F, CUDA_R_64F = 0, 1
    EIG_MODE_VECTOR = 1          # CUSOLVER_EIG_MODE_VECTOR
    FILL_LOWER = 0               # CUBLAS_FILL_MODE_LOWER
    STATUS = {0: "SUCCESS", 1: "NOT_INITIALIZED", 2: "ALLOC_FAILED", 3: "INVALID_VALUE", 4: "ARCH_MISMATCH",
              5: "MAPPING_ERROR", 6: "EXECUTION_FAILED", 7: "INTERNAL_ERROR", 8: "MATRIX_TYPE_NOT_SUPPORTED",
              9: "NOT_SUPPORTED", 31: "INVALID_WORKSPACE"}

    def __init__(self, cp):
        import ctypes
        self.cp, self.ct = cp, ctypes
        try:
            h = cp.cuda.Device().cusolver_handle                 # what cupy.linalg itself uses
        except AttributeError:
            h = cp.cuda.device.get_cusolver_handle()
        self.handle = ctypes.c_void_p(int(h))
        self.lib = self._load()
        ver = ctypes.c_int(0)
        self.lib.cusolverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.cusolverGetVersion(ctypes.byref(ver))
        self.version = int(ver.value)
        if not hasattr(self.lib, "cusolverDnXsyevBatched"):
            raise RuntimeError(f"libcusolver {self.version} has no cusolverDnXsyevBatched (needs >= 11701, CUDA >= 12.6.2)")
        vp, i64, sz, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t, ctypes.c_int
        L = self.lib
        L.cusolverDnXsyevBatched_bufferSize.restype = ci
        L.cusolverDnXsyevBatched_bufferSize.argtypes = [vp, vp, ci, ci, i64, ci, vp, i64, ci, vp, ci,
                                                        ctypes.POINTER(sz), ctypes.POINTER(sz), i64]
        L.cusolverDnXsyevBatched.restype = ci
        L.cusolverDnXsyevBatched.argtypes = [vp, vp, ci, ci, i64, ci, vp, i64, ci, vp, ci, vp, sz, vp, sz, vp, i64]
        L.cusolverDnCreateParams.restype = ci
        L.cusolverDnCreateParams.argtypes = [ctypes.POINTER(vp)]
        L.cusolverDnSetStream.restype = ci
        L.cusolverDnSetStream.argtypes = [vp, vp]
        self.params = vp()
        self._check(L.cusolverDnCreateParams(ctypes.byref(self.params)), "cusolverDnCreateParams")

    def _load(self):
        """Load ``libcusolver``, the sonames CuPy loads first, then the wheels' and the CUDA toolkit's copies.

        Returns
        -------
        lib : ctypes.CDLL
            The library.

        Raises
        ------
        RuntimeError
            If no candidate loads.
        """
        import glob
        import sysconfig
        cands = ["libcusolver.so.11", "libcusolver.so.12", "libcusolver.so"]      # already loaded by CuPy
        for sp in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}:
            cands += sorted(glob.glob(os.path.join(sp, "nvidia", "cusolver", "lib", "libcusolver.so*")))
        cands += sorted(glob.glob("/usr/local/cuda*/lib64/libcusolver.so*"))
        errs = []
        for c in cands:
            try:
                return self.ct.CDLL(c)
            except OSError as exc:
                errs.append(f"{c}: {exc}")
        raise RuntimeError("libcusolver not found: " + "; ".join(errs))

    def _check(self, status: int, what: str) -> None:
        """Raise on a cuSOLVER status other than success.

        Parameters
        ----------
        status : int
            The status.
        what : str
            The call, for the message.

        Raises
        ------
        RuntimeError
            If the status is not 0.
        """
        if status != 0:
            raise RuntimeError(f"{what}: cuSOLVER status {status} ({self.STATUS.get(status, '?')})")

    def eigh(self, A):
        """Eigendecompose a stack of symmetric matrices, as ``linalg.eigh`` does.

        Parameters
        ----------
        A : cupy.ndarray, shape (N, n, n)
            The stack, C-contiguous float32 or float64, which is overwritten.

        Returns
        -------
        w : cupy.ndarray, shape (N, n)
            The eigenvalues, ascending.
        V : cupy.ndarray, shape (N, n, n)
            The eigenvectors, ``V[i][:, j]`` the j-th of matrix ``i``.

        Raises
        ------
        ValueError
            If ``A`` is not a stack of square matrices.
        TypeError
            If ``A`` is neither float32 nor float64.
        RuntimeError
            If the solver fails on a matrix.
        """
        cp, ct = self.cp, self.ct
        if A.ndim != 3 or A.shape[1] != A.shape[2]:
            raise ValueError(f"need a stack (N, n, n), got {A.shape}")
        A = cp.ascontiguousarray(A)
        N, n = int(A.shape[0]), int(A.shape[1])
        if A.dtype == cp.float32:
            code = self.CUDA_R_32F
        elif A.dtype == cp.float64:
            code = self.CUDA_R_64F
        else:
            raise TypeError(f"float32 or float64 only, got {A.dtype}")
        W = cp.empty((N, n), A.dtype)
        info = cp.zeros(N, cp.int32)
        self._check(self.lib.cusolverDnSetStream(self.handle, ct.c_void_p(int(cp.cuda.get_current_stream().ptr))),
                    "cusolverDnSetStream")
        dev_bytes, host_bytes = ct.c_size_t(0), ct.c_size_t(0)
        self._check(self.lib.cusolverDnXsyevBatched_bufferSize(
            self.handle, self.params, self.EIG_MODE_VECTOR, self.FILL_LOWER, n, code,
            ct.c_void_p(int(A.data.ptr)), n, code, ct.c_void_p(int(W.data.ptr)), code,
            ct.byref(dev_bytes), ct.byref(host_bytes), N), "cusolverDnXsyevBatched_bufferSize")
        work_d = cp.empty(max(int(dev_bytes.value), 16), cp.uint8)
        work_h = np.empty(max(int(host_bytes.value), 16), np.uint8)
        self._check(self.lib.cusolverDnXsyevBatched(
            self.handle, self.params, self.EIG_MODE_VECTOR, self.FILL_LOWER, n, code,
            ct.c_void_p(int(A.data.ptr)), n, code, ct.c_void_p(int(W.data.ptr)), code,
            ct.c_void_p(int(work_d.data.ptr)), int(dev_bytes.value),
            work_h.ctypes.data_as(ct.c_void_p), int(host_bytes.value),
            ct.c_void_p(int(info.data.ptr)), N), "cusolverDnXsyevBatched")
        bad = int((info != 0).sum())                     # synchronizes, so work_h stays alive until here
        if bad:
            first = int(info[info != 0][0])
            raise RuntimeError(f"cusolverDnXsyevBatched: info != 0 for {bad} of {N} matrices (first: {first})")
        # column-major eigenvectors per matrix: the C view of each matrix holds them as rows
        return W, cp.swapaxes(A, 1, 2)


# ----------------------------------------------------------------------------- the per-frame steps
def inject(be: Backend, cube_dev, angles: np.ndarray, sources, model, pxscale: float, truenorth,
           angle_convention: str = "pa", fallback=None, interp="linear", origin=None):
    """Inject sources into a cube on the device, as klip-tpe's ``inject_sources`` does.

    For each source the stamp is turned per frame (models with ``refpa``), shifted by the fractional
    offset and added at the integer one, every frame at once.  Each stamp is added in float64 and the
    cube stored in float32 after each source, as on the host.  The cubic shift evaluates a spline over
    the stack of stamps at whole frame indices, which gives each frame's own cubic shift.

    Parameters
    ----------
    be : Backend
        The backend.
    cube_dev : array, shape (n, ny, nx)
        The cube, float32, not changed.
    angles : ndarray, shape (n,)
        Parallactic angle of each frame, in degrees.
    sources : sequence of Source
        The sources.
    model : InjectionModel
        The injection model, whose throughput applies to every source.
    pxscale : float
        Plate scale, in arcsec per pixel.
    truenorth : float or ndarray
        True north, in degrees, one value or one per frame.
    angle_convention : {"pa", "math"}, default "pa"
        How the sources' angles are read.
    fallback : InjectionModel or None, default None
        Model whose stamp and flux unit are used where ``model`` has no stamp.
    interp : {"linear", "cubic", "quintic"}, default "linear"
        How each stamp goes to its sub-pixel position (:func:`klip_tpe.injection.interp_order`).
    origin : tuple of 2 ints or None, default None
        The ``(y0, x0)`` of a cube cropped from larger frames about their center
        (:func:`klip_tpe.reducer.frame_crop_window`), whose stamps are placed as in those frames, at the
        same sub-pixel shifts.  None for frames not cropped.

    Returns
    -------
    cube : array, shape (n, ny, nx)
        The injected cube, float32.

    Raises
    ------
    ValueError
        If a source has no stamp and there is no fallback, ``truenorth`` gives another number of
        values than frames, or ``interp`` names no placement.
    """
    from .injection import interp_order
    order = interp_order(interp)
    xp, ndi = be.xp, be.ndi
    n, ny, nx = cube_dev.shape
    out = cube_dev.astype(xp.float64)            # klip-tpe adds each stamp in float64 and stores float32
    # the center of the frames the cube was cropped from, which the crop shares, so each source's
    # position and sub-pixel shift are those frames' own
    y0, x0 = (0, 0) if origin is None else (int(origin[0]), int(origin[1]))
    cx, cy = (2 * x0 + nx - 1) / 2.0, (2 * y0 + ny - 1) / 2.0
    angles = np.asarray(angles, float)
    if np.ndim(truenorth) > 0:
        truenorth = np.asarray(truenorth, float).ravel()
        if truenorth.shape[0] != angles.shape[0]:
            raise ValueError(f"{truenorth.shape[0]} true-north values for {angles.shape[0]} frames")
    for s in sources:
        st, sc, ok = model.stamp(s.rho)
        m = model
        if not ok:
            if fallback is None:
                raise ValueError(f"no stamp at rho={s.rho} and no fallback model")
            st, sc, ok = fallback.stamp(s.rho)
            m = fallback
        st = np.asarray(st, float)
        sh, sw = st.shape
        thru = float(model.throughput(s.rho))          # the model's throughput, the fallback's stamp and flux unit
        base = be.to_dev(st * (s.contrast * m.flux_unit * thru))
        az = s.theta - truenorth - 270.0 - angles if angle_convention == "pa" else s.theta - angles
        azr = np.deg2rad(az)
        xs = cx + (s.rho / pxscale) * np.cos(azr)
        ys = cy + (s.rho / pxscale) * np.sin(azr)
        refpa = getattr(m, "refpa_deg", None)
        syy, sxx = xp.meshgrid(xp.arange(sh, dtype=xp.float64), xp.arange(sw, dtype=xp.float64), indexing="ij")
        if refpa is not None:
            scx, scy = (sw - 1) / 2.0, (sh - 1) / 2.0
            dx, dy = (sxx - scx)[None], (syy - scy)[None]
            a = xp.asarray(np.deg2rad(az - refpa))
            ca, sa = xp.cos(a)[:, None, None], xp.sin(a)[:, None, None]
            sx = scx + ca * dx + sa * dy
            sy = scy - sa * dx + ca * dy
            stamps = ndi.map_coordinates(base, xp.stack([sy, sx]).reshape(2, -1), order=1, mode="constant", cval=0.0)
            stamps = stamps.reshape(n, sh, sw)
            inside = (sx >= 0) & (sx <= sw - 1) & (sy >= 0) & (sy <= sh - 1)
            stamps = stamps * inside
        else:
            stamps = xp.broadcast_to(base, (n, sh, sw))
        fx, fy = xs - sc[0], ys - sc[1]
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ddx, ddy = xp.asarray(fx - ix), xp.asarray(fy - iy)
        jj = xp.broadcast_to(xp.arange(n, dtype=xp.float64)[:, None, None], (n, sh, sw))
        coords = xp.stack([jj, syy[None] - ddy[:, None, None], sxx[None] - ddx[:, None, None]])
        shifted = ndi.map_coordinates(xp.ascontiguousarray(stamps), coords.reshape(3, -1), order=order,
                                      mode="constant", cval=0.0).reshape(n, sh, sw)
        ty = xp.asarray(iy - y0)[:, None, None] + syy.astype(xp.int64)[None]
        tx = xp.asarray(ix - x0)[:, None, None] + sxx.astype(xp.int64)[None]
        valid = (ty >= 0) & (ty < ny) & (tx >= 0) & (tx < nx)
        flat = xp.arange(n, dtype=xp.int64)[:, None, None] * (ny * nx) + ty * nx + tx
        be.scatter_add(out.reshape(-1), xp.where(valid, flat, 0).reshape(-1), xp.where(valid, shifted, 0.0).reshape(-1))
        out = out.astype(xp.float32).astype(xp.float64)        # the store to the float32 cube, source by source
    return out.astype(xp.float32)


def highpass(be: Backend, cube_dev, width: int, nan_aware: bool, dtype=np.float64):
    """High-pass a stack on the device, as ``highpass_stack`` does.

    The boxcar has an odd width, the border follows the IDL predecessor's rule (zeros within half a
    width of the edge), and NaN pixels stay NaN.

    Parameters
    ----------
    be : Backend
        The backend.
    cube_dev : array, shape (..., ny, nx)
        The stack.
    width : int
        Width of the boxcar, in pixels, made odd.  1 or less does nothing.
    nan_aware : bool
        Whether the boxcar averages only the finite pixels.
    dtype : dtype, default numpy.float64
        Precision of the filter.

    Returns
    -------
    stack : array, shape (..., ny, nx)
        The high-passed stack, float32.
    """
    xp, ndi = be.xp, be.ndi
    w = int(width)
    if w <= 1:
        return cube_dev.astype(xp.float32)
    if w % 2 == 0:
        w += 1
    img = cube_dev.astype(dtype)
    size = (1,) * (img.ndim - 2) + (w, w)
    fin = xp.isfinite(img)
    if nan_aware:
        num = ndi.uniform_filter(xp.where(fin, img, 0.0), size, mode="constant")
        den = ndi.uniform_filter(fin.astype(dtype), size, mode="constant")
        sm = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), xp.nan)
    else:
        sm = ndi.uniform_filter(img, size, mode="constant")
    h = w // 2
    out = img - sm
    out[..., :h, :] = 0.0
    out[..., -h:, :] = 0.0
    out[..., :, :h] = 0.0
    out[..., :, -h:] = 0.0
    out[~fin] = xp.nan
    return out.astype(xp.float32)


def bin_matrix(grp: np.ndarray) -> np.ndarray:
    """Return the averaging matrix of ``bin_by_groups``, the mean of each group.

    Parameters
    ----------
    grp : ndarray of int, shape (n,)
        Each frame's group, from 0.

    Returns
    -------
    B : ndarray, shape (ng, n)
        The matrix, each row averaging one group's frames.
    """
    ng = int(grp.max()) + 1
    B = np.zeros((ng, grp.size), np.float64)
    B[grp, np.arange(grp.size)] = 1.0
    return B / B.sum(axis=1, keepdims=True)


def bin_cube(be: Backend, cube_dev, grp: np.ndarray, dtype=np.float32):
    """Average each group's frames into a bin on the device, as ``klip.bin_by_groups`` does.

    A pixel without data in one of a group's frames is NaN in that group's bin and in no other.  The
    averaging matrix (:func:`bin_matrix`) alone would carry it into every bin, since its zeros times NaN
    are NaN, and frames whose edges move, as NOMIC's do, would lose in every bin what any frame lacks.

    Parameters
    ----------
    be : Backend
        The backend.
    cube_dev : array, shape (n, ny, nx)
        The frames.
    grp : ndarray of int, shape (n,)
        Each frame's group, from 0.
    dtype : numpy dtype, default numpy.float32
        Precision of the means.

    Returns
    -------
    binned : array, shape (ng, ny, nx)
        The bins, in ``dtype``.

    Notes
    -----
    Until 2026-11-28 the card took the matrix alone, and a pixel NaN in any frame was NaN in every bin.
    The CPU reducer's bins, and the card's for frames without NaN, are as before.
    """
    xp = be.xp
    Bm = xp.asarray(bin_matrix(grp).astype(dtype))
    flat = cube_dev.reshape(cube_dev.shape[0], -1)
    bad = ~xp.isfinite(flat)
    if bool(bad.any()):
        out = Bm @ xp.where(bad, 0.0, flat).astype(Bm.dtype)
        out[((Bm > 0).astype(Bm.dtype) @ bad.astype(Bm.dtype)) > 0] = xp.nan
    else:
        out = Bm @ flat.astype(Bm.dtype)
    return out.reshape(Bm.shape[0], *cube_dev.shape[1:])


ROTATE_CHUNK = 192     # frames per gather: keeps the coordinate arrays at ~100 MB


def rotate(be: Backend, imgs_dev, angles_deg: np.ndarray, cval: float, validity: bool = True):
    """Rotate a stack counterclockwise by each frame's angle, as ``rotate_ccw`` does, a chunk of frames per gather.

    Pixels from outside the frame take ``cval``, and a frame rotated by 0 comes back unchanged.

    Parameters
    ----------
    be : Backend
        The backend.
    imgs_dev : array, shape (K, ny, nx)
        The stack.
    angles_deg : ndarray, shape (K,)
        The angles, in degrees.
    cval : float
        Value of the pixels from outside the frame.
    validity : bool, default True
        Whether a pixel interpolated only from NaN pixels becomes NaN.

    Returns
    -------
    rotated : array, shape (K, ny, nx)
        The rotated stack, float64.
    """
    xp, ndi = be.xp, be.ndi
    K, ny, nx = imgs_dev.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    yy, xx = xp.meshgrid(xp.arange(ny, dtype=xp.float64), xp.arange(nx, dtype=xp.float64), indexing="ij")
    dx, dy = (xx - cx)[None], (yy - cy)[None]
    ang = np.asarray(angles_deg, float)
    out = xp.empty((K, ny, nx), xp.float64)
    for lo in range(0, K, ROTATE_CHUNK):
        hi = min(lo + ROTATE_CHUNK, K)
        a = xp.asarray(np.deg2rad(ang[lo:hi]))
        ca, sa = xp.cos(a)[:, None, None], xp.sin(a)[:, None, None]
        xs = cx + ca * dx + sa * dy
        ys = cy - sa * dx + ca * dy
        kk = xp.broadcast_to(xp.arange(hi - lo, dtype=xp.float64)[:, None, None], (hi - lo, ny, nx))
        inside = (xs >= 0) & (xs <= nx - 1) & (ys >= 0) & (ys <= ny - 1)
        coords = xp.stack([kk, ys, xs]).reshape(3, -1)
        blk = imgs_dev[lo:hi]
        fin = xp.isfinite(blk)
        src = xp.where(fin, blk, 0.0).astype(xp.float64)
        o = ndi.map_coordinates(src, coords, order=1, mode="constant", cval=0.0).reshape(hi - lo, ny, nx)
        if validity and not bool(fin.all()):
            w = ndi.map_coordinates(fin.astype(xp.float64), coords, order=1, mode="constant", cval=0.0).reshape(hi - lo, ny, nx)
            o[(w <= 1e-6) & inside] = xp.nan
        o[~inside] = cval
        zero = np.flatnonzero(ang[lo:hi] == 0.0)       # rotate_ccw returns a frame rotated by 0 unchanged
        if zero.size:
            zi = xp.asarray(zero)
            o[zi] = blk[zi].astype(xp.float64)
        out[lo:hi] = o
    return out


def residual_counts(be: Backend, res_dev, angles_deg: np.ndarray, zone: np.ndarray) -> Tuple[Optional[np.ndarray], int]:
    """Count the residual frames with data at each pixel of the north-up image, as ``klip.residual_counts`` does.

    Parameters
    ----------
    be : Backend
        The backend.
    res_dev : array, shape (M, ny, nx)
        The residual frames, as they are derotated.
    angles_deg : ndarray, shape (M,)
        Each frame's derotation angle, true north included, in degrees.
    zone : ndarray of bool, shape (ny, nx)
        The reduction zone.

    Returns
    -------
    counts : ndarray or None
        Number of frames with data at each pixel, on the host, in float32, or None when every pixel
        of the image has every frame.
    n_frames : int
        Number of frames with a finite pixel.
    """
    masks, n_frames = residual_masks(be, res_dev, angles_deg, zone)
    if masks is None:
        return None, n_frames
    return be.asnumpy(masks.sum(axis=0)).astype(np.float32), n_frames


def residual_masks(be: Backend, res_dev, angles_deg: np.ndarray, zone: np.ndarray) -> Tuple[Optional[Any], int]:
    """Find where each residual frame holds data in the north-up image, as ``klip.residual_masks`` does.

    Parameters
    ----------
    be : Backend
        The backend.
    res_dev : array, shape (M, ny, nx)
        The residual frames, as they are derotated.
    angles_deg : ndarray, shape (M,)
        Each frame's derotation angle, true north included, in degrees.
    zone : ndarray of bool, shape (ny, nx)
        The reduction zone.

    Returns
    -------
    masks : array of bool or None
        On the device, shape (M, ny, nx), True where each frame holds data, or None when every pixel of
        the image has every frame.
    n_frames : int
        Number of frames with a finite pixel.
    """
    from klip_tpe.klip import MASK_ON, _centred_grid
    xp = be.xp
    M, ny, nx = res_dev.shape
    fin = xp.isfinite(res_dev)
    frames = np.flatnonzero(be.asnumpy(fin.reshape(M, -1).any(axis=1)))
    zone = np.asarray(zone, bool)
    zd = xp.asarray(zone)
    holes = be.asnumpy((~fin & zd[None]).reshape(M, -1).any(axis=1))[frames]
    if zone.any():
        dx, dy = _centred_grid(ny, nx)
        reach = float(np.hypot(dx, dy)[zone].max()) + 1.5
    else:
        reach = 0.0
    inside = reach <= 0.5 * (min(nx, ny) - 1)
    if not holes.any() and inside:
        return None, int(frames.size)
    ang = np.asarray(angles_deg, float)
    masks = xp.zeros((M, ny, nx), bool)
    for sel, holed in ((frames[holes], True), (frames[~holes], False)):
        if not sel.size:
            continue
        if not holed and inside:
            masks[xp.asarray(sel)] = True
            continue
        for lo in range(0, sel.size, ROTATE_CHUNK):
            part = sel[lo:lo + ROTATE_CHUNK]
            m = (fin[xp.asarray(part)] | ~zd[None]).astype(xp.float64) if holed else \
                xp.ones((part.size, ny, nx), xp.float64)
            masks[xp.asarray(part)] = rotate(be, m, ang[part], cval=0.0, validity=False) >= MASK_ON
    return masks, int(frames.size)


def residual_noise(be: Backend, dr_dev) -> float:
    """Return the noise per frame of derotated residual frames, as ``klip.residual_noise`` does.

    Parameters
    ----------
    be : Backend
        The backend.
    dr_dev : array, shape (M, ny, nx)
        The derotated residual frames.

    Returns
    -------
    sigma : float
        1.4826 times the median absolute deviation, NaN with fewer than 10 values.
    """
    from klip_tpe.klip import NOISE_VALUES
    xp = be.xp
    fin = xp.isfinite(dr_dev)
    allfin = fin.all(axis=0)
    v = dr_dev[:, allfin].ravel() if bool(allfin.any()) else dr_dev[fin]
    if int(v.size) > NOISE_VALUES:
        v = v[::int(np.ceil(int(v.size) / float(NOISE_VALUES)))]
    if int(v.size) < 10:
        return float("nan")
    v = v.astype(xp.float64)
    return float(1.4826 * xp.median(xp.abs(v - xp.median(v))))


def nw_ang_comb(be: Backend, dr_dev, angles: np.ndarray, nan_var: bool = False, data=None):
    """Combine one derotated cube with noise weights on the device, as ``nw_ang_comb`` does.

    Parameters
    ----------
    be : Backend
        The backend.
    dr_dev : array, shape (M, ny, nx)
        The derotated cube.
    angles : ndarray, shape (M,)
        The frames' angles, in degrees.
    nan_var : bool, default False
        Whether each pixel's variance is taken over the frames with data there alone, as
        ``klip.nw_ang_comb``'s ``nan_var``.
    data : array of bool or None, default None
        Where each derotated frame holds data, on the device, for ``nan_var``, such as
        :func:`residual_masks` finds it.  None takes the frames' finite pixels.

    Returns
    -------
    image : array, shape (ny, nx)
        The combined image, float64.
    """
    xp = be.xp
    M = dr_dev.shape[0]
    if M == 1:
        return dr_dev[0].astype(xp.float64)
    fin = xp.isfinite(dr_dev)
    A = rotate(be, xp.where(fin, dr_dev, 0.0), -np.asarray(angles, float), cval=0.0)
    A = xp.where(xp.isfinite(A), A, 0.0)
    var = xp.var(A, axis=0, ddof=1)
    pos = var[var > 0]                                     # the floor from the variance over every frame
    vfloor = float(xp.median(pos)) * 1e-6 if int(pos.size) else 1e-30
    if nan_var:
        # the variance over the frames whose data, turned back, cover the pixel's stencil
        from klip_tpe.klip import MASK_ON
        have = fin if data is None else xp.asarray(data, bool)
        on = rotate(be, have.astype(xp.float64), -np.asarray(angles, float), cval=0.0, validity=False) >= MASK_ON
        cnt = on.sum(axis=0)
        part = cnt < M
        if bool(part.any()):
            Ap, op, cp = A[:, part], on[:, part], cnt[part]
            mean = (Ap * op).sum(axis=0) / xp.maximum(cp, 1)
            var = var.copy()
            var[part] = (((Ap - mean) ** 2) * op).sum(axis=0) / xp.maximum(cp - 1, 1)
            few = cnt < 3
            good = ~few & (var > 0)
            if bool(few.any()):
                var[few] = float(xp.median(var[good])) if bool(good.any()) else 0.0
    var = xp.maximum(var, vfloor)
    Ai = rotate(be, A, np.asarray(angles, float), cval=0.0)
    Vi = rotate(be, xp.broadcast_to(var, A.shape).copy(), np.asarray(angles, float), cval=0.0)
    Vi = xp.maximum(Vi, vfloor)
    Ai = xp.where(xp.isfinite(Ai), Ai, 0.0)
    Vi = xp.where(xp.isfinite(Vi), Vi, vfloor)
    inv = fin.astype(xp.float64) / Vi
    num = (Ai * inv).sum(axis=0)
    den = inv.sum(axis=0)
    out = num / xp.maximum(den, 1e-30)
    out[den <= 0] = xp.nan
    return out


# ----------------------------------------------------------------------------- KLIP
def reference_masks(angles: np.ndarray, k: int, angsep_deg: float, anglemax: float, n_min_ref: int,
                    fast: bool = False) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Make every target's reference mask and the mask of dropped targets, by ``klip_annular``'s rules.

    The rules are the automatic fast shortcut, the fallback for fewer than 4 references and the drop
    below ``n_min_ref`` with its 25 % floor.  The masks are those :func:`klip_tpe.klip.reference_mask`
    gives target by target, made at once.

    Parameters
    ----------
    angles : ndarray, shape (M,)
        The frames' angles, in degrees.
    k : int
        Number of KL modes asked for.
    angsep_deg : float
        The exclusion, in degrees of rotation (``angsep`` times the arc at the annulus).
    anglemax : float
        Largest rotation a reference may have, in degrees.
    n_min_ref : int
        Fewest references a target needs.
    fast : bool, default False
        Whether every frame references every target, the target included.

    Returns
    -------
    masks : ndarray of bool, shape (M, M)
        Row ``t`` the references of target ``t``.
    dropped : ndarray of bool, shape (M,)
        The dropped targets.
    info : dict
        ``klip_annular``'s info keys: ``fast``, ``auto_fast``, ``k_requested``, ``k_capped``, ``k``,
        ``nref``, ``nref_used``, ``n_dropped`` and, off the fast path, ``n_starved`` and
        ``drop_enabled``.
    """
    angles = np.asarray(angles, float)
    n = int(angles.size)
    paspan = float(angles.max() - angles.min()) if n >= 2 else 0.0
    auto_fast = angsep_deg <= 0 and anglemax >= paspan
    info: Dict[str, Any] = {"fast": bool(fast or auto_fast), "auto_fast": bool(auto_fast and not fast),
                            "k_requested": int(k), "k_capped": False, "n_frames": n}
    if fast or auto_fast:
        if n >= 2 and k >= n:
            k, info["k_capped"] = n - 1, True
        masks = np.ones((n, n), bool)                            # every frame, the target included
        return masks, np.zeros(n, bool), dict(info, k=int(k), nref=np.full(n, n - 1), nref_used=np.full(n, n - 1),
                                              n_dropped=0)                 # the keys klip_annular's fast path writes
    dpa = np.abs(angles[:, None] - angles[None, :])
    masks = (dpa >= angsep_deg) & (dpa <= anglemax)
    np.fill_diagonal(masks, False)
    nref = masks.sum(axis=1)
    nstarv = int((nref < n_min_ref).sum())
    do_drop = (n - nstarv) >= max(int(n_min_ref), int(np.ceil(0.25 * n)))
    dropped = do_drop & (nref < n_min_ref)
    few = np.flatnonzero((~dropped) & (nref < 4))                # the < 4 fallback: every other frame
    if few.size:
        masks[few] = True
        masks[few, few] = False
    masks[dropped] = False
    nref_used = masks.sum(axis=1)
    return masks, dropped, dict(info, k=int(k), nref=nref, nref_used=nref_used, n_starved=nstarv,
                                drop_enabled=bool(do_drop), n_dropped=int(dropped.sum()))


class Problems:
    """The distinct eigenproblems of one night's KLIP and which one each target uses.

    There is one problem per distinct reference set (the fast path has one for every target), in the
    order their first target appears.

    Parameters
    ----------
    masks : ndarray of bool, shape (M, M)
        Each target's references.
    dropped : ndarray of bool, shape (M,)
        The dropped targets.

    Attributes
    ----------
    M : int
        Number of frames.
    targets : ndarray of int
        The targets kept.
    prob_of : ndarray of int, shape (M,)
        Each frame's problem, -1 for a dropped target.
    rows : ndarray of bool, shape (P, M)
        Each problem's references.
    ids : list of ndarray of int
        Each problem's reference frames.
    nref : ndarray of int, shape (P,)
        Each problem's number of references.
    P : int
        Number of problems.
    """

    def __init__(self, masks: np.ndarray, dropped: np.ndarray):
        M = masks.shape[0]
        self.M = M
        self.targets = np.flatnonzero(~dropped)
        rows = masks[self.targets]
        uniq, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        # problems in the order their first target appears (the order the one-by-one code had)
        order = np.argsort(first, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        prob_of = np.full(M, -1, np.int64)
        prob_of[self.targets] = rank[inverse]
        self.prob_of = prob_of
        self.rows = uniq[order]                                   # (P, M) bool, problem p's references
        self.ids = [np.flatnonzero(r) for r in self.rows]
        self.nref = np.array([len(i) for i in self.ids], np.int64)
        self.P = int(self.rows.shape[0])

    def classes(self, step: int) -> List[Tuple[int, np.ndarray]]:
        """Group the problems into size classes, ``n_ref`` rounded up to a multiple of ``step``.

        Parameters
        ----------
        step : int
            The step, at least 1.

        Returns
        -------
        classes : list of tuple
            ``(size, problem indices)`` per class.
        """
        step = max(int(step), 1)
        sz = ((self.nref + step - 1) // step) * step
        return [(int(s), np.flatnonzero(sz == s)) for s in np.unique(sz)]


def klip_weights(be: Backend, G, prob: Problems, k: int, eigh_mode: str, compact: int, rr: bool = False,
                 eig_tol: Optional[float] = None, temp_mean: bool = False):
    """Return the KLIP weights of every target.

    For target t with references r and the top-k eigenpairs (lam, V) of ``G[r, r]``, the weights are
    ``w_t[r] = V diag(1/lam) V^T G[t, r]``, the modes at or below the cut dropped (:func:`kept_modes`),
    which is ``klip_annular``'s zone-Gram projection.  The target's residual is ``D[t] - W[i] @ D``.
    Under ``temp_mean`` the target and its references are taken less the references' mean frame
    (:func:`center_problems`, :func:`center_rows`, :func:`center_weights`), and the residual keeps that form.

    Parameters
    ----------
    be : Backend
        The backend.
    G : array, shape (M, M)
        The zone's Gram matrix, float64, on the device.
    prob : Problems
        The eigenproblems.
    k : int
        Number of KL modes.
    eigh_mode : str
        The solver (:meth:`Backend.eigh`).
    compact : int
        Step of the size classes, the problems solved on their own ``n_ref x n_ref`` sub-matrices.  0
        solves one padded M x M matrix per problem, the benchmark's way.
    rr : bool, default False
        Whether to add a float64 Rayleigh-Ritz step inside the solver's top-k subspace, for a float32
        solver.
    eig_tol : float or None, default None
        The eigenvalue cut, None for the round-off floor and a number for an absolute cut
        (:func:`kept_modes`).
    temp_mean : bool, default False
        Whether the references' mean frame is taken out of the target and the references.

    Returns
    -------
    W : array, shape (T, M)
        Row ``i`` the coefficients of the reference frames in target ``prob.targets[i]``'s subtraction,
        float64.
    n_modes : int
        Number of modes kept, over the problems.
    """
    xp = be.xp
    M, T, P = prob.M, len(prob.targets), prob.P
    tx = xp.asarray(prob.targets)
    probx = xp.asarray(prob.prob_of[prob.targets])
    W = xp.zeros((T, M), xp.float64)
    n_modes = 0

    def topk(w, V):
        order = xp.argsort(-w, axis=1)[:, :k]
        lam = xp.take_along_axis(w, order, axis=1).astype(xp.float64)
        Vk = xp.take_along_axis(V, order[:, None, :], axis=2).astype(xp.float64)
        return lam, Vk

    def ritz(A64, lam, Vk):
        # float64 Rayleigh-Ritz in span(Vk): eigenpairs of Vk^T A Vk, vectors Vk Q
        Y = A64 @ Vk
        Bm = xp.swapaxes(Vk, -1, -2) @ Y
        Bm = 0.5 * (Bm + xp.swapaxes(Bm, -1, -2))
        th, Q = be.eigh(xp.ascontiguousarray(Bm), "xbatched64")
        th, Q = th[:, ::-1], Q[:, :, ::-1]
        return th, Vk @ Q

    if compact <= 0:
        masks = xp.asarray(prob.rows.astype(np.float64))
        A = G[None] * (masks[:, :, None] * masks[:, None, :])
        if temp_mean:
            A, a, s = center_problems(xp, A, masks)
        A64 = A if rr else None
        w, V = be.eigh(A, eigh_mode)
        lam, Vk = topk(w, V)
        if rr:
            lam, Vk = ritz(A64, lam, Vk)
        kept = kept_modes(xp, lam, prob.nref, eig_tol)
        inv = xp.where(kept, 1.0 / xp.where(kept, lam, 1.0), 0.0)
        g = G[tx] * masks[probx]                                        # (T, M): G[t, refs]
        if temp_mean:
            g = center_rows(xp, g, masks[probx], a[probx], s[probx])
        c = xp.einsum("tm,tmk->tk", g, Vk[probx]) * inv[probx]
        W = xp.einsum("tk,tmk->tm", c, Vk[probx])
        if temp_mean:
            W = center_weights(xp, W, masks[probx])
        return W, int(kept.sum())

    for size, probs in prob.classes(compact):
        n_p = len(probs)
        idx = np.zeros((n_p, size), np.int64)
        valid = np.zeros((n_p, size), bool)
        for j, p in enumerate(probs):
            ii = prob.ids[p]
            idx[j, :len(ii)] = ii
            valid[j, :len(ii)] = True
        idx_x, vx = xp.asarray(idx), xp.asarray(valid)
        A = G[idx_x[:, :, None], idx_x[:, None, :]] * (vx[:, :, None] & vx[:, None, :])
        if temp_mean:
            xv = vx.astype(xp.float64)
            A, a, s = center_problems(xp, A, xv)
        A64 = A if rr else None
        w, V = be.eigh(A, eigh_mode)
        lam, Vk = topk(w, V)
        if rr:
            lam, Vk = ritz(A64, lam, Vk)
        kept = kept_modes(xp, lam, np.asarray(prob.nref)[probs], eig_tol)
        inv = xp.where(kept, 1.0 / xp.where(kept, lam, 1.0), 0.0)
        n_modes += int(kept.sum())
        # the targets of this class
        local = np.full(P, -1, np.int64)
        local[probs] = np.arange(n_p)
        tsel = np.flatnonzero(local[prob.prob_of[prob.targets]] >= 0)      # rows of W
        if tsel.size == 0:
            continue
        lp = xp.asarray(local[prob.prob_of[prob.targets[tsel]]])            # (Ts,) local problem index
        ii = idx_x[lp]                                                        # (Ts, size)
        g = G[tx[xp.asarray(tsel)][:, None], ii] * vx[lp]                     # (Ts, size): G[t, refs]
        if temp_mean:
            g = center_rows(xp, g, xv[lp], a[lp], s[lp])
        c = xp.einsum("ts,tsk->tk", g, Vk[lp]) * inv[lp]
        Wc = xp.einsum("tk,tsk->ts", c, Vk[lp]) * vx[lp]                      # (Ts, size)
        if temp_mean:
            Wc = center_weights(xp, Wc, xv[lp])
        rows = xp.repeat(xp.asarray(tsel), size)
        vflat = vx[lp].reshape(-1)
        W[rows[vflat], ii.reshape(-1)[vflat]] = Wc.reshape(-1)[vflat]
    return W, n_modes


def padded_weights(be: Backend, G, prob: "Problems", masks_x, lam, Vk, eig_tol: Optional[float] = None,
                   temp_mean: bool = False):
    """Return the KLIP weights from the top-k eigenpairs of the padded problems.

    Under ``temp_mean`` the eigenpairs are those of the centered problems (:func:`center_problems`), and
    the weights take the targets and their references less the references' mean frame.

    Parameters
    ----------
    be : Backend
        The backend.
    G : array, shape (M, M)
        The zone's Gram matrix.
    prob : Problems
        The eigenproblems.
    masks_x : array, shape (P, M)
        Each problem's references, float64 on the device.
    lam : array, shape (P, k)
        The eigenvalues, descending.
    Vk : array, shape (P, M, k)
        The eigenvectors, in M-space.
    eig_tol : float or None, default None
        The eigenvalue cut, None for the round-off floor and a number for an absolute cut
        (:func:`kept_modes`).
    temp_mean : bool, default False
        Whether the references' mean frame is taken out of the target and the references.

    Returns
    -------
    W : array, shape (T, M)
        The weights.
    n_modes : int
        Number of modes kept, those above the cut.
    """
    xp = be.xp
    tx = xp.asarray(prob.targets)
    probx = xp.asarray(prob.prob_of[prob.targets])
    kept = kept_modes(xp, lam, prob.nref, eig_tol)
    inv = xp.where(kept, 1.0 / xp.where(kept, lam, 1.0), 0.0)
    g = G[tx] * masks_x[probx]                                          # (T, M): G[t, refs]
    if temp_mean:
        a = masks_x * (masks_x @ G)                                     # A x of each problem, G symmetric
        g = center_rows(xp, g, masks_x[probx], a[probx], a.sum(axis=1)[probx])
    c = xp.einsum("tm,tmk->tk", g, Vk[probx]) * inv[probx]
    W = xp.einsum("tk,tmk->tm", c, Vk[probx])
    if temp_mean:
        W = center_weights(xp, W, masks_x[probx])
    return W, int(kept.sum())


#: the largest padded stack sent to the solver at once, in bytes (float64): more sectors are
#: batched together while they fit; the rest go in further calls
BATCH_BYTES = 6 * 1024 ** 3
#: the largest stack of masked frames (targets x frames x pixels, float64) :func:`masked_residuals`
#: forms at once
MASKED_BYTES = 512 * 1024 ** 2


def masked_residuals(be: Backend, D, fin, prob: "Problems", k: int, eigh_mode: str, eig_tol: Optional[float],
                     min_px: int, spat_mean: bool = False,
                     temp_mean: bool = False) -> Optional[Tuple[np.ndarray, Any, Dict[str, int]]]:
    """Return the masked fit's residuals of the targets whose references or own frame lack data in a sector.

    Target t is fit on P, the sector's pixels where it and every one of its references hold data, as
    ``klip.klip_annular``'s masked fit does (``KLIPParams.nan_fit``): its Gram matrix is the frames'
    products over P alone, its eigenproblem that matrix at its references, and its residual is its frame
    minus the weighted references on P, NaN elsewhere in the sector.  A target with fewer than ``min_px``
    pixels in P is NaN throughout the sector.  ``spat_mean`` takes each frame on its own mean over P, and
    ``temp_mean`` the target and its references less the references' mean frame on P, as the CPU does.

    Parameters
    ----------
    be : Backend
        The backend.
    D : array, shape (M, m)
        The sector's frames, NaN set to 0, float64.
    fin : array of bool, shape (M, m)
        Where the frames hold data.
    prob : Problems
        The eigenproblems, with each target's references.
    k : int
        Number of KL modes.
    eigh_mode : str
        The solver (:meth:`Backend.eigh`).
    eig_tol : float or None
        The eigenvalue cut (:func:`kept_modes`).
    min_px : int
        Fewest pixels of P a fit takes.
    spat_mean : bool, default False
        Whether each frame is taken less its mean over P.
    temp_mean : bool, default False
        Whether the target and its references are taken less the references' mean frame.

    Returns
    -------
    fitted : tuple or None
        ``(targets, residuals, counts)``: the frames fit on part of the sector, their residuals, shape
        ``(len(targets), m)``, and ``masked_fits``, ``masked_short`` and ``masked_px``, the counts
        ``klip_annular`` reports.  None when every kept target has all its pixels.
    """
    xp = be.xp
    M, m = D.shape
    tg = np.asarray(prob.targets)
    if tg.size == 0 or bool(fin.all()):
        return None
    refs = prob.rows[prob.prob_of[tg]]                                         # (T, M), host
    nanref = xp.asarray(refs.astype(np.float64)) @ (~fin).astype(xp.float64)    # references without data
    P = fin[xp.asarray(tg)] & (nanref < 0.5)
    aff = np.flatnonzero(be.asnumpy(~P.all(axis=1)))
    if aff.size == 0:
        return None
    ta = tg[aff]
    Pa = P[xp.asarray(aff)]
    npx = be.asnumpy(Pa.sum(axis=1))
    res = xp.full((ta.size, m), xp.nan, xp.float64)
    lost = int(be.asnumpy((fin[xp.asarray(ta)] & ~Pa).sum()))
    ok = np.flatnonzero(npx >= int(min_px))
    step = max(1, int(MASKED_BYTES // max(M * m * 8, 1)))
    for c0 in range(0, ok.size, step):
        ii = ok[c0:c0 + step]
        ix = xp.asarray(ii)
        tt = xp.asarray(ta[ii])
        Pf = Pa[ix].astype(xp.float64)                                          # (c, m)
        r = xp.asarray(refs[aff[ii]].astype(np.float64))                        # (c, M)
        DP = None
        if k > 0 or spat_mean:
            DP = D[None] * Pf[:, None, :]                                       # (c, M, m)
            if spat_mean:
                # each frame less its mean over P, and 0 off P as before
                npx_c = xp.maximum(Pf.sum(axis=1), 1.0)
                DP -= (DP.sum(axis=2) / npx_c[:, None])[:, :, None] * Pf[:, None, :]
        W = xp.zeros((ii.size, M), xp.float64)
        if k > 0:
            G = DP @ xp.swapaxes(DP, 1, 2)                                      # (c, M, M) over P alone
            if not spat_mean:
                DP = None
            A = G * (r[:, :, None] * r[:, None, :])
            if temp_mean:
                A, a, s = center_problems(xp, A, r)
            w, V = be.eigh(A, eigh_mode)
            order = xp.argsort(-w, axis=1)[:, :k]
            lam = xp.take_along_axis(w, order, axis=1).astype(xp.float64)
            Vk = xp.take_along_axis(V, order[:, None, :], axis=2).astype(xp.float64)
            kept = kept_modes(xp, lam, refs[aff[ii]].sum(axis=1), eig_tol)
            inv = xp.where(kept, 1.0 / xp.where(kept, lam, 1.0), 0.0)
            g = G[xp.arange(ii.size), tt, :] * r                               # (c, M): G_t[t, refs]
            if temp_mean:
                g = center_rows(xp, g, r, a, s)
            W = xp.einsum("ck,cmk->cm", xp.einsum("cm,cmk->ck", g, Vk) * inv, Vk)
            del G, A
        if temp_mean:
            W = center_weights(xp, W, r)
        if spat_mean:
            fit = DP[xp.arange(ii.size), tt, :] - xp.einsum("cm,cmp->cp", W, DP)
        else:
            fit = D[tt] - W @ D
        res[ix] = xp.where(Pa[ix], fit, xp.nan)
    counts = {"masked_fits": int(ok.size), "masked_short": int(ta.size - ok.size), "masked_px": lost}
    return ta, res, counts


def klip_annular(be: Backend, bc_dev, bang: np.ndarray, *, k: int, inrad: float, outrad: float, n_ang: int,
                 angsep: float, anglemax: float, n_min_ref: int, lam_over_d_px: float,
                 arc_radii: Optional[Tuple[float, float]] = None, zone_center=None, zone_angles: str = "ccw",
                 fast: bool = False, eigh_mode: str = "xbatched64", compact: int = 0, rr: bool = False,
                 batch_sectors: bool = True, zone_cache: Optional[Dict[Any, Any]] = None,
                 keep_nan: bool = True, eig_tol: Optional[float] = None, nan_fit: str = "masked",
                 nan_min_px: int = 50, spat_mean: bool = False,
                 temp_mean: bool = False) -> Tuple[Any, Dict[str, Any]]:
    """Run annular KLIP on one binned, high-passed cube on the device, in the Gram-matrix formulation.

    The reference sets are per target, as ``klip_annular``'s slow path makes them.  Pixels outside the
    zones are NaN, and dropped targets are NaN frames.  With ``batch_sectors`` on the padded path, the
    eigenproblems of every sector go to the solver in one call, in chunks of at most
    :data:`BATCH_BYTES`, since the sectors share the frames and the reference sets and so their padded
    stacks have one shape.  cuSOLVER's batched solver is far from busy with one sector's hundred
    matrices of 100^2 at a time, and eight sectors in one call cost little more than one.

    Parameters
    ----------
    be : Backend
        The backend.
    bc_dev : array, shape (M, ny, nx)
        The cube.
    bang : ndarray, shape (M,)
        The binned frames' angles, in degrees.
    k : int
        Number of KL modes.
    inrad : float
        Inner radius of the annulus, in pixels.
    outrad : float
        Outer radius of the annulus, in pixels.
    n_ang : int
        Number of azimuthal sectors, at least 1.
    angsep : float
        The exclusion, in units of the arc at the annulus.
    anglemax : float
        Largest rotation a reference may have, in degrees.
    n_min_ref : int
        Fewest references a target needs.
    lam_over_d_px : float
        lambda/D, in pixels.
    arc_radii : tuple of 2 floats or None, default None
        Radii the arc is measured between.  None takes the annulus'.
    zone_center : tuple of 2 floats or None, default None
        Center of the zones.  None takes the frame's.
    zone_angles : str, default "ccw"
        How the sectors' angles run.
    fast : bool, default False
        Whether every frame references every target.
    eigh_mode : str, default "xbatched64"
        The solver.
    compact : int, default 0
        Step of the size classes (:func:`klip_weights`).
    rr : bool, default False
        Whether to add the float64 Rayleigh-Ritz step.
    batch_sectors : bool, default True
        Whether the padded path batches the sectors.
    zone_cache : dict or None, default None
        Cache of the sectors' pixel indices, shared between calls.
    keep_nan : bool, default True
        Whether a target's NaN pixels come out NaN, as ``klip_annular``'s ``KLIPParams.keep_nan``.
    eig_tol : float or None, default None
        The eigenvalue cut, as ``klip_annular``'s ``KLIPParams.eig_tol`` (:func:`kept_modes`).
    nan_fit : {"masked", "zero"}, default "masked"
        How the fit treats NaN, as ``klip_annular``'s ``KLIPParams.nan_fit``: "masked" fits each target
        whose sector lacks data in it or a reference on the pixels where all of them hold data
        (:func:`masked_residuals`), and "zero" takes NaN as 0.
    nan_min_px : int, default 50
        Fewest pixels a masked fit takes, as ``KLIPParams.nan_min_px``.
    spat_mean : bool, default False
        Whether each frame is taken less its mean over the sector, as ``KLIPParams.spat_mean``.
    temp_mean : bool, default False
        Whether each target and its references are taken less the references' mean frame, as
        ``KLIPParams.temp_mean``.  The Gram matrix holds it: the centered references' matrix is
        ``H G[r, r] H`` (:func:`center_problems`).  The card takes both since 2026-12-17 (a user's note of
        2026-12-16).

    Returns
    -------
    residuals : array, shape (M, ny, nx)
        The residuals, float32.
    info : dict
        ``klip_annular``'s info keys, with ``n_modes`` per sector.
    zone_cache : dict or None
        Given the sectors' pixel indices of this geometry, when they were not in it.
    """
    from klip_tpe.klip import arcdist_deg, zone_indices
    xp = be.xp
    M, ny, nx = bc_dev.shape
    a_in, a_out = (inrad, outrad) if arc_radii is None else (float(arc_radii[0]), float(arc_radii[1]))
    arc = arcdist_deg(a_in, a_out, lam_over_d_px)
    angsep_deg = float(angsep) * abs(arc)
    masks, dropped, info = reference_masks(np.asarray(bang, float), int(k), angsep_deg, float(anglemax),
                                           int(n_min_ref), fast=fast)
    k_eff = int(min(info["k"], M))
    nan_fit = str(nan_fit or "zero").lower()
    if nan_fit not in ("masked", "zero"):
        raise ValueError(f"nan_fit is 'masked' or 'zero', not {nan_fit!r}")
    info.update(arcdist=arc, k_effective=k_eff, rdi=False, fm=False, library_as_adi=False,
                n_basis_frames=M, klip_gram="zone", dropped=dropped, nan_fit=nan_fit)
    mcount = {"masked_fits": 0, "masked_short": 0, "masked_px": 0}
    prob = Problems(masks, dropped)
    flat = bc_dev.reshape(M, ny * nx)
    out = xp.full((M, ny * nx), xp.nan, xp.float32)
    keep_t = xp.asarray(prob.targets)
    n_modes = []
    sectors = []
    n_ang = int(max(n_ang, 1))
    zkey = (ny, nx, float(inrad), float(outrad), n_ang, None if zone_center is None else tuple(zone_center), zone_angles)
    zones = None if zone_cache is None else zone_cache.get(zkey)
    if zones is None:
        zones = []
        for jj in range(n_ang):
            a0 = jj * 360.0 / n_ang
            a1 = min((jj + 1) * 360.0 / n_ang, 360.0)
            idx = zone_indices((ny, nx), inrad, outrad, a0, a1, zone_center, zone_angles)
            if idx.size:
                zones.append(xp.asarray(idx))
        if zone_cache is not None:
            zone_cache[zkey] = zones
    for idx_d in zones:
        D0 = flat[:, idx_d].astype(xp.float64)
        D0 = xp.where(xp.isfinite(D0), D0, 0.0)
        # spat_mean: each frame less its mean over the sector, the NaN taken as 0, as the CPU's plain path
        D = D0 - D0.mean(axis=1, keepdims=True) if spat_mean else D0
        sectors.append((idx_d, D0, D, D @ D.T))                   # the Gram matrix (M, M) float64
    # each target's references, for the temporal mean's weights
    tmask = xp.asarray(prob.rows[prob.prob_of[prob.targets]].astype(np.float64)) if temp_mean else None

    def put(idx_d, D0, res, nm):
        n_modes.append(nm)
        tmp = xp.full((M, idx_d.size), xp.nan, xp.float64)
        tmp[keep_t] = res
        fin = xp.isfinite(flat[:, idx_d])
        if nan_fit == "masked":
            # the targets the sector's NaN reach, fit on the pixels where they and their references hold data
            got = masked_residuals(be, D0, fin, prob, k_eff, eigh_mode, eig_tol, int(nan_min_px),
                                   spat_mean=spat_mean, temp_mean=temp_mean)
            if got is not None:
                ta, rr, cnt = got
                tmp[xp.asarray(ta)] = rr
                for kk, v in cnt.items():
                    mcount[kk] += v
        if keep_nan:
            tmp[~fin] = xp.nan                                  # a pixel without data stays without
        out[:, idx_d] = tmp.astype(xp.float32)

    if k_eff == 0:
        for idx_d, D0, D, G in sectors:
            put(idx_d, D0, D[keep_t] - center_weights(xp, xp.zeros_like(tmask), tmask) @ D if temp_mean
                else D[keep_t], 0)
    elif compact > 0 or not batch_sectors:
        for idx_d, D0, D, G in sectors:
            W, nm = klip_weights(be, G, prob, k_eff, eigh_mode, compact, rr, eig_tol, temp_mean=temp_mean)
            put(idx_d, D0, D[keep_t] - W @ D, nm)
    else:
        P = prob.P
        masks_x = xp.asarray(prob.rows.astype(np.float64))             # (P, M)
        pair = masks_x[:, :, None] * masks_x[:, None, :]              # (P, M, M)
        # the temporal mean's centering takes a stack as large again for a moment
        per_sector = P * M * M * 8 * (2 if temp_mean else 1)
        step = max(1, int(BATCH_BYTES // max(per_sector, 1)))
        for s0 in range(0, len(sectors), step):
            chunk = sectors[s0:s0 + step]
            A = xp.concatenate([G[None] * pair for _, _, _, G in chunk], axis=0)     # (S*P, M, M)
            if temp_mean:
                A = center_problems(xp, A, xp.concatenate([masks_x] * len(chunk), axis=0))[0]
            A64 = A if rr else None
            w, V = be.eigh(A, eigh_mode)
            order = xp.argsort(-w, axis=1)[:, :k_eff]
            lam = xp.take_along_axis(w, order, axis=1).astype(xp.float64)
            Vk = xp.take_along_axis(V, order[:, None, :], axis=2).astype(xp.float64)
            if rr:
                Y = A64 @ Vk
                Bm = xp.swapaxes(Vk, -1, -2) @ Y
                Bm = 0.5 * (Bm + xp.swapaxes(Bm, -1, -2))
                th, Q = be.eigh(xp.ascontiguousarray(Bm), "xbatched64")
                lam, Vk = th[:, ::-1], Vk @ Q[:, :, ::-1]
            del A, w, V
            for si, (idx_d, D0, D, G) in enumerate(chunk):
                W, nm = padded_weights(be, G, prob, masks_x, lam[si * P:(si + 1) * P], Vk[si * P:(si + 1) * P],
                                       eig_tol, temp_mean=temp_mean)
                put(idx_d, D0, D[keep_t] - W @ D, nm)
            del lam, Vk
    info["n_modes"] = n_modes
    if nan_fit == "masked":
        info.update(mcount)
    return out.reshape(M, ny, nx), info
