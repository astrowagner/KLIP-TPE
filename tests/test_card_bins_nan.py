"""The card's bins of frames that hold NaN, as the CPU's (klip_gpu.bin_cube).

Found while testing the masked KLIP fit of a user's note of 2026-11-27.  The card averaged each bin's
frames with a matrix whose zeros times NaN are NaN, so a pixel without data in any frame was NaN in every
bin.  On frames whose edge moves from one to the next, as NOMIC's do, the card's bins lost what any
frame lacked, while the CPU's lose only what one of their own frames lacks, and a run that reduces its
clean draws on the CPU and its injected ones on the card compared two different reductions.
"""
from __future__ import annotations

import numpy as np

from klip_tpe import klip_gpu as kg
from klip_tpe.gpu_reducer import GPUKLIPReducer
from klip_tpe.injection import GaussianPSF
from klip_tpe.klip import bin_by_groups, bin_groups
from klip_tpe.metrics import Source
from klip_tpe.reducer import Dataset, KLIPReducer, ReductionRequest
from klip_tpe.synthetic import synthetic_klip_dataset

PX = 0.05
LAM = 3.89 * PX / 206265 * 8.2
PARAMS = dict(k_klip=4, bin=2, filter=7, n_ang=2, angsep=0.3, anglemax=360.0, inrad=6, outrad=24, fast=False,
              n_min_ref=4, corr_thresh=0.0, noise_max=10.0, coronoise_max=10.0)


def _moving_edge() -> Dataset:
    ds = synthetic_klip_dataset(nframes=24, size=64, pa_span=90, seed=4)
    cube = np.array(ds.cube, np.float32)
    for t in range(cube.shape[0]):
        cube[t, :, :14 + (t % 5)] = np.nan                   # the edge moves from frame to frame
    return Dataset(cube, ds.angles, ds.tags, texp=ds.texp, name="moving", meta=dict(ds.meta or {}))


def test_a_bin_is_nan_only_where_one_of_its_own_frames_is():
    ds = _moving_edge()
    grp = bin_groups(np.asarray(ds.angles, float), 3, 360.0)
    be = kg.Backend("numpy")
    for dtype in (np.float32, np.float64):
        cpu = bin_by_groups(ds.cube, grp, dtype=dtype)
        dev = kg.bin_cube(be, np.asarray(ds.cube), grp, dtype)
        np.testing.assert_array_equal(np.isnan(dev), np.isnan(cpu))
        np.testing.assert_allclose(dev, cpu, rtol=1e-6, atol=1e-6 * float(np.nanmax(np.abs(cpu))), equal_nan=True)
    # the matrix alone, as before, lost in every bin what any frame lacked
    old = (kg.bin_matrix(grp) @ np.asarray(ds.cube, float).reshape(24, -1)).reshape(cpu.shape)
    assert np.isnan(old).sum() > np.isnan(cpu).sum()
    # frames without NaN bin as before, to the bit
    clean = np.nan_to_num(np.asarray(ds.cube))
    np.testing.assert_array_equal(kg.bin_cube(be, clean, grp, np.float32),
                                  (kg.bin_matrix(grp).astype(np.float32) @ clean.reshape(24, -1)).reshape(cpu.shape))


def test_the_card_reduces_frames_with_a_moving_edge_as_the_cpu():
    ds = _moving_edge()
    red = KLIPReducer(ds, PX, LAM, 8.2, injection_model=GaussianPSF(4.0, star_flux=1e4), outrad_cap=30)
    g = GPUKLIPReducer.from_cpu(red)
    g.backend_name = "numpy"
    for inj in (None, [Source(0.8, 30.0, 3e-3), Source(0.9, 200.0, 3e-3)]):
        a = red.reduce(ReductionRequest(dict(PARAMS), inj)).image
        b = g.reduce(ReductionRequest(dict(PARAMS), inj)).image
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        assert np.nanmax(np.abs(a - b)) <= 1e-3 * float(np.nanstd(a))
    assert g.stats["gpu_jobs"] == 2, "the device path ran, not the CPU fallback"
