"""The matched filter correlates only the part of an image that holds data (``metrics.correlate_nonzero``).

A reduction's image is NaN, zero-filled for the matched filter, outside its zone.  Since 2026-12-01 each
reduction works on frames cropped to its zone, and the score's correlation of the whole 660 px frame became
as long as the reduction: 0.21 s a score against 0.014 s on the zone's 112 px (a user's note of
2026-12-01).  What must hold:

* the correlation and the convolution equal ``ndimage``'s on the whole image to the bit, for kernels of
  either parity, data at the image's edge, an empty image and one that fills most of the frame,
* the score and the S/N map built on it are the same to the bit.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from klip_tpe import metrics, products
from klip_tpe.metrics import MawetPeakSNR, Objective, Source, correlate_nonzero, mawet_peak_snr


def _whole(img, k, correlate=True):
    return (ndimage.correlate if correlate else ndimage.convolve)(img, k, mode="nearest")


@pytest.mark.parametrize("seed", range(6))
def test_the_box_gives_ndimages_correlation_to_the_bit(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        ny, nx = (int(v) for v in rng.integers(16, 120, 2))
        img = np.zeros((ny, nx))
        y0, x0 = int(rng.integers(0, ny)), int(rng.integers(0, nx))     # at the edge, now and then
        h, w = int(rng.integers(1, ny)), int(rng.integers(1, nx))
        img[y0:y0 + h, x0:x0 + w] = rng.normal(size=img[y0:y0 + h, x0:x0 + w].shape)
        k = rng.normal(size=tuple(int(v) for v in rng.integers(1, 14, 2)))
        for corr in (True, False):
            np.testing.assert_array_equal(correlate_nonzero(img, k, correlate=corr), _whole(img, k, corr))


def test_an_empty_image_and_a_full_one():
    k = np.ones((5, 4))
    z = np.zeros((30, 40), np.float32)
    out = correlate_nonzero(z, k)
    assert out.dtype == np.float32 and not out.any()
    full = np.random.default_rng(1).normal(size=(30, 40))
    np.testing.assert_array_equal(correlate_nonzero(full, k), _whole(full, k))


def _zone_image(size=200, r_in=6, r_out=40, seed=2):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.hypot(xx - (size - 1) / 2, yy - (size - 1) / 2)
    return np.where((rr > r_in) & (rr < r_out), rng.normal(size=(size, size)), np.nan)


def test_the_score_and_the_snr_map_are_the_same(monkeypatch):
    img, clean = _zone_image(seed=2), _zone_image(seed=3)
    px, fwhm = 0.0179, 9.0
    src = [Source(0.42, 30.0, 3e-3), Source(0.5, 200.0, 3e-3)]

    def run():
        metrics.clear_prepared_cache()
        snr, det = mawet_peak_snr(img, [s.rho for s in src], [s.theta for s in src], px, fwhm,
                                  return_details=True)
        score = Objective(MawetPeakSNR(pxscale=px, fwhm=fwhm), clean_subtract=True).score_search(img, src, clean)
        return snr, det, score.score, products.snr_map(img, fwhm)

    new = run()
    monkeypatch.setattr(metrics, "correlate_nonzero", lambda a, k, correlate=True: _whole(a, k, correlate))
    monkeypatch.setattr(products, "correlate_nonzero", lambda a, k, correlate=True: _whole(a, k, correlate))
    old = run()
    np.testing.assert_array_equal(new[0], old[0])
    assert new[1] == old[1] and new[2] == old[2]
    np.testing.assert_array_equal(new[3], old[3])
