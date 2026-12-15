"""Contract tests for dataset/image_sim.py on synthetic stars and PSFs (no data needed).

    uv run python -m test.test_image_sim

Checks flux conservation, sub-pixel placement to 1/(2*sub_pixel_bins) pixel under the
x -> index x - 0.5 pixel-centre convention, that the PSF core centroid ignores negative
wings, that the noise model has the stated mean and variance, and the FFT-size helper.
"""

import numpy as np

from dataset.image_sim import (
    FFT_PRIMES,
    add_noise,
    convolve_smooth,
    next_smooth_size,
    psf_centroid,
    simulate,
)

SEED = 0
NPIX = 64
SUB_PIXEL_BINS = 8
CENTROID_RADIUS = 4


def gaussian_psf(size=15, sigma=1.5, centre=None):
    """Circular Gaussian stamp; the peak defaults to the stamp centre."""
    centre = (size - 1) / 2 if centre is None else centre
    rows, columns = np.mgrid[0:size, 0:size]
    return np.exp(-((rows - centre) ** 2 + (columns - centre) ** 2) / (2 * sigma**2))


def check_flux_conservation(rng):
    num_stars = 200
    x = rng.uniform(15, NPIX - 15, num_stars)
    y = rng.uniform(15, NPIX - 15, num_stars)
    flux = rng.uniform(100, 1000, num_stars)
    ideal, observed = simulate(x, y, flux, gaussian_psf(), NPIX, SUB_PIXEL_BINS,
                               CENTROID_RADIUS)
    assert np.isclose(ideal.sum(), flux.sum()), "ideal does not hold every star's flux"
    assert np.isclose(observed.sum(), flux.sum(), rtol=1e-6), \
        f"convolution changed total flux: {observed.sum()} vs {flux.sum()}"
    print("flux conservation: ideal and observed sums equal the input flux")


def check_sub_pixel_placement():
    tolerance = 1 / (2 * SUB_PIXEL_BINS) + 1e-3
    # PSF peak off the stamp centre (index 5 of 17), so the stamp-offset correction is
    # exercised; on a pixel centre, so its core centroid is exact.
    psf = gaussian_psf(size=17, centre=5.0)
    measure_radius = 8  # wide enough that disk truncation does not bias the measurement
    for x, y in [(20.3, 31.7), (40.95, 22.05), (30.5, 30.5)]:
        _, observed = simulate(np.array([x]), np.array([y]), np.array([1000.0]), psf, NPIX,
                               SUB_PIXEL_BINS, CENTROID_RADIUS)
        row, column = psf_centroid(observed, measure_radius)
        assert abs(column - (x - 0.5)) <= tolerance and abs(row - (y - 0.5)) <= tolerance, \
            f"star at ({x}, {y}) landed at index ({column:.3f}, {row:.3f})"
    print(f"sub-pixel placement: within 1/(2*{SUB_PIXEL_BINS}) pixel of x - 0.5")


def check_centroid_ignores_negative_wings():
    psf = gaussian_psf(size=21)
    psf[:, :4] -= 0.3  # a strong negative wing on one side, outside the core
    columns = np.mgrid[0:21, 0:21][1]
    full_moment_column = (psf * columns).sum() / psf.sum()
    assert abs(full_moment_column - 10) > 1, "test PSF's wing should drag the full moment"
    row, column = psf_centroid(psf, CENTROID_RADIUS)
    assert abs(row - 10) < 1e-6 and abs(column - 10) < 1e-6, \
        f"core centroid pulled to ({row:.3f}, {column:.3f})"
    print("PSF centroid: negative wings ignored")


def check_smooth_convolution_preserves_mean():
    field = np.full((NPIX, NPIX), 50.0)
    smoothed = convolve_smooth(field, gaussian_psf(), CENTROID_RADIUS)
    interior = smoothed[10:-10, 10:-10]
    assert np.allclose(interior, 50.0, rtol=1e-6), "smooth convolution changed a flat field"
    print("smooth convolution: flat field unchanged away from edges")


def check_noise_statistics(rng):
    level, read_noise, num_reads = 400.0, 4.7, 4.0
    image = np.full((400, 400), level)
    residual = add_noise(image, read_noise, num_reads, rng) - image
    expected_variance = level + read_noise**2 * num_reads
    assert abs(residual.mean()) < 0.1, f"noise mean {residual.mean():.3f} is not ~0"
    assert np.isclose(residual.var(), expected_variance, rtol=0.02), \
        f"noise variance {residual.var():.1f}, expected {expected_variance:.1f}"
    print("noise: zero mean, variance = signal + read_noise^2 * num_reads")


def check_next_smooth_size():
    for size in [1, 13, 97, 2048 + 65, 4099]:
        smooth = next_smooth_size(size)
        remainder = smooth
        for prime in FFT_PRIMES:
            while remainder % prime == 0:
                remainder //= prime
        assert smooth >= size and remainder == 1, f"next_smooth_size({size}) = {smooth}"
    assert next_smooth_size(2112) == 2112 and next_smooth_size(2113) == 2156
    print(f"next_smooth_size: smallest {max(FFT_PRIMES)}-smooth integer >= size")


def main():
    rng = np.random.default_rng(SEED)
    check_flux_conservation(rng)
    check_sub_pixel_placement()
    check_centroid_ignores_negative_wings()
    check_smooth_convolution_preserves_mean()
    check_noise_statistics(rng)
    check_next_smooth_size()
    print("all image-simulation contracts hold")


if __name__ == "__main__":
    main()
