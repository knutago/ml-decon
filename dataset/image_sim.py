"""Render a star list into an (ideal, observed) image pair with an empirical PSF.

Library only; run through

    uv run python -m script.make_sim_images config/<experiment>.yaml

Ported from mkimage.py (AIDecon/forAIproj). Per band: magnitudes become electrons from the
zeropoint and exposure time; stars are laid on the detector grid with sub-pixel accuracy
(the `ideal`: point sources, no PSF); that field is convolved with the band's empirical PSF;
then the unresolved light of stars below the star list's `minmass`, a sky pedestal, and
photon plus read noise are added (the `observed`). Both are in electrons. The ideal holds
only the drawn stars: the unresolved light and the sky are part of what the observation
adds, not part of what deconvolution should recover.

Design notes:

  * Sub-pixel placement: stars are grouped into sub_pixel_bins x sub_pixel_bins phase bins
    within a pixel. Each group is accumulated at integer pixels and its residual offset,
    together with the PSF's own off-centre position in its stamp, is applied as a Fourier
    phase ramp (shift theorem: F{f(x - d)}(k) = F{f}(k) exp(-2 pi i k d)), so one inverse
    transform serves every group. Placement is accurate to 1/(2 * sub_pixel_bins) pixel.
  * The PSF centroid is measured on its positive core only. The empirical F435W PSF carries
    13% of its absolute flux in noisy negative wings, which drag the full first moment a
    whole pixel off the core; the core centroid is stable to ~0.1 pixel over radii 3-6.
  * The unresolved light is reconstructed from the same par file and IMF integrals as the
    star list, so it stays consistent with the drawn stars rather than being a free
    parameter. Its pixel-to-pixel variance (surface-brightness fluctuations) comes from the
    discreteness of those stars and is smoothed by the PSF to get its correlation length.
  * Noise: Poisson about the accumulated electrons of the whole stack, plus read noise over
    nexp reads. Drizzle correlation, CTE and cosmic rays are not modelled. Pixels driven
    negative by the PSF's negative wings contribute no photon noise.
"""

import numpy as np

from dataset.isochrone import read_isochrone
from dataset.star_list import (
    extinction_ratios,
    radial_profile,
    resolved_fractions,
    unresolved_flux_moments,
)

UNRESOLVED_MASS_SAMPLES = 400  # mass grid for the unresolved-light integrals


FFT_PRIMES = (2, 3, 5, 7, 11)


def next_smooth_size(size):
    """Smallest integer >= size whose only prime factors are FFT_PRIMES (fast FFT length).

    Matches scipy.fft.next_fast_len, which the original script used. The padded size is
    not cosmetic: a sub-pixel Fourier shift is periodic over the frame, so a different
    size changes the observed image at the ~1e-3 level near bright stars.
    """
    candidate = size
    while True:
        remainder = candidate
        for prime in FFT_PRIMES:
            while remainder % prime == 0:
                remainder //= prime
        if remainder == 1:
            return candidate
        candidate += 1


def read_star_list(path):
    """Star list as a structured array with fields X, Y and one per band (upper case)."""
    return np.genfromtxt(path, names=True, dtype=float)


def psf_centroid(psf, radius):
    """Flux-weighted centroid (row, column) of the PSF core, in array index units.

    Weights are the positive PSF values within `radius` pixels of the peak; see the module
    docstring for why the full first moment is not used.
    """
    rows, columns = np.mgrid[0:psf.shape[0], 0:psf.shape[1]]
    peak_row, peak_column = np.unravel_index(np.argmax(psf), psf.shape)
    in_core = (rows - peak_row) ** 2 + (columns - peak_column) ** 2 <= radius**2
    weight = np.clip(psf, 0, None) * in_core
    return (weight * rows).sum() / weight.sum(), (weight * columns).sum() / weight.sum()


def bin_flux(index_row, index_column, flux, shape):
    """Accumulate flux at integer pixel positions."""
    image = np.bincount(index_row * shape[1] + index_column, weights=flux,
                        minlength=shape[0] * shape[1])
    return image.reshape(shape)


def phase_ramp(size, shift_row, shift_column):
    """exp(-2 pi i (k_row * shift_row + k_column * shift_column)) on an rfft2 grid."""
    k_row = np.fft.fftfreq(size)[:, None]
    k_column = np.fft.rfftfreq(size)[None, :]
    return np.exp(-2j * np.pi * (k_row * shift_row + k_column * shift_column))


def padded_psf_transform(psf, size):
    """rfft2 of the unit-sum PSF, zero-padded into a size x size frame."""
    padded = np.zeros((size, size))
    padded[:psf.shape[0], :psf.shape[1]] = psf / psf.sum()
    return np.fft.rfft2(padded)


def simulate(x, y, flux, psf, npix, sub_pixel_bins, centroid_radius):
    """Return (ideal, observed_noiseless) images of shape (npix, npix), in electrons.

    x, y are continuous detector coordinates in [0, npix): a star at x = 5.3 lies in pixel
    5, three-tenths of the way across it, so it sits 0.2 pixel short of the pixel centre
    at 5.5 (array index coordinate 4.8). The PSF is normalized to unit sum, so total flux
    is conserved away from the edges.
    """
    size = next_smooth_size(npix + max(psf.shape))  # guard band against wrap-around
    centroid_row, centroid_column = psf_centroid(psf / psf.sum(), centroid_radius)
    psf_transform = padded_psf_transform(psf, size)

    index_column, index_row = np.floor(x).astype(int), np.floor(y).astype(int)
    bin_column = np.clip(((x - index_column) * sub_pixel_bins).astype(int), 0,
                         sub_pixel_bins - 1)
    bin_row = np.clip(((y - index_row) * sub_pixel_bins).astype(int), 0,
                      sub_pixel_bins - 1)

    ideal = bin_flux(index_row, index_column, flux, (size, size))
    accumulated = np.zeros((size, size // 2 + 1), dtype=complex)
    for phase_row in range(sub_pixel_bins):
        for phase_column in range(sub_pixel_bins):
            selected = (bin_row == phase_row) & (bin_column == phase_column)
            if not selected.any():
                continue
            group = bin_flux(index_row[selected], index_column[selected], flux[selected],
                             (size, size))
            # offset of this phase bin's centre from the pixel centre
            offset_row = (phase_row + 0.5) / sub_pixel_bins - 0.5
            offset_column = (phase_column + 0.5) / sub_pixel_bins - 0.5
            accumulated += np.fft.rfft2(group) * phase_ramp(
                size, offset_row - centroid_row, offset_column - centroid_column)
    observed = np.fft.irfft2(accumulated * psf_transform, s=(size, size))
    return ideal[:npix, :npix], observed[:npix, :npix]


def convolve_smooth(field, psf, centroid_radius):
    """Convolve a full-frame field with the unit-sum PSF, recentred on its core."""
    npix = field.shape[0]
    size = next_smooth_size(npix + max(psf.shape))
    centroid_row, centroid_column = psf_centroid(psf / psf.sum(), centroid_radius)
    padded = np.zeros((size, size))
    padded[:npix, :npix] = field
    transform = (np.fft.rfft2(padded) * padded_psf_transform(psf, size)
                 * phase_ramp(size, -centroid_row, -centroid_column))
    return np.fft.irfft2(transform, s=(size, size))[:npix, :npix]


def add_noise(image, read_noise, num_reads, rng):
    """Poisson photon noise about the stack's electrons plus read noise over num_reads."""
    positive = np.clip(image, 0, None)
    photon = rng.poisson(positive) - positive
    read = rng.normal(0.0, read_noise * np.sqrt(num_reads), image.shape)
    return image + photon + read


def unresolved_component(population, isochrone_dir, band, extinction_ratio,
                         exposure_time, zeropoint, num_stars):
    """Mean image and variance image (e- and e-^2 per pixel) of the stars below minmass.

    The star list draws only stars above minmass; everything fainter is in its luminosity
    budget but never rendered. Per age bin: the unresolved-to-drawn number ratio and the
    IMF-weighted mean flux and mean squared flux below minmass, scaled by the number of
    drawn stars and spread over the radial profile. `extinction_ratio` is
    A(band)/A(reference band).
    """
    isochrones = [read_isochrone(isochrone_dir, age, feh)
                  for age, feh in zip(population["ages"], population["feh"])]
    drawn_fraction, unresolved_ratio, min_mass, _ = resolved_fractions(population,
                                                                       isochrones)
    moments = np.array([
        unresolved_flux_moments(rows["i_mass"], rows[band], min_mass[index_age],
                                population["imf"], UNRESOLVED_MASS_SAMPLES)
        for index_age, rows in enumerate(isochrones)])
    mean_flux, mean_squared_flux = moments[:, 0], moments[:, 1]

    # absolute flux 10^(-0.4 M) -> electrons at the band's distance and extinction
    electrons_per_flux = exposure_time * 10.0 ** (0.4 * (
        zeropoint - population["dmod"] - population["a_ref"] * extinction_ratio))
    weight = drawn_fraction * unresolved_ratio
    num_unresolved = num_stars * np.sum(weight)
    total = electrons_per_flux * num_stars * np.sum(weight * mean_flux)
    variance = electrons_per_flux**2 * num_stars * np.sum(weight * mean_squared_flux)

    profile = radial_profile(population)
    spatial_weight = profile / profile.sum()
    npix = population["npix"]
    print(f"  unresolved: {num_unresolved:.4g} stars below minmass, {total:.4g} e- total "
          f"({total / npix**2:.2f} e-/pix mean)")
    return total * spatial_weight, variance * spatial_weight


def simulate_band(image_config, star_list_config, band, band_config, stars, population,
                  psf, reference_exposure_time, rng):
    """Build the (ideal, observed) pair for one band; returns (ideal, observed, history).

    `stars` is read_star_list output, `psf` the band's PSF stamp, `population` the
    load_population dict of the par file that produced the star list. `history` lists
    HISTORY lines describing what went into the observed image.
    """
    npix = population["npix"]
    exposure_time = band_config.exposure_time or reference_exposure_time
    num_reads = max(exposure_time / reference_exposure_time, 1.0)
    if image_config.clip_psf_negative:
        psf = np.clip(psf, 0, None)

    magnitude = stars[band.upper()]
    flux = 10.0 ** (-0.4 * (magnitude - band_config.zeropoint)) * exposure_time
    centroid_row, centroid_column = psf_centroid(psf, image_config.psf_centroid_radius)
    print(f"  PSF {psf.shape}, core centroid (row {centroid_row:.3f}, "
          f"column {centroid_column:.3f})")
    print(f"  zeropoint {band_config.zeropoint:.3f} (VEGAMAG, 1 e-/s), "
          f"exposure {exposure_time:g} s")
    print(f"  mag {magnitude.min():.2f}-{magnitude.max():.2f} -> "
          f"{flux.min():.3g}-{flux.max():.4g} e-, total {flux.sum():.5g} e-")

    ideal, observed = simulate(stars["X"], stars["Y"], flux, psf, npix,
                               image_config.sub_pixel_bins, image_config.psf_centroid_radius)
    history = [f"zeropoint {band_config.zeropoint:.3f} VEGAMAG, exposure {exposure_time:g} s,"
               f" sub_pixel_bins {image_config.sub_pixel_bins}",
               "convolved with the PSF normalized to unit sum"]

    if image_config.include_unresolved:
        ratio = extinction_ratios([band], star_list_config.reference_band,
                                  star_list_config.extinction_law, star_list_config.r_v)[0]
        mean, variance = unresolved_component(
            population, star_list_config.isochrone_dir, band, ratio, exposure_time,
            band_config.zeropoint, len(stars))
        field = mean + rng.normal(0.0, np.sqrt(variance)) if image_config.include_sbf else mean
        observed = observed + convolve_smooth(field, psf, image_config.psf_centroid_radius)
        history.append("unresolved light added" + (" with SBF" if image_config.include_sbf
                                                    else ", smooth"))
    if band_config.sky:
        observed = observed + band_config.sky
        history.append(f"sky {band_config.sky:g} e-/pix added")
        print(f"  sky: +{band_config.sky:g} e-/pix")
    if image_config.include_noise:
        observed = add_noise(observed, image_config.read_noise, num_reads, rng)
        effective_read_noise = image_config.read_noise * np.sqrt(num_reads)
        history.append(f"Poisson + read noise {effective_read_noise:.1f} e-")
        print(f"  noise: Poisson + read {image_config.read_noise:g} e- x "
              f"sqrt({num_reads:.1f} reads) = {effective_read_noise:.1f} e-")
    print(f"  ideal   : sum {ideal.sum():.5g}  peak {ideal.max():.5g}")
    print(f"  observed: sum {observed.sum():.5g}  peak {observed.max():.5g}  "
          f"min {observed.min():.4g}")
    return ideal, observed, history
