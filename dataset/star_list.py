"""Draw a Monte Carlo star list (X, Y, one magnitude per band) for a resolved population.

Library only; run through

    uv run python -m script.make_star_list config/<experiment>.yaml

Ported from nbt/mkcmd.py of the IDL-translation library (itself a translation of
mkcmd.pro). Stars are drawn one at a time by rejection sampling: an age bin weighted by the
star-formation history, an initial mass from a power-law IMF above that bin's `minmass`,
and a pixel weighted by the radial density profile. Drawing stops when the drawn stars,
plus the IMF-integrated light of the undrawn stars below `minmass`, reach the total
reference-band luminosity implied by the surface-brightness profile (or at `maxstar`).

Design notes:

  * The population stays in the existing mkcmd par-file format so existing experiments run
    unchanged. The settings the YAML owns (bands, reference band, extinction law) are
    refused in the par file, so each is set in exactly one place.
  * Par files are IDL syntax, translated line by line and executed in a small namespace,
    and the radial profile is an expression line (`nr = f(r, a)`). A par file is therefore
    code: only run ones you trust.
  * Light below `minmass` is integrated over the tabulated isochrone photometry, IMF-
    weighted. An earlier version extrapolated a straight-line fit of magnitude vs. mass
    from the three lowest-mass isochrone points; for the 13 Gyr grid that predicts
    M_F555W = -29.6 at 0.9 M_sun against a true +3.7, so the unresolved light swamped the
    luminosity budget and the run stopped far short of the right star count.
  * Extinction is the par file's reference-band `a_k` (plus Gaussian scatter `sigred`)
    scaled to each band by the chosen law.
"""

import re

import numpy as np

from dataset.isochrone import read_isochrone

LOWEST_STELLAR_MASS = 0.1  # M_sun; lower limit of the IMF integrals
UNRESOLVED_MASS_SAMPLES = 101  # mass grid for the light below minmass; image_sim uses it too
LUMINOSITY_FUNCTION_BIN = 0.5  # mag
LUMINOSITY_FUNCTION_MAX = 50.0  # mag; brighter-than limit of the tabulated LF

# Effective wavelengths (micron) of the HST/ACS bands, used only to scale the reference-
# band extinction to the other bands. The CCM law is defined down to 0.303 micron, so the
# HRC UV filters need the power law.
BAND_WAVELENGTH_MICRON = {
    "f435w": 0.4318, "f475w": 0.4746, "f502n": 0.5023, "f550m": 0.5581,
    "f555w": 0.5361, "f606w": 0.5921, "f625w": 0.6311, "f658n": 0.6584,
    "f660n": 0.6599, "f775w": 0.7693, "f814w": 0.8057, "f850lp": 0.9033,
    "f892n": 0.8915,
    "f220w": 0.2255, "f250w": 0.2716, "f330w": 0.3363, "f344n": 0.3434,
}

# Par-file variables the YAML now owns, refused so each setting lives in one place.
CONFIG_OWNED_PAR_VARIABLES = {"bands", "isoc", "refband", "extlaw", "r_v", "a_band",
                              "lf_band"}
# Par-file luminosity-function paths: ignored, the LF is always written to out_dir.
IGNORED_PAR_VARIABLES = {"k_lf", "lf_file"}

# Names an mkcmd par file may call while assigning its variables.
PAR_FILE_FUNCTIONS = {
    "np": np,
    "dblarr": lambda n: np.zeros(int(n)),
    "fltarr": lambda n: np.zeros(int(n), dtype=np.float32),
    "intarr": lambda n: np.zeros(int(n), dtype=int),
    "lonarr": lambda n: np.zeros(int(n), dtype=np.int64),
    "dindgen": lambda n: np.arange(float(n)),
    "findgen": lambda n: np.arange(float(n)),
    "n_elements": lambda value: 1 if np.isscalar(value) else len(np.atleast_1d(value)),
    "alog": np.log,
    "alog10": np.log10,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "total": np.sum,
    "max": np.max,
    "min": np.min,
    "replicate": lambda value, n: np.full(int(n), value),
}

# Names the radial-profile expression may use besides r and a.
PROFILE_FUNCTIONS = {"np": np, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
                     "log": np.log, "log10": np.log10}


def translate_idl_line(line):
    """IDL -> Python for one assignment: `(*)` -> `[:]`, `^` -> `**`, '...' -> "..."."""
    line = re.sub(r"\(\s*\*\s*\)", "[:]", line)
    line = line.replace("^", "**")
    return re.sub(r"'([^']*)'", r'"\1"', line)


def clean_par_line(raw_line):
    """Strip an IDL `;` comment (outside double quotes) and translate; None if empty."""
    line = raw_line.strip()
    if not line or line.startswith(";"):
        return None
    inside_string = False
    for index_char, char in enumerate(line):
        if char == '"':
            inside_string = not inside_string
        if char == ";" and not inside_string:
            line = line[:index_char].strip()
            break
    return translate_idl_line(line) if line else None


def parse_par_file(path):
    """Parse an mkcmd par file into (variables, profile_line).

    The format is positional, as in mkcmd.pro: the first non-comment line is a title and is
    skipped; assignments follow up to and including the line that sets `npix`; the next
    line is the radial profile expression; the rest are assignments. Variable names are
    returned lower-cased (IDL is case-insensitive) and bare lists become float arrays.
    """
    cleaned = [line for line in map(clean_par_line, open(path).read().splitlines())
               if line is not None]
    index_npix = next(i for i, line in enumerate(cleaned) if "npix" in line.lower())
    assignments = cleaned[1:index_npix + 1] + cleaned[index_npix + 2:]
    profile_line = cleaned[index_npix + 1]

    namespace = dict(PAR_FILE_FUNCTIONS)
    for line in assignments:
        exec(line, namespace)

    variables = {}
    for name, value in namespace.items():
        if name in PAR_FILE_FUNCTIONS or name == "__builtins__":
            continue
        if isinstance(value, list):
            value = np.array(value, dtype=float)
        variables[name.lower()] = value
    return variables, profile_line


def load_population(par_file):
    """Population and field parameters from a par file, per-age values broadcast.

    Returns a dict with per-age-bin arrays `ages` (Gyr), `sfh` (relative weight), `feh`
    (dex), `minmass` (M_sun, lowest mass drawn as a star), and scalars `sbk` (central
    surface brightness, reference band, mag/arcsec^2), `imf` (power-law slope; 2.35 is
    Salpeter), `dmod` (mag), `a_ref` (reference-band extinction, mag), `sigred` (its
    Gaussian scatter, mag), `a` (profile scale length, arcsec), `rmid` (field offset from
    the galaxy centre, arcsec), `fov` (field side, arcsec), `npix`, `max_stars`, and the
    radial profile expression `profile_line`.
    """
    variables, profile_line = parse_par_file(par_file)
    owned = CONFIG_OWNED_PAR_VARIABLES & set(variables)
    if owned:
        raise ValueError(f"{par_file} sets {sorted(owned)}; set these in the YAML config")
    ignored = IGNORED_PAR_VARIABLES & set(variables)
    if ignored:
        print(f"ignoring {sorted(ignored)} in {par_file}: the LF is written to out_dir")

    ages = np.atleast_1d(variables["ages"]).astype(float)

    def per_age(name):
        values = np.atleast_1d(variables[name]).astype(float)
        return np.full(len(ages), values[0]) if values.size == 1 else values

    return {
        "ages": ages,
        "sfh": per_age("sfh"),
        "feh": per_age("feh"),
        "minmass": per_age("minmass"),
        "sbk": float(variables.get("sbk", variables.get("sb"))),
        "imf": float(variables["imf"]),
        "dmod": float(variables["dmod"]),
        "a_ref": float(variables.get("a_k", variables.get("a_ref"))),
        "sigred": float(variables.get("sigred", 0.0)),
        "a": float(variables["a"]),
        "rmid": float(variables["rmid"]),
        "fov": float(variables["fov"]),
        "npix": int(variables["npix"]),
        "max_stars": int(variables.get("maxstar", 1e6)),
        "profile_line": profile_line,
    }


def radial_profile(population):
    """Relative stellar surface density `nr` on the (npix, npix) detector grid.

    The galaxy centre sits `rmid` arcsec to the left of the field centre (x decreasing);
    r is in arcsec, floored at one pixel so a centred profile stays finite.
    """
    npix, fov = population["npix"], population["fov"]
    rows, columns = np.mgrid[0:npix, 0:npix]
    centre_x = npix / 2.0 - population["rmid"] * npix / fov
    centre_y = npix / 2.0
    radius = np.maximum(np.hypot(columns - centre_x, rows - centre_y) * fov / npix,
                        fov / npix)
    namespace = dict(PROFILE_FUNCTIONS, r=radius, a=population["a"])
    exec(population["profile_line"], namespace)
    return np.broadcast_to(namespace["nr"], radius.shape).astype(float)


def ccm_extinction(wavelength_micron, r_v):
    """A(lambda)/A(V), Cardelli, Clayton & Mathis (1989, ApJ 345, 245), eqs. 2 and 3.

    x = 1/lambda in micron^-1; valid for 0.3 <= x <= 3.3 (infrared and optical/NIR).
    """
    x = 1.0 / wavelength_micron
    if x < 0.3 or x > 3.3:
        raise ValueError(f"CCM law undefined at {wavelength_micron} micron (x = {x:.3f}); "
                         f"use extinction_law: power")
    if x < 1.1:
        a_coefficient = 0.574 * x**1.61
        b_coefficient = -0.527 * x**1.61
    else:
        y = x - 1.82
        a_coefficient = (1.0 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3
                         + 0.72085 * y**4 + 0.01979 * y**5 - 0.77530 * y**6
                         + 0.32999 * y**7)
        b_coefficient = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3
                         - 5.38434 * y**4 - 0.62251 * y**5 + 5.30260 * y**6
                         - 2.09002 * y**7)
    return a_coefficient + b_coefficient / r_v


def extinction_ratios(bands, reference_band, law, r_v=3.1):
    """A(band)/A(reference_band) for each band.

    `power` is the original mkcmd.pro scaling, A ~ lambda^-1.7, defensible only in the
    infrared; `ccm` uses Cardelli, Clayton & Mathis (1989).
    """
    missing = sorted({*bands, reference_band} - set(BAND_WAVELENGTH_MICRON))
    if missing:
        raise ValueError(f"no effective wavelength for {missing}; add to "
                         f"BAND_WAVELENGTH_MICRON")
    reference_wavelength = BAND_WAVELENGTH_MICRON[reference_band]
    if law == "power":
        return [(BAND_WAVELENGTH_MICRON[band] / reference_wavelength) ** -1.7
                for band in bands]
    if law == "ccm":
        reference = ccm_extinction(reference_wavelength, r_v)
        return [ccm_extinction(BAND_WAVELENGTH_MICRON[band], r_v) / reference
                for band in bands]
    raise ValueError(f"unknown extinction law {law!r}; expected ccm or power")


def imf_count(mass_low, mass_high, imf):
    """Integral of the IMF m^-imf dm from mass_low to mass_high, unnormalized."""
    return (mass_high ** (1.0 - imf) - mass_low ** (1.0 - imf)) / (1.0 - imf)


def unresolved_flux_moments(initial_mass, magnitude, min_mass, imf, num_samples):
    """IMF-weighted mean flux and mean squared flux of one star between 0.1 M_sun and min_mass.

    Flux is 10^(-0.4 m) for the isochrone magnitude m (absolute, no extinction). Below
    the isochrone's lowest tabulated mass np.interp clamps, the best estimate available.
    """
    if min_mass <= LOWEST_STELLAR_MASS:
        return 0.0, 0.0
    mass = np.linspace(LOWEST_STELLAR_MASS, min_mass, num_samples)
    weight = mass ** -imf
    flux = 10.0 ** (-0.4 * np.interp(mass, initial_mass, magnitude))
    normalization = np.trapezoid(weight, mass)
    return (np.trapezoid(flux * weight, mass) / normalization,
            np.trapezoid(flux**2 * weight, mass) / normalization)


def resolved_fractions(population, isochrones):
    """Per-age-bin fraction of drawn stars, and unresolved-to-resolved number ratio.

    The drawn-star fraction is the SFH weight times the IMF number between minmass and
    the isochrone's maximum mass, normalized over age bins. `isochrones` is the per-age
    list returned by read_isochrone.
    """
    imf = population["imf"]
    max_mass = np.array([rows["i_mass"].max() for rows in isochrones])
    min_mass = np.maximum(population["minmass"],
                          [rows["i_mass"].min() for rows in isochrones])
    resolved_count = imf_count(min_mass, max_mass, imf)
    unresolved_ratio = imf_count(LOWEST_STELLAR_MASS, min_mass, imf) / resolved_count
    sfh = population["sfh"] / population["sfh"].sum()
    drawn_fraction = resolved_count * sfh / np.sum(resolved_count * sfh)
    return drawn_fraction, unresolved_ratio, min_mass, max_mass


def draw_age_bin(rng, drawn_fraction):
    while True:
        index_age = int(rng.random() * len(drawn_fraction))
        if rng.random() < drawn_fraction[index_age]:
            return index_age


def draw_mass(rng, min_mass, max_mass, imf):
    """Rejection-sample m^-imf on [min_mass, max_mass] (the IMF peaks at min_mass)."""
    while True:
        mass = rng.random() * (max_mass - min_mass) + min_mass
        if rng.random() < (mass / min_mass) ** -imf:
            return mass


def draw_pixel(rng, profile_flat, profile_max):
    while True:
        index_pixel = int(rng.random() * profile_flat.size)
        if rng.random() < profile_flat[index_pixel] / profile_max:
            return index_pixel


def generate_star_list(population, isochrone_dir, bands, reference_band, extinction_law,
                       r_v, rng, star_list_path):
    """Draw stars and write them to `star_list_path`; return reference-band magnitudes.

    The file has a header `X Y <BAND>...` and one row per star: continuous detector
    coordinates in [0, npix) (a star at x = 5.3 lies in pixel 5) and apparent magnitudes
    including distance and extinction. Returned magnitudes are apparent, reference band.
    """
    npix = population["npix"]
    ratios = extinction_ratios(bands, reference_band, extinction_law, r_v)
    print(f"extinction A/A_{reference_band}: "
          + ", ".join(f"{band}={ratio:.3f}" for band, ratio in zip(bands, ratios)))

    profile = radial_profile(population)
    pixel_luminosity = (10.0 ** (-0.4 * (population["sbk"] - population["dmod"]
                                         - population["a_ref"]))
                        * (population["fov"] / npix) ** 2)
    total_luminosity = np.sum(profile * pixel_luminosity)
    print(f"total luminosity to model: {total_luminosity:.4g}")

    isochrones = [read_isochrone(isochrone_dir, age, feh)
                  for age, feh in zip(population["ages"], population["feh"])]
    for band in {*bands, reference_band}:
        if band not in isochrones[0].dtype.names:
            raise KeyError(f"isochrones have no {band!r} column; available: "
                           f"{sorted(isochrones[0].dtype.names)}")
    drawn_fraction, unresolved_ratio, min_mass, max_mass = resolved_fractions(
        population, isochrones)
    unresolved_luminosity = np.array([
        unresolved_flux_moments(rows["i_mass"], rows[reference_band], min_mass[index_age],
                                population["imf"], UNRESOLVED_MASS_SAMPLES)[0]
        * unresolved_ratio[index_age]
        for index_age, rows in enumerate(isochrones)])

    profile_flat = profile.ravel()
    profile_max = profile_flat.max()
    reference_magnitudes = []
    luminosity = 0.0
    next_report = 0.1
    with open(star_list_path, "w") as handle:
        handle.write(f"{'X':>10}{'Y':>10}" + "".join(f"{b.upper():>10}" for b in bands)
                     + "\n")
        while luminosity < total_luminosity:
            index_age = draw_age_bin(rng, drawn_fraction)
            mass = draw_mass(rng, min_mass[index_age], max_mass[index_age],
                             population["imf"])
            index_pixel = draw_pixel(rng, profile_flat, profile_max)
            rows = isochrones[index_age]
            absolute = [float(np.interp(mass, rows["i_mass"], rows[band])) for band in bands]
            absolute_reference = float(np.interp(mass, rows["i_mass"], rows[reference_band]))
            luminosity += 10.0 ** (-0.4 * absolute_reference) + unresolved_luminosity[index_age]

            extinction = population["a_ref"] + rng.normal() * population["sigred"]
            apparent = [magnitude + extinction * ratio + population["dmod"]
                        for magnitude, ratio in zip(absolute, ratios)]
            x = index_pixel % npix + rng.random()
            y = index_pixel // npix + rng.random()
            handle.write(f"{x:10.3f}{y:10.3f}"
                         + "".join(f"{magnitude:10.4f}" for magnitude in apparent) + "\n")
            reference_magnitudes.append(absolute_reference + extinction + population["dmod"])

            if luminosity / total_luminosity >= next_report:
                print(f"  {next_report:4.0%} of total luminosity with "
                      f"{len(reference_magnitudes)} stars")
                next_report += 0.1
            if len(reference_magnitudes) >= population["max_stars"]:
                print("  maximum number of stars reached before the luminosity was modelled")
                break

    print(f"{len(reference_magnitudes)} stars written to {star_list_path}")
    return np.array(reference_magnitudes)


def luminosity_function(magnitudes):
    """Counts in 0.5-mag bins centred on multiples of 0.5, trimmed to the occupied range.

    Returns (bin_centres, counts). Magnitudes beyond LUMINOSITY_FUNCTION_MAX are dropped.
    """
    num_bins = int(LUMINOSITY_FUNCTION_MAX / LUMINOSITY_FUNCTION_BIN) + 1
    index_bin = np.round(np.asarray(magnitudes) / LUMINOSITY_FUNCTION_BIN).astype(int)
    index_bin = index_bin[(index_bin >= 0) & (index_bin < num_bins)]
    counts = np.bincount(index_bin, minlength=num_bins)
    occupied = np.flatnonzero(counts)
    keep = slice(occupied[0], occupied[-1] + 1) if occupied.size else slice(0, 0)
    return (np.arange(num_bins) * LUMINOSITY_FUNCTION_BIN)[keep], counts[keep]
