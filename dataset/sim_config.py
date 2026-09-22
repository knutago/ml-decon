"""Config schema for the simulated-image chain: star list -> ideal/observed FITS pair.

Library only. The YAML it describes drives

    uv run python -m script.make_star_list  config/<experiment>.yaml
    uv run python -m script.make_sim_images config/<experiment>.yaml
    uv run python -m script.compare_lf      config/<experiment>.yaml

This is deliberately separate from core/config.py. The shared schema describes only
`seed` + `data`, and the simulation sits upstream of it: the FITS pair it writes is what a
`data.observed_fits` / `data.ideal_fits` entry later points at. Widening the shared schema
for one upstream generator would be a group decision, so it gets its own YAML with the same
rules: defaults live here, unknown keys are a hard error, and every script that writes
outputs dumps the resolved config next to them.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class StarListConfig:
    # mkcmd-style IDL parameter file: population (ages, SFH, [Fe/H], IMF), distance,
    # surface brightness, detector geometry and the radial density profile.
    par_file: str
    # Directory of PARSEC CMD 3.x output files (any .dat/.txt/.csv/.iso), which together
    # form one (log age, [M/H]) grid. Machine-specific, like every data path.
    isochrone_dir: str
    out_dir: str
    bands: list[str]  # output columns, e.g. [f435w, f555w]; must exist in the isochrones
    reference_band: str  # band of the par file's sbk, a_k and sigred
    extinction_law: str  # ccm (Cardelli, Clayton & Mathis 1989) | power (A ~ lambda^-1.7)
    r_v: float = 3.1  # only used by the ccm law


@dataclass
class BandConfig:
    psf_fits: str  # empirical 2-d PSF stamp; normalized to unit sum before use
    reference_fits: str  # real stacked image: supplies EXPTIME and the output header
    zeropoint: float  # VEGAMAG for 1 e-/s
    sky: float = 0.0  # sky pedestal added to the observed image, e-/pix
    exposure_time: float | None = None  # seconds; None means EXPTIME of reference_fits


@dataclass
class ImageConfig:
    star_list_file: str  # X, Y and one magnitude column per band (make_star_list output)
    out_dir: str
    bands: dict[str, BandConfig]  # keyed by lower-case band name, e.g. f555w
    sub_pixel_bins: int = 8  # per axis; placement accuracy is 1/(2*sub_pixel_bins) pixel
    psf_centroid_radius: int = 4  # pixels; radius of the PSF core used for its centroid
    clip_psf_negative: bool = False  # zero negative PSF pixels before normalizing
    include_unresolved: bool = True  # add the light of stars below the par file's minmass
    include_sbf: bool = True  # give that light its surface-brightness fluctuations
    include_noise: bool = True  # Poisson photon noise plus read noise
    read_noise: float = 4.7  # e- per read; ACS/HRC


@dataclass
class LuminosityFunctionConfig:
    # Local copy of Monachesi et al. (2011) Table 5; downloaded to this path if absent.
    published_table: str
    out_dir: str
    fit_min_mag: float = 24.0  # F555W range over which the sim/published scale is fit
    fit_max_mag: float = 27.0


@dataclass
class SimulationConfig:
    seed: int
    star_list: StarListConfig
    image: ImageConfig
    luminosity_function: LuminosityFunctionConfig


def _reject_unknown_keys(cls, values):
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")


def _build(cls, values):
    _reject_unknown_keys(cls, values)
    return cls(**values)


def load_simulation_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    _reject_unknown_keys(SimulationConfig, raw)
    image_values = dict(raw["image"])
    image_values["bands"] = {
        band.lower(): _build(BandConfig, band_values)
        for band, band_values in image_values.get("bands", {}).items()
    }
    return SimulationConfig(
        seed=raw["seed"],
        star_list=_build(StarListConfig, raw["star_list"]),
        image=_build(ImageConfig, image_values),
        luminosity_function=_build(LuminosityFunctionConfig, raw["luminosity_function"]),
    )


def dump_simulation_config(config, path):
    Path(path).write_text(yaml.safe_dump(asdict(config), sort_keys=False))
