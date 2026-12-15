"""Render the configured star list into ideal and observed FITS images, one pair per band.

    uv run python -m script.make_sim_images config/<experiment>.yaml

Writes into image.out_dir: <band>_ideal.fits (point sources, no PSF: the deconvolution
target), <band>_observed.fits (PSF + unresolved light + sky + noise: the deconvolution
input), both float32 in electrons with the reference image's header plus HISTORY, and
resolved_config.yaml. One random generator, seeded from the config's top-level seed,
serves all bands in order, so the bands' noise realizations are independent.
"""

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from core.runtime import set_seed
from dataset.image_sim import read_star_list, simulate_band
from dataset.sim_config import dump_simulation_config, load_simulation_config
from dataset.star_list import load_population


def main():
    config = load_simulation_config(sys.argv[1])
    set_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    out_dir = Path(config.image.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stars = read_star_list(config.image.star_list_file)
    population = load_population(config.star_list.par_file)
    print(f"{len(stars)} stars from {config.image.star_list_file}")

    for band, band_config in config.image.bands.items():
        print(f"\n=== {band.upper()} ===")
        psf = fits.getdata(band_config.psf_fits).astype(float)
        reference_header = fits.getheader(band_config.reference_fits)
        ideal, observed, history = simulate_band(
            config.image, config.star_list, band, band_config, stars, population, psf,
            float(reference_header["EXPTIME"]), rng)
        reference = fits.getdata(band_config.reference_fits)
        print(f"  real {Path(band_config.reference_fits).name}: sum {np.nansum(reference):.5g}"
              f"  peak {np.nanmax(reference):.5g}")

        for kind, image, lines in [("ideal", ideal, history[:1]),
                                   ("observed", observed, history)]:
            header = reference_header.copy()
            header["HISTORY"] = f"Simulated {kind} from {Path(config.image.star_list_file).name}"
            for line in lines:
                header["HISTORY"] = line
            path = out_dir / f"{band}_{kind}.fits"
            fits.writeto(path, image.astype(np.float32), header, overwrite=True)
            print(f"  wrote {path.name}")

    dump_simulation_config(config, out_dir / "resolved_config.yaml")
    print(f"\nwrote resolved_config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
