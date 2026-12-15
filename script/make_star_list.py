"""Draw the simulated star list for an experiment and write its luminosity function.

    uv run python -m script.make_star_list config/<experiment>.yaml

Writes into star_list.out_dir: stars.dat (X, Y, one magnitude column per band),
luminosity_function.dat (reference-band counts in 0.5-mag bins) and resolved_config.yaml.
Seeded from the config's top-level seed. Point image.star_list_file at stars.dat to render
it with script/make_sim_images.py.
"""

import sys
from pathlib import Path

import numpy as np

from core.runtime import set_seed
from dataset.sim_config import dump_simulation_config, load_simulation_config
from dataset.star_list import generate_star_list, load_population, luminosity_function


def main():
    config = load_simulation_config(sys.argv[1])
    settings = config.star_list
    set_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    out_dir = Path(settings.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    population = load_population(settings.par_file)
    reference_magnitudes = generate_star_list(
        population, settings.isochrone_dir, [band.lower() for band in settings.bands],
        settings.reference_band.lower(), settings.extinction_law, settings.r_v, rng,
        out_dir / "stars.dat")

    bin_centres, counts = luminosity_function(reference_magnitudes)
    with open(out_dir / "luminosity_function.dat", "w") as handle:
        handle.write(f"{settings.reference_band.upper():>6}{'N':>8}\n")
        for centre, count in zip(bin_centres, counts):
            handle.write(f"{centre:6.1f}{count:8d}\n")
    dump_simulation_config(config, out_dir / "resolved_config.yaml")
    print(f"wrote stars.dat, luminosity_function.dat, resolved_config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
