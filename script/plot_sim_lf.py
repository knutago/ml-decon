"""Print and plot the luminosity function of the configured star list, every band.

    uv run python -m script.plot_sim_lf config/<experiment>.yaml

Prints a 0.25-mag table for the first band and writes sim_lf.png (differential counts in
0.1-mag bins and cumulative counts) into luminosity_function.out_dir, with
resolved_config.yaml. A quick look at the input population; no fit.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset.image_sim import read_star_list
from dataset.sim_config import dump_simulation_config, load_simulation_config

TABLE_BIN = 0.25  # mag
TABLE_RANGE = (22.0, 33.0)
PLOT_BIN = 0.1  # mag


def print_table(magnitude, band):
    print(f"\n=== {band} LF, {TABLE_BIN} mag bins, {TABLE_RANGE[0]}-{TABLE_RANGE[1]} ===")
    print("  mag     N     cumN    log10(N)")
    edges = np.arange(TABLE_RANGE[0], TABLE_RANGE[1] + 1e-3, TABLE_BIN)
    counts, _ = np.histogram(magnitude, bins=edges)
    for index_bin, count in enumerate(counts):
        log_count = np.log10(count) if count else float("nan")
        print(f"  {edges[index_bin] + TABLE_BIN / 2:5.2f} {count:6d} "
              f"{counts[:index_bin + 1].sum():7d}    {log_count:.2f}")
    print(f"  >{TABLE_RANGE[1]:.2f} {(magnitude > TABLE_RANGE[1]).sum():6d} "
          f"{len(magnitude):7d}")


def main():
    config = load_simulation_config(sys.argv[1])
    out_dir = Path(config.luminosity_function.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stars = read_star_list(config.image.star_list_file)
    bands = [name for name in stars.dtype.names if name not in ("X", "Y")]
    for band in bands:
        print(f"{band}: {stars[band].min():.3f}-{stars[band].max():.3f}")
    print_table(stars[bands[0]], bands[0])

    all_magnitudes = np.concatenate([stars[band] for band in bands])
    low = np.floor(all_magnitudes.min() * 2) / 2 - 0.5
    high = np.ceil(all_magnitudes.max() * 2) / 2 + 0.5
    edges = np.arange(low, high + 1e-9, PLOT_BIN)
    centres = edges[:-1] + PLOT_BIN / 2

    figure, (differential, cumulative) = plt.subplots(1, 2, figsize=(12, 4.8))
    for index_band, band in enumerate(bands):
        counts, _ = np.histogram(stars[band], bins=edges)
        differential.step(centres, counts, where="mid", color=f"C{index_band}", lw=1.6,
                          label=band)
        cumulative.plot(np.sort(stars[band]), np.arange(1, len(stars) + 1),
                        color=f"C{index_band}", lw=1.6, label=band)
    differential.set_yscale("log")
    differential.set_xlabel("magnitude")
    differential.set_ylabel(f"stars per {PLOT_BIN} mag bin")
    differential.set_title(f"Simulated LF  ({len(stars)} stars)", fontsize=11)
    cumulative.set_yscale("log")
    cumulative.set_xlim(low, high)
    cumulative.set_xlabel("magnitude")
    cumulative.set_ylabel("cumulative N brighter than m")
    cumulative.set_title("Cumulative counts", fontsize=11)
    for axis in (differential, cumulative):
        axis.legend(loc="upper left")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(out_dir / "sim_lf.png", dpi=150, bbox_inches="tight")
    dump_simulation_config(config, out_dir / "resolved_config.yaml")
    print(f"\nwrote sim_lf.png and resolved_config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
