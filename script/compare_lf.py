"""Compare the simulated F555W luminosity function with Monachesi et al. (2011) Table 5.

    uv run python -m script.compare_lf config/<experiment>.yaml

Bins image.star_list_file onto the published bin grid, fits one multiplicative scale over
luminosity_function.fit_min_mag..fit_max_mag, prints how constant that scale is across
magnitude ranges, and writes lf_comparison.csv, lf_comparison.png and resolved_config.yaml
into luminosity_function.out_dir. The published magnitudes are dereddened (F555W_0), so the
par file's mean extinction, scaled to F555W by the configured law, is subtracted from the
simulated ones first. Per-star scatter (sigred) is not removed: the star list does not keep
each star's draw.
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset.image_sim import read_star_list
from dataset.published_lf import fit_scale, load_published_table
from dataset.sim_config import dump_simulation_config, load_simulation_config
from dataset.star_list import extinction_ratios, load_population

COMPARISON_BAND = "F555W"  # the published table's band
CONSTANCY_RANGES = [(22.4, 28.2), (23.5, 27.0), (24.0, 25.0), (25.0, 26.0), (26.0, 27.0),
                    (27.0, 27.5)]
BLOCK_BINS = 6  # bins per block in the ratio printout, ~0.5 mag


def print_constancy(published, simulated, raw, magnitude):
    print("\n=== scale vs range (constancy check) ===")
    for min_mag, max_mag in CONSTANCY_RANGES:
        scale, total, scatter, num_bins = fit_scale(published, simulated, raw, magnitude,
                                                    min_mag, max_mag)
        print(f"  {min_mag:5.2f}-{max_mag:5.2f}  n={num_bins:2d}  "
              f"logmean={scale:.3e} (1/{1 / scale:6.1f})  "
              f"totals={total:.3e} (1/{1 / total:6.1f})  scatter={scatter:.2f} dex")


def print_block_ratios(published, simulated, edges):
    print("\n=== ratio Ncorr/Nsim in ~0.5 mag blocks ===")
    for start in range(0, len(published), BLOCK_BINS):
        stop = min(start + BLOCK_BINS, len(published))
        published_sum, simulated_sum = published[start:stop].sum(), simulated[start:stop].sum()
        ratio = published_sum / simulated_sum if simulated_sum > 0 else np.nan
        print(f"  {edges[start]:.2f}-{edges[stop]:.2f}  Npub={published_sum:9.1f}  "
              f"Nsim={simulated_sum:8.0f}  ratio={ratio:.5f}")


def plot_comparison(table, simulated, width, scale, scatter, settings, path):
    magnitude, raw, published = table["mag"], table["N"], table["Ncorr"]
    figure, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.06))
    top = axes[0]
    top.step(magnitude, simulated * scale, where="mid", color="C0", lw=1.8,
             label=f"simulation $\\times$ {scale:.2e}  (1/{1 / scale:.0f})")
    top.errorbar(magnitude, published, yerr=published / np.sqrt(np.maximum(raw, 1)),
                 fmt="o", ms=3.5, color="C3", label="Monachesi+2011 T5 $N_{\\rm corr}$")
    top.plot(magnitude, raw, ".", ms=3, color="0.55", label="Monachesi+2011 T5 raw $N$")
    top.axvspan(settings.fit_min_mag, settings.fit_max_mag, color="k", alpha=0.06, zorder=0)
    top.set_yscale("log")
    top.set_ylim(0.5, 1e4)
    top.set_ylabel(f"stars per {width:.4f} mag bin")
    top.legend(fontsize=9, loc="upper left")
    top.grid(alpha=0.25)
    top.set_title("M32 field F1 luminosity function: simulation vs. published", fontsize=11)

    bottom = axes[1]
    bottom.plot(magnitude, np.where(simulated > 0, published / np.maximum(simulated, 1),
                                    np.nan), "o-", ms=3.5, color="C3", lw=1)
    bottom.axhline(scale, color="C0", lw=1.8, label=f"scale = {scale:.2e} (1/{1 / scale:.0f})")
    bottom.fill_between([settings.fit_min_mag, settings.fit_max_mag], scale * 10**-scatter,
                        scale * 10**scatter, color="C0", alpha=0.15,
                        label=f"$\\pm${scatter:.2f} dex scatter")
    bottom.axvspan(settings.fit_min_mag, settings.fit_max_mag, color="k", alpha=0.06,
                   zorder=0)
    bottom.set_yscale("log")
    bottom.set_xlabel("dereddened $F555W_0$")
    bottom.set_ylabel("$N_{\\rm corr}$ / $N_{\\rm sim}$")
    bottom.legend(fontsize=9)
    bottom.grid(alpha=0.25)
    bottom.set_xlim(magnitude[0] - 0.15, magnitude[-1] + 0.15)
    figure.savefig(path, dpi=150, bbox_inches="tight")


def main():
    config = load_simulation_config(sys.argv[1])
    settings = config.luminosity_function
    out_dir = Path(settings.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table, width = load_published_table(settings.published_table)
    magnitude, raw, published = table["mag"], table["N"], table["Ncorr"]
    edges = np.append(magnitude - width / 2, magnitude[-1] + width / 2)
    print(f"published: {len(magnitude)} bins, {magnitude[0]:.2f}-{magnitude[-1]:.2f}, "
          f"width {width:.4f} mag, sum(N)={raw.sum():.0f} sum(Ncorr)={published.sum():.0f}")

    population = load_population(config.star_list.par_file)
    extinction = population["a_ref"] * extinction_ratios(
        [COMPARISON_BAND.lower()], config.star_list.reference_band.lower(),
        config.star_list.extinction_law, config.star_list.r_v)[0]
    simulated_magnitude = (read_star_list(config.image.star_list_file)[COMPARISON_BAND]
                           - extinction)
    print(f"simulation: {len(simulated_magnitude)} stars, {COMPARISON_BAND}_0 "
          f"{simulated_magnitude.min():.2f}-{simulated_magnitude.max():.2f} "
          f"(A_{COMPARISON_BAND} = {extinction:.3f} removed)")
    simulated = np.histogram(simulated_magnitude, bins=edges)[0].astype(float)

    scale, total, scatter, num_bins = fit_scale(published, simulated, raw, magnitude,
                                                settings.fit_min_mag, settings.fit_max_mag)
    print(f"\n=== scale over {settings.fit_min_mag}-{settings.fit_max_mag} "
          f"({num_bins} bins) ===")
    print(f"  log-mean   : {scale:.4e}   (1/{1 / scale:.1f})")
    print(f"  total ratio: {total:.4e}   (1/{1 / total:.1f})")
    print(f"  scatter    : {scatter:.2f} dex")
    print_constancy(published, simulated, raw, magnitude)
    print_block_ratios(published, simulated, edges)

    with open(out_dir / "lf_comparison.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mag", "N", "Ncorr", "Ncol", "Nsim", "Nsim_scaled", "ratio"])
        for index_bin in range(len(magnitude)):
            ratio = (published[index_bin] / simulated[index_bin] if simulated[index_bin]
                     else np.nan)
            writer.writerow([f"{value:.4f}" for value in (
                magnitude[index_bin], raw[index_bin], published[index_bin],
                table["Ncol"][index_bin], simulated[index_bin],
                simulated[index_bin] * scale, ratio)])
    plot_comparison(table, simulated, width, scale, scatter, settings,
                    out_dir / "lf_comparison.png")
    dump_simulation_config(config, out_dir / "resolved_config.yaml")
    print(f"\nwrote lf_comparison.csv, lf_comparison.png, resolved_config.yaml to {out_dir}")


if __name__ == "__main__":
    main()
