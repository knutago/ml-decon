"""Side-by-side cutouts of the simulated ideal and observed images and the real data.

    uv run python -m script.show_sim config/<experiment>.yaml [x0 y0 size]

One row per configured band: ideal (log scale on its own range), simulated observed and
real image (common log scale). The 5th percentile is subtracted from observed and real so
their sky pedestals match. The cutout defaults to 256 x 256 pixels at (900, 900). Writes
sim_images.png into image.out_dir, which already holds the run's resolved_config.yaml.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from dataset.sim_config import load_simulation_config

DEFAULT_CUTOUT = (900, 900, 256)  # x0, y0, size in pixels
SKY_PERCENTILE = 5
DISPLAY_PERCENTILE = 99.8
DISPLAY_RANGE = 300  # vmax / vmin of the observed and real panels


def cutout(path, x0, y0, size):
    return fits.getdata(path)[y0:y0 + size, x0:x0 + size].astype(float)


def main():
    config = load_simulation_config(sys.argv[1])
    x0, y0, size = DEFAULT_CUTOUT
    if len(sys.argv) > 2:
        x0, y0, size = (int(value) for value in sys.argv[2:5])
    out_dir = Path(config.image.out_dir)
    bands = config.image.bands

    figure, axes = plt.subplots(len(bands), 3, figsize=(13.5, 4.6 * len(bands)),
                                squeeze=False)
    for row, (band, band_config) in enumerate(bands.items()):
        ideal = cutout(out_dir / f"{band}_ideal.fits", x0, y0, size)
        observed = cutout(out_dir / f"{band}_observed.fits", x0, y0, size)
        real = cutout(band_config.reference_fits, x0, y0, size)
        observed = observed - np.percentile(observed, SKY_PERCENTILE)
        real = real - np.percentile(real, SKY_PERCENTILE)
        vmax = np.percentile(np.concatenate([observed.ravel(), real.ravel()]),
                             DISPLAY_PERCENTILE)
        panels = [
            (ideal, f"{band.upper()} ideal (point sources)",
             LogNorm(vmin=max(ideal[ideal > 0].min(), 1), vmax=ideal.max())),
            (observed, f"{band.upper()} observed: PSF + unresolved + sky + noise",
             LogNorm(vmin=max(vmax / DISPLAY_RANGE, 1), vmax=vmax)),
            (real, f"{band.upper()} real data",
             LogNorm(vmin=max(vmax / DISPLAY_RANGE, 1), vmax=vmax)),
        ]
        for column, (image, title, norm) in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(np.clip(image, 1e-3, None), origin="lower", cmap="magma", norm=norm)
            axis.set_title(title, fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle(f"{size}x{size} pixel cutout at ({x0},{y0}); sky pedestal removed, "
                    f"common log scale per band", fontsize=12)
    figure.tight_layout()
    path = out_dir / "sim_images.png"
    figure.savefig(path, dpi=140, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    main()
