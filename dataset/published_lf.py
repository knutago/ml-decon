"""The published M32 luminosity function and the scale that matches a simulation to it.

Library only; used by script/compare_lf.py:

    uv run python -m script.compare_lf config/<experiment>.yaml

The reference is Monachesi et al. (2011, ApJ 727, 55), Table 5, field F1: counts per bin of
dereddened F555W_0 magnitude, raw (N), completeness-corrected (N_corr), and with colour
> 0.75 (N_col). The machine-readable table is data and stays out of the repo: download it
once from PUBLISHED_TABLE_URL to the path in config. It is not fetched automatically because
the journal site refuses non-browser clients.

Design note: the comparison fits one multiplicative scale because the simulated field and
the published one differ in area and surface brightness; the scale's constancy across
magnitude ranges, not its value, says whether the LF shapes agree.
"""

from pathlib import Path

import numpy as np

PUBLISHED_TABLE_URL = ("https://iopscience.iop.org/0004-637X/727/1/55/suppdata/"
                       "apj375730t5_ascii.txt?doi=10.1088/0004-637X/727/1/55")
PUBLISHED_COLUMNS = ("mag", "N", "Ncorr", "Ncol")


def load_published_table(path):
    """Table 5 as a dict of arrays (mag, N, Ncorr, Ncol) sorted by mag, plus the bin width.

    The table prints three side-by-side blocks of (F555W_0, N, N_corr, N_col) per line;
    they are unwrapped into one list. Bin centres are rounded in the table, so the width
    comes from a linear fit of centre against index.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} does not exist; download Table 5 from "
                                f"{PUBLISHED_TABLE_URL} and save it there")
    rows = []
    for line in Path(path).read_text().splitlines():
        values = [value.strip() for value in line.strip().split("\t") if value.strip()]
        if len(values) < 4:
            continue
        try:
            float(values[0])
        except ValueError:
            continue  # header or notes line
        for start in range(0, len(values) - 3, 4):
            rows.append([float(value) for value in values[start:start + 4]])
    table = np.array(sorted(rows))
    columns = {name: table[:, index] for index, name in enumerate(PUBLISHED_COLUMNS)}
    width = np.polyfit(np.arange(len(table)), columns["mag"], 1)[0]
    return columns, width


def fit_scale(published_counts, simulated_counts, raw_counts, magnitude, min_mag, max_mag):
    """Scale matching simulated to published counts over [min_mag, max_mag].

    Returns (scale, ratio_of_totals, scatter_dex, num_bins). The scale is the Poisson-
    weighted mean of y = log10(published/simulated), weight 1/sigma_y^2 = ln(10)^2 N_raw for
    Poisson errors on the raw published counts; scatter is the weighted rms of y about it.
    """
    used = ((magnitude >= min_mag) & (magnitude <= max_mag)
            & (raw_counts > 0) & (simulated_counts > 0))
    if not used.any():
        raise ValueError(f"no bins in {min_mag}-{max_mag} with both published and "
                         f"simulated counts")
    log_ratio = np.log10(published_counts[used] / simulated_counts[used])
    weight = np.log(10) ** 2 * raw_counts[used]
    log_scale = np.sum(weight * log_ratio) / np.sum(weight)
    scatter = np.sqrt(np.sum(weight * (log_ratio - log_scale) ** 2) / np.sum(weight))
    ratio_of_totals = published_counts[used].sum() / simulated_counts[used].sum()
    return 10**log_scale, ratio_of_totals, scatter, int(used.sum())
