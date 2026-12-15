"""Read PARSEC/COLIBRI isochrones from CMD 3.x output files.

Library only. Used by dataset/star_list.py (to draw stars) and dataset/image_sim.py (to
integrate the light of stars too faint to draw). Ported from the PARSEC branch of
readisoc.py in the IDL-translation library, which also reads eleven older model grids;
only PARSEC is carried over because it is the only grid with the HST/ACS bands we use.

Design notes:

  * CMD files are self-describing: column names come from the last commented header line
    whose token count matches the data. So any CMD photometric system works, and a file may
    hold a whole (log age, [M/H]) grid; several files in one directory are merged.
  * Photometric columns are exposed with the trailing `mag` removed and lower-cased
    (`F555Wmag` -> `f555w`); structural columns get the names the rest of the chain uses
    (`Mini` -> `i_mass`, `logL` -> `logl`, `MH` -> `feh`, `Zini` -> `met`, ...).
  * Selection is by nearest grid point (log age first, then [M/H] at that age), which is
    what the original star-list simulation used. [M/H] is PARSEC's own column
    (Z_sun = 0.0152), not a conversion through Z_sun = 0.019 as in older grids.
  * Rows with logL <= -9 are dropped: CMD 3.x appends a label-9 remnant point carrying
    logL = -9.999 and fill-value magnitudes (~30). Left in, it pushes the maximum mass
    above the real isochrone tip and interpolation then ramps from the tip magnitude to the
    fill value, scattering unphysical stars over tens of magnitudes.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

PARSEC_SOLAR_Z = 0.0152  # Z_sun adopted by PARSEC (Caffau et al. 2011)
ISOCHRONE_SUFFIXES = (".dat", ".txt", ".csv", ".iso")
UNDEFINED_LOG_LUMINOSITY = -9.0

# CMD column name (lower-case) -> field name. Photometric columns are handled by the
# generic '<band>mag' -> '<band>' rule in field_name().
COLUMN_RENAMES = {
    "zini": "met", "z": "met", "zin": "met",
    "mh": "feh", "[m/h]": "feh", "meh": "feh",
    "logage": "logage", "log(age/yr)": "logage", "logage(yr)": "logage",
    "mini": "i_mass", "m_ini": "i_mass",
    "mass": "mass", "m_act": "mass",
    "logl": "logl", "logl/lo": "logl",
    "logte": "logt", "logte/k": "logt",
    "logg": "logg", "logg/cms2": "logg",
}


def field_name(column):
    """Map one CMD column name onto a field name."""
    name = column.strip().lower()
    if name in COLUMN_RENAMES:
        return COLUMN_RENAMES[name]
    if name.endswith("_mag"):
        return name[:-4]
    if name.endswith("mag"):
        return name[:-3]
    return name


def read_cmd_file(path):
    """Parse one CMD 3.x output file into a structured float64 array (None if empty).

    A column name repeated in the header (CMD writes both `Zini` and `Z`) gets a numeric
    suffix on its later copies, so `met` and `met_1`.
    """
    comments = []
    first_data_line = None
    with open(path) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                comments.append(stripped.lstrip("#").strip())
            else:
                first_data_line = stripped
                break
    if first_data_line is None:
        return None

    num_columns = len(first_data_line.split())
    header = next((c.split() for c in reversed(comments) if len(c.split()) == num_columns),
                  None)
    if header is None:
        raise ValueError(f"{path}: no commented header line with {num_columns} column "
                         f"names. Is this a CMD 3.x isochrone file?")

    table = np.loadtxt(path, comments="#", ndmin=2)
    if table.shape[1] != num_columns:
        raise ValueError(f"{path}: header lists {num_columns} columns but the data has "
                         f"{table.shape[1]}")

    names, seen = [], {}
    for column in header:
        name = field_name(column)
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)

    rows = np.zeros(table.shape[0], dtype=[(name, np.float64) for name in names])
    for index_column, name in enumerate(names):
        rows[name] = table[:, index_column]
    return rows


@lru_cache(maxsize=4)
def load_grid(isochrone_dir):
    """Split every CMD file in `isochrone_dir` into single (log age, [M/H]) isochrones.

    Returns a list of dicts with keys `logage`, `feh`, `path`, `rows`. Cached because the
    files are tens of MB and both the star list and the unresolved-light integral read the
    same grid several times per run.
    """
    directory = Path(isochrone_dir)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"isochrone directory {directory} does not exist. Download a grid from "
            f"http://stev.oapd.inaf.it/cgi-bin/cmd (photometric system HST/ACS for "
            f"F435W/F555W, A_V = 0) and save the output files there.")
    paths = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in ISOCHRONE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no isochrone files ({', '.join(ISOCHRONE_SUFFIXES)}) "
                                f"in {directory}")

    blocks = []
    for path in paths:
        rows = read_cmd_file(path)
        if rows is None:
            continue
        names = rows.dtype.names
        if "logage" not in names:
            raise ValueError(f"{path}: no logAge column")
        if "feh" in names:
            metallicity = rows["feh"]
        elif "met" in names:
            metallicity = np.log10(np.maximum(rows["met"], 1e-12) / PARSEC_SOLAR_Z)
        else:
            raise ValueError(f"{path}: neither an MH nor a Zini column")

        grid_points = np.column_stack([np.round(rows["logage"], 6), np.round(metallicity, 6)])
        unique_points, inverse = np.unique(grid_points, axis=0, return_inverse=True)
        for index_point, (logage, feh) in enumerate(unique_points):
            blocks.append({"logage": float(logage), "feh": float(feh), "path": path,
                           "rows": rows[np.flatnonzero(inverse.ravel() == index_point)]})

    # Overlapping downloads can put the same grid point in two files; keep the
    # better-sampled copy so the grid stays single-valued.
    best = {}
    for block in blocks:
        key = (block["logage"], block["feh"])
        if key not in best or len(block["rows"]) > len(best[key]["rows"]):
            best[key] = block
    if not best:
        raise ValueError(f"no usable isochrones in {directory}")
    return [best[key] for key in sorted(best)]


def read_isochrone(isochrone_dir, age_gyr, feh):
    """Nearest-grid-point isochrone for (age in Gyr, [M/H] in dex), sorted by initial mass.

    Rows with undefined photometry (logL <= -9) are dropped; see the module docstring.
    """
    blocks = load_grid(str(isochrone_dir))
    requested_logage = np.log10(age_gyr) + 9.0
    grid_logages = np.array([block["logage"] for block in blocks])
    nearest_logage = grid_logages[np.argmin(np.abs(grid_logages - requested_logage))]
    same_age = [block for block in blocks if block["logage"] == nearest_logage]
    grid_fehs = np.array([block["feh"] for block in same_age])
    pick = same_age[int(np.argmin(np.abs(grid_fehs - feh)))]
    print(f"  isochrone: log age {pick['logage']:.4g}, [M/H] {pick['feh']:.4g} "
          f"({pick['path'].name}) for {age_gyr:g} Gyr, [Fe/H] {feh:g}")

    rows = pick["rows"]
    if "logl" in rows.dtype.names:
        rows = rows[rows["logl"] > UNDEFINED_LOG_LUMINOSITY]
    # np.interp downstream needs a monotonically increasing mass abscissa.
    return rows[np.argsort(rows["i_mass"], kind="stable")]
