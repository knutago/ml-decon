"""Contract tests for dataset/star_list.py and dataset/isochrone.py (no data needed).

    uv run python -m test.test_star_list

Writes a small par file and a synthetic CMD 3.x isochrone file to a temporary directory,
then checks par-file parsing and its refusal of YAML-owned settings, the radial profile,
the CCM extinction ratios (F435W/F555W = 1.316, the value the original run used),
nearest-grid-point isochrone selection with remnant rows dropped, and that a small star
list reaches its luminosity budget and is reproducible from the seed.
"""

import tempfile
from pathlib import Path

import numpy as np

from dataset.isochrone import load_grid, read_isochrone
from dataset.star_list import (
    ccm_extinction,
    extinction_ratios,
    generate_star_list,
    load_population,
    luminosity_function,
    parse_par_file,
    radial_profile,
)

SEED = 0

PAR_FILE = """TestField
;;;; comment block ;;;;
AGES = [1.0,5.]      ;; Gyr
SFH = [0.5,0.5]
FEH = 0.             ;; broadcast to every age
SBK = 21.0
IMF = 2.35
DMOD = 24.3
A_K = 0.1
sigred = 0.0
a = 2.0
rmid = 0.0
FOV = 5.0
npix = 32.           ;; detector side
nr = ((r/a)^2+1)^(-0.6)
MINMASS = 0.8
MAXSTAR = 1e5
"""

CMD_HEADER = "# Zini MH logAge Mini int_IMF Mass logL logTe logg label Z mbolmag F435Wmag F555Wmag"


def cmd_rows(logage, feh, magnitude_offset):
    """A toy isochrone: magnitude falls linearly with mass, plus one remnant row."""
    lines = []
    for mass in np.linspace(0.1, 1.2, 12):
        f555w = 8.0 - 5.0 * mass + magnitude_offset
        lines.append(f"0.0152 {feh} {logage} {mass:.3f} 0 {mass:.3f} 0.0 3.7 4.5 1 0.0152 "
                     f"{f555w:.3f} {f555w + 0.8:.3f} {f555w:.3f}")
    lines.append(f"0.0152 {feh} {logage} 1.300 0 0.6 -9.999 3.7 8.0 9 0.0152 30 30 30")
    return lines


def write_fixtures(directory):
    par_path = directory / "test.par"
    par_path.write_text(PAR_FILE)
    isochrone_dir = directory / "parsec"
    isochrone_dir.mkdir()
    lines = [CMD_HEADER]
    for logage, offset in [(9.0, 0.0), (9.7, 1.0), (10.1, 2.0)]:
        lines += cmd_rows(logage, 0.0, offset)
    (isochrone_dir / "grid.dat").write_text("\n".join(lines) + "\n")
    return par_path, isochrone_dir


def check_par_file(par_path, directory):
    variables, profile_line = parse_par_file(par_path)
    assert np.allclose(variables["ages"], [1.0, 5.0]) and variables["npix"] == 32
    assert profile_line == "nr = ((r/a)**2+1)**(-0.6)", profile_line
    population = load_population(par_path)
    assert np.allclose(population["feh"], [0.0, 0.0]), "scalar FEH not broadcast per age"
    assert population["max_stars"] == 100000

    profile = radial_profile(population)
    radius_pixel = population["fov"] / population["npix"]
    assert profile.shape == (32, 32)
    assert np.isclose(profile.max(), ((radius_pixel / 2.0) ** 2 + 1) ** -0.6), \
        "profile peak is not at the one-pixel floor radius"

    owned = directory / "owned.par"
    owned.write_text(PAR_FILE + "bands = 'f435w f555w'\n")
    try:
        load_population(owned)
    except ValueError:
        pass
    else:
        raise AssertionError("par file setting `bands` was not refused")
    print("par file: parsed, broadcast, profile evaluated, YAML-owned keys refused")


def check_extinction():
    assert np.isclose(ccm_extinction(0.55, 3.1), 1.0, atol=0.01), "CCM A_V/A_V is not ~1"
    ratios = extinction_ratios(["f435w", "f555w"], "f555w", "ccm")
    assert ratios[1] == 1.0 and round(ratios[0], 3) == 1.316, ratios
    power = extinction_ratios(["f435w"], "f555w", "power")[0]
    assert np.isclose(power, (0.4318 / 0.5361) ** -1.7)
    print(f"extinction: CCM A(F435W)/A(F555W) = {ratios[0]:.3f}")


def check_isochrone(isochrone_dir):
    assert len(load_grid(str(isochrone_dir))) == 3
    rows = read_isochrone(isochrone_dir, 5.0, 0.1)  # log age 9.699 -> 9.7
    assert np.all(rows["logage"] == 9.7), "nearest age not picked"
    assert np.all(rows["logl"] > -9), "remnant row with undefined photometry kept"
    assert np.all(np.diff(rows["i_mass"]) > 0), "not sorted by initial mass"
    assert {"i_mass", "f435w", "f555w", "met", "met_1"} <= set(rows.dtype.names)
    print("isochrone: nearest grid point, remnant dropped, columns renamed")


def check_star_list(par_path, isochrone_dir, directory):
    population = load_population(par_path)
    runs = []
    for index_run in range(2):
        path = directory / f"stars_{index_run}.dat"
        magnitudes = generate_star_list(population, isochrone_dir, ["f435w", "f555w"],
                                        "f555w", "ccm", 3.1, np.random.default_rng(SEED),
                                        path)
        runs.append((path.read_text(), magnitudes))
    text, magnitudes = runs[0]
    assert text == runs[1][0], "same seed gave a different star list"
    header, *rows = text.splitlines()
    assert header.split() == ["X", "Y", "F435W", "F555W"]
    table = np.array([row.split() for row in rows], dtype=float)
    assert len(table) == len(magnitudes) > 0
    assert np.all((table[:, :2] >= 0) & (table[:, :2] < population["npix"]))
    assert np.allclose(table[:, 3], magnitudes, atol=1e-3), \
        "reference-band magnitudes returned do not match the F555W column"
    centres, counts = luminosity_function(magnitudes)
    assert counts.sum() == len(magnitudes) and counts[0] > 0 and counts[-1] > 0
    print(f"star list: {len(magnitudes)} stars, reproducible from the seed")


def main():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        par_path, isochrone_dir = write_fixtures(directory)
        check_par_file(par_path, directory)
        check_extinction()
        check_isochrone(isochrone_dir)
        check_star_list(par_path, isochrone_dir, directory)
    print("all star-list contracts hold")


if __name__ == "__main__":
    main()
