# ml-decon

Machine-learning deconvolution of astronomical images: recover the underlying
intensity field (`ideal`) from a PSF-blurred, noisy observation (`observed`).

The current focus is the **evaluation workflow** — a model-agnostic scorer that takes an
`(observed, predicted, ideal)` triple and returns metrics, so classical baselines
(Richardson–Lucy, Wiener) and every member's network are scored through one path.
Read [`CLAUDE.md`](CLAUDE.md) first: it's the working agreement (layout, naming, data
rules) binding on both humans and coding agents.

## Layout

| Package | Purpose |
|---|---|
| `core/` | config schema, seeding/device, normalization — no ML, no result I/O |
| `dataset/` | FITS → patch arrays, torch Dataset |
| `evaluation/` | metrics and reporting — the shared, model-agnostic contract |
| `script/` | thin CLI entry points; orchestration only |
| `test/` | runnable assert scripts (not pytest) |
| `config/` | one YAML per experiment |

`model/` doesn't exist yet — created when needed. `core` depends on nothing
internal; `dataset`/`evaluation` depend on `core`; `script` depends on all. Never import
`script` from a package.

## Setup

Python 3.12 via [`uv`](https://docs.astral.sh/uv/):

```
uv sync
```

Data lives **outside** the repo — no FITS, `.npy`, or checkpoints are ever committed. Each
member's config YAML holds per-user absolute data paths.

## Running

```
uv run python -m dataset.gen_data config/<experiment>.yaml   # build a patch dataset
uv run python -m test.<name>                                 # run a contract test
```

See `CLAUDE.md` for the full set of intended entry points (`script.train`, `script.eval`).

## IDL simulation port

`dataset/idl_repro.py` reproduces the legacy IDL chain that built the mock observations
(`*_avg.fits` → `*_trim.fits`) via rescale → addnoise → dotrim, with scale/sky constants
from the `addnoiseNN.pro` routines. The noise-free stages are reproduced exactly (dotrim
is byte-identical); the addnoise noise is checked statistically since the IDL seed is lost.

```
uv run python -m script.verify_pairs   <data_dir>   # verify port vs IDL FITS; write repro_table.csv
uv run python -m script.report_scaling <trim_fits>  # arithmetic mapping trim <-> sharp-image scale
uv run python -m test.test_idl_repro                # data-free contract tests
```

## Simulated M32 images

A second source of `(observed, ideal)` pairs: a Monte Carlo star list for M32 field F1
(Monachesi et al. 2011), rendered with the empirical HST/ACS HRC PSFs. `dataset/star_list.py`
draws stars from PARSEC isochrones (`dataset/isochrone.py`) following a par file;
`dataset/image_sim.py` lays them down with sub-pixel accuracy (`<band>_ideal.fits`) and
adds PSF, unresolved light, sky and noise (`<band>_observed.fits`). The run is described by
one YAML (`dataset/sim_config.py`; example `config/m32_sim.yaml`, whose paths are
machine-specific). The PARSEC isochrone files and the PSF/reference FITS live outside the repo.

```
uv run python -m script.make_star_list  config/m32_sim.yaml  # stars.dat + its LF
uv run python -m script.make_sim_images config/m32_sim.yaml  # ideal/observed FITS per band
uv run python -m script.compare_lf      config/m32_sim.yaml  # LF vs Monachesi+2011 Table 5
uv run python -m script.plot_sim_lf     config/m32_sim.yaml  # LF of the star list
uv run python -m script.show_sim        config/m32_sim.yaml  # cutouts vs the real images
uv run python -m test.test_star_list                         # data-free contract tests
uv run python -m test.test_image_sim
```
