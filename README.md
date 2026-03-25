# spindoctor-doyle-data

Empirical and Doyle-style spectral fits for slow rotators (KPF): per-line Fe windows, Hirano broadening via **Korg.jl** + **ForwardDiff**, driven from Python with **juliacall**.

This README is written so a **Cursor agent** (or a human) on a fresh machine can install dependencies, wire data paths, and run the examples without guessing.

---

## Agent quickstart (checklist)

Execute in order; do not skip working-directory notes.

1. **Prereqs**: `git`, `conda` (Miniforge or Miniconda with `conda-forge`), **Julia** 1.9+ from [julialang.org](https://julialang.org/downloads/) on `PATH`.
2. **Python env**: From repo root, `conda env create -f environment.yml` then `conda activate spindoctor`.
3. **Python–Julia bridge**: `pip install juliacall` (not in `environment.yml` as of this writing).
4. **Julia packages** (minimum): in `julia`, run `using Pkg; Pkg.add(["Korg", "ForwardDiff"])`. First Korg use may download large atmosphere/linelist assets.
5. **Data**: Either copy `examples/doyle-kpf/output/*_kpf.npz` from another machine, **or** set `KPF_L1_DIR`, `KPF_L2_DIR`, `VELOCIMETER_SAMPLE_CSV` and run [`examples/doyle-kpf/load_kpf_doyle.py`](examples/doyle-kpf/load_kpf_doyle.py) (see [KPF data](#kpf-data-files)).
6. **Run fits**: `cd` into the **example directory** first; set `PYTHON_JULIACALL_HANDLE_SIGNALS=yes`; use `conda run -n spindoctor` if not already activated.

---

## Why working directory matters

Scripts call Julia with `include("flux_pipeline.jl")` relative to the **current working directory**. Always run Python from the example folder (e.g. `examples/fitting-independent-lines/`), not from the repo root.

---

## Install (detailed)

### 1. Clone

```bash
git clone <repository-url> spindoctor-doyle-data
cd spindoctor-doyle-data
```

### 2. Conda environment

```bash
conda env create -f environment.yml
conda activate spindoctor
pip install juliacall
```

Environment name: **`spindoctor`** (see [`environment.yml`](environment.yml)).

### 3. Julia

Install Julia system-wide or via juliaup. In the Julia REPL:

```julia
using Pkg
Pkg.add(["Korg", "ForwardDiff"])
```

Optional isolation: create a dedicated project directory and set `export JULIA_PROJECT=/path/to/julia_project` before running Python so all Julia deps live in one env.

Other Julia packages used by some `scripts/` tooling (not all examples): NPZ, FFTW, SpecialFunctions — add if those scripts are needed.

### 4. Environment variables (shell)

For **raw KPF FITS** layouts, set paths before discovery / extraction scripts. Defaults in code point to a developer machine and will not exist elsewhere.

| Variable | Purpose |
|----------|---------|
| `KPF_L1_DIR` | Directory containing `*_L1.fits` |
| `KPF_L2_DIR` | Directory containing `*_L2.fits` |
| `VELOCIMETER_SAMPLE_CSV` | `sample.csv` for target lists (e.g. `in_Doyle` column) |

Example:

```bash
export KPF_L1_DIR="/path/to/data/L1"
export KPF_L2_DIR="/path/to/data/L2"
export VELOCIMETER_SAMPLE_CSV="/path/to/sample.csv"
```

Discovery logic: [`examples/doyle-kpf/doyle_kpf_discover.py`](examples/doyle-kpf/doyle_kpf_discover.py).

### 5. Recommended for juliacall + Ctrl-C

```bash
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
```

Many example docstrings show this inline or rely on `os.environ.setdefault` in the script.

---

## KPF data files

### What is not in git

- `examples/doyle-kpf/output/` and other `examples/*/output/` dirs are **gitignored** (see [`.gitignore`](.gitignore)). You must supply outputs locally.

### Option A — Copy pre-extracted spectra (fastest)

Downstream fits read:

- **`examples/doyle-kpf/output/{STARNAME}_kpf.npz`**

Create the directory and sync from another machine, e.g.:

```bash
mkdir -p examples/doyle-kpf/output
rsync -avz user@host:/path/to/spindoctor-doyle-data/examples/doyle-kpf/output/ \
  examples/doyle-kpf/output/
```

Scripts such as [`examples/fitting-independent-lines/fit_independent_lines.py`](examples/fitting-independent-lines/fit_independent_lines.py) resolve `KPF_DATA_DIR` to `../doyle-kpf/output` relative to that example.

### Option B — Build `*_kpf.npz` from FITS

Requires matching L1/L2 pairs and a valid `sample.csv` if you use discovery-based target lists.

```bash
cd examples/doyle-kpf
PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
  python -u load_kpf_doyle.py
```

Adjust `conda run` if the env is already activated. This fills `output/` with continuum-normalized Doyle windows.

---

## Run examples (patterns)

Replace paths and star names as needed. **Always `cd` into the example directory first.**

### Fitting independent Doyle lines (KPF)

```bash
cd examples/fitting-independent-lines
PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
  python -u fit_independent_lines.py --stars KIC7970740
```

### Doyle KPF joint fit (reference)

```bash
cd examples/doyle-kpf
PYTHON_JULIACALL_HANDLE_SIGNALS=yes conda run --no-capture-output -n spindoctor \
  python -u fit_kpf_vsini_vmac.py
```

### Plotting only (no Julia if script is pure Python — check the script)

```bash
cd examples/fitting-independent-lines
conda run --no-capture-output -n spindoctor python plot_vmac_vs_teff.py
```

---

## Repository layout (high level)

| Path | Role |
|------|------|
| [`environment.yml`](environment.yml) | Conda env `spindoctor` |
| [`broadening.jl`](broadening.jl) | Hirano rotation+macroturbulence kernel (included by Julia pipelines) |
| [`examples/doyle-kpf/`](examples/doyle-kpf/) | KPF load + joint fits; expects `output/*_kpf.npz` or FITS + env vars |
| [`examples/doyle-replication/`](examples/doyle-replication/) | Synthetic Doyle replication; [`doyle_tables.py`](examples/doyle-replication/doyle_tables.py) linelist + star table |
| [`examples/fitting-independent-lines/`](examples/fitting-independent-lines/) | Per-line KPF fits |
| [`examples/independent-lines-20/`](examples/independent-lines-20/) | Batch / parallel variants |
| [`.cursorrules`](.cursorrules) | Project context for Cursor (science notes, paths on original dev machine) |

---

## Troubleshooting

- **`ModuleNotFoundError: juliacall`**: `pip install juliacall` inside the activated `spindoctor` env.
- **`could not find flux_pipeline.jl`**: Wrong cwd — run from the example directory that contains `flux_pipeline.jl`.
- **Julia precompile / first run very slow**: Expected; Korg + ForwardDiff compilation. Later calls are faster.
- **Missing `*_kpf.npz`**: Populate `examples/doyle-kpf/output/` (copy or run `load_kpf_doyle.py`).
- **Matplotlib backend**: Scripts that plot set `matplotlib.use("Agg")` before importing `pyplot` for headless runs.

---

## License / data access

KPF data are subject to project policies; this repository does not redistribute FITS. Obtain L1/L2 files and catalogs through your collaboration’s agreed channels.
