# CSE-250A Project

Final project for **CSE 150A/250A: Principles of Artificial Intelligence: Probabilistic Reasoning and Learning** (UCSD, Fall 2026).

> **Topic: Estimating true air pollution from noisy low-cost sensors.**
> Using the [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) dataset (one year of hourly readings from a roadside multisensor device in an Italian city), we treat the true pollutant concentration as a **hidden variable**, observed through cheap chemical sensors that are noisy, drift over time, and react to temperature and humidity. A reference analyzer gives ground truth, but with frequent gaps.
>
> **Methods:** a Bayesian network learned with **EM** to handle the missing reference values, with exact inference for *P(true level | sensors, weather)*; extended to an **HMM** to model how pollution evolves hour to hour (tentative).

| Milestone | Due |
|---|---|
| Proposal | Mon Oct 26, 11:59 PM PT |
| Final submission | Mon Nov 23, 11:59 PM PT |
| Resubmission (optional) | Fri Dec 11, 2:59 PM PT |

---

## Quick start

### Prerequisites
- Docker
- An editor that supports [Dev Containers](https://containers.dev/supporting) (e.g. VS Code with the Dev Containers extension), or GitHub Codespaces

Everything else (Python, uv, dependencies) is installed inside the container.

### Open the project
Clone `https://github.com/kberesfo/CSE-250A-Project.git` and open it in a dev container (in VS Code: **Reopen in Container**). The first build takes a few minutes; it runs `uv sync --locked` to create `.venv/` with every dependency at the locked version.

### Verify
```bash
uv run cse250a --help
```
In a notebook, choose **Select Kernel → `.venv`**.

---

## Project layout

```
CSE-250A-Project/
├── .devcontainer/            # shared container config
├── .github/                  # issue/PR templates, CI
├── configs/                  # experiment configs (later)
├── data/                     # committed datasets
├── docs/                     # decisions.md and other write-ups
├── notebooks/
│   ├── phase1/ … phase3b/    # eval.ipynb: one network, evaluated ([Exp] issues)
│   ├── studies/              # evidence for design decisions (cited in docs/decisions.md)
│   ├── eda/                  # exploration
│   └── dev/                  # explainers and usage examples
├── results/                  # committed outputs, rebuilt with `make reports`
│   ├── reports/<group>/      # HTML exports of notebooks (index.html at reports/)
│   ├── figures/<group>/      # plots used in the report
│   ├── tables/<group>/       # small aggregate tables
│   └── metrics.json          # headline numbers
├── artifacts/                # run outputs, gitignored
├── scripts/                  # one-off utilities
├── src/cse250a/              # all reusable code
│   ├── cli.py                # experiment runner (`uv run cse250a`)
│   └── modules/
│       ├── config/           # pydantic-settings config: paths, experiment settings
│       ├── core/             # column vocabulary, Network, CPTs, messages, results
│       ├── data/             # loading, discretizing, blocked splits
│       ├── eval/             # metrics, correlation, concentration, latent-state checks
│       └── models/           # Model base class, baselines, DiscreteBN, LayeredBN
├── Makefile                  # make reports → results/reports/
├── pyproject.toml
└── uv.lock
```

**Rule of thumb:** if a function is used in more than one place, it belongs in `src/cse250a/`, not in a notebook.

---

## Results

On held-out test weeks the final network (Phase 3b) beats the hour-of-day baseline on every gas. It removes 37%, 32% and 18% of the baseline's CO, NOx and NO2 error (CO MAE 0.601 vs 0.945 mg/m³) and closes 87% of the gap to the bin-resolution floor for CO. Full write-up: [report.pdf](docs/paper/report/report.pdf). Notebook reports: [results/reports/index.html](results/reports/index.html), rebuilt with `make reports`.

## Configuration

Settings live in `src/cse250a/modules/config/` and are exported as one object:

```python
from cse250a.modules.config import config

config.paths.data_dir  # Path
config.paths.results_dir
config.paths.figures_dir
config.seed  # int
```

Every value has a default. Override any of them with an environment variable or a line in a gitignored `.env` file at the repo root:

| Variable | Default |
|---|---|
| `DATA_DIR` | `<repo>/data` |
| `RESULTS_DIR` | `<repo>/results` |
| `ARTIFACTS_DIR` | `<repo>/artifacts` (gitignored) |
| `FIGURES_DIR` | `<repo>/results/figures` |
| `SEED` | `0` |

```bash
SEED=3 uv run cse250a run --model hmm
```

---

## Running experiments

```bash
uv run cse250a run --model hmm --seed 1
```

Each run writes to `results/<name>_<timestamp>/` with the resolved `config.json` alongside its outputs, so every result records exactly how it was produced.

`cse250a` is installed by `uv sync` from `[project.scripts]` in `pyproject.toml`, so there's no separate run script. `python -m cse250a ...` works too. Add new options in `src/cse250a/cli.py`. For sweeps over many configurations, loop over `uv run cse250a run ...` in a script under `scripts/`, or add a subcommand.

---

## Notebooks

Start each notebook with:
```python
%load_ext autoreload
%autoreload 2

from cse250a.modules.config import config
```
`autoreload` picks up edits to `src/` without restarting the kernel.

- **Where a notebook goes:** a network run is `notebooks/<phase>/eval.ipynb`; evidence for a design decision goes in `notebooks/studies/`; exploration in `eda/`; explainers and examples in `dev/`. Inside `eda/` and `dev/`, use a number prefix: `01_explore.ipynb`.
- Outputs are stripped automatically on commit by `nbstripout`, so diffs stay readable. Save figures to `results/figures/<group>/` and cached tables to `artifacts/<group>/`, where `<group>` is the notebook's folder.
- Progress bars: `from tqdm.auto import tqdm`.

### Clean runs and viewing results

The `Makefile` runs each phase and study notebook on a fresh kernel and saves it as HTML in `results/reports/<group>/<name>.html`. A report is rebuilt only when its notebook or something in `src/` has changed.

```bash
make              # every phase and study notebook
make phase3b      # one folder (phase1, phase3b, studies, ...)
make -j3          # run notebooks in parallel
make list         # show the reports that would be built
make clean        # delete the generated HTML
```

To browse the reports, serve `results/`:

```bash
uv run python -m http.server 8000 --directory results
```

VS Code forwards port 8000. Click **Open in Browser** on the popup, or go to `http://localhost:8000`, and click through to a report. Stop the server with `Ctrl+C`. The reports are self-contained, so you can also download one and open it locally.

---

## Dependencies

Managed with [uv](https://docs.astral.sh/uv/). Don't use `pip install`.

```bash
uv add <package>          # runtime dependency
uv add --dev <package>    # dev-only tool
uv remove <package>
```
Commit both `pyproject.toml` and `uv.lock`. Run all Python inside the container.

---

## Contributing

`main` is protected; all changes go through a reviewed PR. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for the workflow, branch naming, code conventions, and course policy reminders.

---

## Data sources

**UCI Air Quality**: 9,358 hourly records (Mar 2004 – Feb 2005) from a multisensor device in an Italian city, with reference analyzer measurements of CO, NMHC, benzene, NOx, NO2, plus temperature and humidity. Missing values are coded as `-200`.
- Source: https://archive.ics.uci.edu/dataset/360/air+quality
- License: CC BY 4.0
- Citation: Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F
- Paper: De Vito, S., Massera, E., Piga, M., Martinotto, L., & Di Francia, G. (2008). On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario. *Sensors and Actuators B: Chemical*, 129(2), 750–757.

---
## Team

| Name | GitHub |
|---|---|
| Kiernan Beresford | kberesfo |
| Zachary Brown | zacklb2 |
| Joyce Yang | JoyGraceYang |
| Muska Mesdaq  | mmmesdaq-spec|
| Agnes Tang  | alybss135 |

## License

See [LICENSE](LICENSE).