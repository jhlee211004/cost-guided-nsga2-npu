# Cost-guided NSGA-II for Reconfigurable NPUs

Course research project: **Joint Shape and Frequency Optimization of Reconfigurable NPUs under Energy Budget Constraints** — Jihyun Lee, 2026.

This project jointly optimizes array shape, dataflow, buffer partitioning and core frequency for a workload of 67 GEMM operations. The proposed mutation uses precomputed analytical costs and neighboring DVFS transitions to guide NSGA-II search.

## 1. Comparison methods

| Method | Description |
|---|---|
| A1 | ReDas-based mapping with a common frequency |
| A2 | Sequential frequency optimization with fixed mappings |
| A3 | Conventional NSGA-II with random initialization |
| FULL | Cost-guided NSGA-II with random initialization |

## 2. Installation

Use Linux or WSL2 (the runner uses multiprocessing with `fork`). The packaging checks used Python 3.13.5. Dependencies are pinned in `requirements.txt`. No external datasets are required.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 3. Reproduce the results

### Option A — Regenerate tables and figures from archived results

```bash
python report.py
```

Output: `reproduced/report/` (CSV tables and PDF plots). Plot styling may differ from the paper.

### Option B — Run the experiments from scratch

Optional smoke test (one paired seed, two generations):

```bash
python src/run_experiment.py --smoke --output reproduced/smoke.json
```

Full experiment and report:

```bash
python src/run_baselines.py
python src/run_experiment.py --seeds 10 --max-gen 20000
python report.py --runs reproduced/search_runs.json --baselines reproduced/baseline_fronts.json --output reproduced/fresh_report
```

Allow several minutes on a comparable four-core Linux machine. The archived 20 runs used about 293 seconds of aggregate CPU time, with four parallel workers. Cost precomputation, compilation and validation add overhead; total runtime was not benchmarked. On slower machines, the CPU cap may change the resulting fronts. All archived runs finished below that cap.

The cost table is generated automatically and cached at `reproduced/cached_costs.npz`. Delete the cache if the cost model changes.

## 4. Experimental settings

| Parameter | Value |
|---|---|
| Workload | 67 GEMM operations, fixed order |
| Paired seeds | 0–9 |
| Population size | 200 |
| Mutation probability per gene | 0.06 |
| Random exploration in guided mutation | 0.15 |
| Shortlist weights | 17 |
| Local tolerances | [0.005, 0.155] |
| HV checkpoint / minimum generations | 50 / 1,000 |
| HV stagnation window | 500 generations |
| Generation / process CPU cap | 20,000 / 120 s |
| Workers | 4 |

Full-precision stopping and reference values are preserved:

- HV threshold: `0.1015520498032384` µs·mJ
- HV reference: `(6523.49863460792, 5.982972240904684)` (µs, mJ)

The analytical cost model assumes [ReDas](https://doi.org/10.1109/TC.2024.3398500)-style reconfiguration and uses equations checked against [SCALE-Sim](https://arxiv.org/abs/1811.02883) comparison points. NPU execution time and energy are analytical estimates. Common cost precomputation and JIT compilation are excluded from search timing; initialization and guided shortlisting are included.

## 5. Archived results

| Metric | A3 | FULL |
|---|---:|---:|
| Mean HV | 9,983.15 | 10,127.94 |
| Mean generations | 17,790 | 7,215 |
| Mean CPU time (s) | 16.85 | 12.46 |
| HV stagnation runs | 4/10 | 10/10 |
| Valid final chromosomes | 2,000/2,000 | 2,000/2,000 |

## 6. Repository layout

```text
src/_setup.py           Workload and cost model settings
src/optimizer.py        NSGA-II and mutation operators
src/fast_sort.py        Nondominated sorting
src/run_baselines.py    A1 and A2
src/run_experiment.py   A3 and FULL
src/original/           Recovered supporting code, unused routines removed
results/                Archived runs and paper tables
figures/                Result plots
report.py               Table and figure regeneration
requirements.txt        Python dependencies
```

**Verification:** During packaging, A1/A2 fronts were regenerated, A3/FULL smoke and sorter checks passed, and all 4,000 archived final chromosomes and their nondominated fronts were checked against regenerated costs. Full 10-seed evolutionary runs were not rerun during packaging; archived runs are the source of the paper's results.
