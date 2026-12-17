# Cost-guided NSGA-II for Reconfigurable NPUs

Reproducibility repository for **Joint Shape and Frequency Optimization of Reconfigurable NPUs under Energy Budget Constraints** (Jihyun Lee).

This implementation jointly selects logical array shape, dataflow, on-chip buffer partitioning and core frequency for a fixed-order synthetic workload of 67 GEMM operations. Operation-level analytical costs are precomputed; workload-level evaluation includes DVFS transition overhead. The proposed mutation uses candidate shortlisting and local transition-aware cost evaluation. Both evolutionary methods start from paired random initial populations.

## Comparison methods

| Method | Description |
|---|---|
| A1 | ReDas-based mapping with a common frequency |
| A2 | Sequential frequency optimization with fixed mappings (0.5 µs discretization; transitions excluded) |
| A3 | Conventional NSGA-II, random initialization and conventional mutation |
| FULL | Cost-guided NSGA-II, random initialization and cost-guided mutation |

## Installation

Use Linux (or WSL2 on Windows); the runner uses multiprocessing with `fork`. Python 3.13.5, NumPy 2.3.5, Numba 0.65.1 and Matplotlib 3.10.8 were used for the packaging checks. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the reported tables and figures from archived results

```bash
python report.py
```

This command reads `results/baseline_fronts.json` and `results/search_runs.json`, recomputes constraint-wise means, sample SDs, feasibility counts, HV and search metrics, and writes CSVs and PDF plots to `reproduced/report/`. `results/table_v_energy_budget.csv`, `table_vi_latency_limit.csv`, and `table_vii_search.csv` contain the paper's rounded values. The generated plots reproduce the reported data; their styling may differ from the paper.

## Run the experiments from scratch

```bash
python src/run_baselines.py
python src/run_experiment.py --smoke --output reproduced/smoke.json
python src/run_experiment.py --seeds 10 --max-gen 20000
python report.py --runs reproduced/search_runs.json --baselines reproduced/baseline_fronts.json --output reproduced/fresh_report
```

The smoke test runs one paired seed for two generations; it is not a paper experiment. The first evolutionary run generates the cost table automatically. Subsequent runs reuse `reproduced/cached_costs.npz`; delete this file to regenerate the table if the cost model changes. The runner also checks the accelerated sorter against the reference sorter on 1,000 tied-objective cases and compares 100-generation trajectories. No external neural-network datasets are needed.

### Search protocol

- Seeds: 0–9, paired across A3 and FULL; population: 200; mutation probability per gene: 0.06.
- FULL: 0.15 random exploration probability conditional on mutation; 17 logarithmically spaced shortlist weights; local tolerances sampled from [0.005, 0.155].
- HV checkpoint every 50 generations; minimum 1,000 generations; 500-generation stagnation window; fixed threshold 0.1015520498032384 µs·mJ; generation cap 20,000; process CPU cap 120 s, checked at checkpoints.
- Fixed HV reference point: (6523.49863460792 µs, 5.982972240904684 mJ). The full-precision threshold and reference point are preserved from the original recorded experiment.
- Four worker processes. Common precomputation and JIT compilation are excluded from timing; initial population generation and guided shortlist construction are included. CPU and wall-clock timings can vary by machine.

### Modeled hardware

128×128 PEs, INT8, 4 MiB on-chip SRAM, 129 logical shapes, three dataflows, 21 buffer partitions and five core frequencies (1.1500, 0.9775, 0.8050, 0.6325, 0.4600 GHz). Nominal DRAM bandwidth 64 GB/s, efficiency 0.42, DVFS settling time 1 µs. The model uses 0.20 pJ/PE-cycle, 13.31 pJ/byte DRAM energy and 4.19 pJ/byte buffer energy. Reported NPU costs are analytical estimates.

## Archived results

| Metric | A3 | FULL |
|---|---:|---:|
| Mean HV | 9,983.15 | 10,127.94 |
| Mean generations | 17,790 | 7,215 |
| Mean CPU time (s) | 16.85 | 12.46 |
| HV stagnation runs | 4/10 | 10/10 |
| Valid final chromosomes | 2,000/2,000 | 2,000/2,000 |

## Repository layout

```text
src/_setup.py           Corrected workload cost model and candidate settings
src/optimizer.py        Encoding, evaluation, selection, crossover, mutation
src/fast_sort.py        Accelerated nondominated sorting
src/run_baselines.py    A1 and A2
src/run_experiment.py   A3 and FULL
src/original/           Supporting cost-model and baseline modules
results/                Archived fronts, run trajectories and rounded tables
report.py               Table and figure regeneration
requirements.txt        Python dependencies
```

The implementation is packaged from the recovered original experiment files. The runner's paths and CLI were adapted to this repository; the exact recorded HV threshold is used directly. Unused experiment entry points are excluded. Packaging checks: A1 and A2 fronts regenerated and matched the archived fronts; the A3/FULL smoke run and sorter checks completed; all 4,000 archived final chromosomes were evaluated with the regenerated cost tables and their nondominated fronts matched the archived results. Full 10-seed evolutionary runs were not rerun during packaging; archived runs are the source of the paper's results.
