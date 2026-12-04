# OPERA: learning from irregular time series when observations are dropped

Irregularly sampled time series are the product of two processes: the underlying dynamics `X`, and the
**observation process** `S` that decides when and which variables are recorded.

```
X  --S-->  O  --f_theta-->  Y
```

Models are usually trained and tested under the same `S`. OPERA is a training framework for the case in which `S`
changes at deployment and observations go missing. It leaves the backbone and its inference path unchanged.

## Main result

**OPERA is not built to win on complete recordings. Its lead over conventional (vanilla) training grows as more
observations are dropped.** A cell is one dataset × backbone pair with five paired seeds.

| random dropout | clean | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| forecasting cells won by OPERA (of 74) | 31 | 65 | 66 | 70 | 71 | 72 | 73 | **74** |
| classification cells won by OPERA (of 24) | 18 | 19 | 19 | 20 | 20 | 21 | 22 | **23** |
| MSE lower than vanilla, irregular backbones | 0.8% | 4.8% | 8.5% | 11.7% | 14.3% | 17.4% | 21.1% | **24.9%** |
| MSE lower than vanilla, regular-grid backbones | −6.5% | 61.5% | 71.4% | 76.3% | 79.2% | 81.1% | 81.7% | 80.4% |

Reproduce with `python scripts/count_wins.py`.

**Not established yet:** how much each component contributes (the ablation has one seed), and whether OPERA helps under
real shifts between hospitals or regions (the differences so far are within the seed standard deviation).

## Method

| component | idea | code |
|---|---|---|
| Observation-process augmentation | train on two views of each history, each with observations dropped in a different way | `src/observation/` |
| Privileged-observation distillation | a frozen teacher sees the full record of the *same history*; the student also learns from its predictions | `src/distillation/` |

The loss is `L_task + lambda_d * L_distill`. The teacher is the vanilla checkpoint of the same cell and is discarded
after training.

Hard observation-process mining (`src/mining/`) is an optional extension, not part of OPERA as reported in the paper.

> **Config names:** the paper's OPERA is `configs/distillation.yaml` (augmentation + distillation).
> `configs/opera.yaml` also turns on hard mining.

## Data and backbones

| task | datasets |
|---|---|
| Forecasting | PhysioNet, Activity, USHCN, CGMacros, NOAA ISD, VitalDB |
| Classification | P12, P19, PAM |

- **Irregular backbones:** GRU-D, GraFITi, t-PatchGNN, mTAND, Warpformer, CRU.
- **Regular-grid backbones**, reading the data through the QuITE embedding: iTransformer, PatchTST, TMix, DLinear, SegRNN.

## Running

```bash
pip install -r requirements.txt
python -m pytest tests -q

# One run
python scripts/train.py --config configs/baseline.yaml --seed 0

# Benchmark: vanilla first, because OPERA's teacher is the vanilla checkpoint of the same seed
python scripts/run_benchmark.py --stage A    # vanilla, seed 0
python scripts/run_benchmark.py --stage C    # OPERA,   seed 0
python scripts/run_benchmark.py --stage B    # vanilla, seeds 1-4
python scripts/run_benchmark.py --stage D    # OPERA,   seeds 1-4

# Re-score finished runs at increasing dropout, without retraining
python scripts/severity_sweep.py --glob 'results/raw/bench_*' --out results/sweep
```

By default `run_benchmark.py` runs iTransformer, PatchTST and TMix. Use `--backbones`, `--settings` and `--seeds` to choose others. Run one GPU job at a time on a small
card: contention once inflated an epoch from 96 s to 9,380 s.

The commands that regenerate the paper's tables and figures are in [`paper/README.md`](paper/README.md).

## Layout

| path | contents |
|---|---|
| `src/` | observation processes, models, distillation, mining, training, evaluation, datasets |
| `configs/` | one file per dataset and method, inheriting from `base.yaml` |
| `scripts/` | training, benchmark, severity sweep, tables and figures |
| `results/raw`, `results/raw_cls` | one folder per run |
| `results/sweep`, `results/sweep_cls` | scores at each dropout severity (forecasting, classification) |
| `results/aggregated` | tables computed from the runs |
| `paper/` | LaTeX source, the latest PDF, and the files to upload to Overleaf |
| `analysis/` | notebooks |
| `archive/` | the previous research direction and old paper versions |

## Documents

- [`PAPER_OVERVIEW.md`](PAPER_OVERVIEW.md) (Vietnamese): what each section of the paper says and claims, and what is left to do.
- [`OVERLEAF_UPDATE.md`](OVERLEAF_UPDATE.md) (Vietnamese): which files to upload to Overleaf.
- [`BENCHMARK_PROTOCOL.md`](BENCHMARK_PROTOCOL.md): the benchmark protocol.
