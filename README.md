# FNUG

**Factor-Neutral Update Gating for Anchored Option Hedging**<br>
[ACM ICAIF 2026](https://doi.org/10.1145/3858063.3858697) · [arXiv](https://arxiv.org/abs/2612.30542) · [Baselines](results/analysis/e1008_final_main_cell_metrics.csv) · [Figures](#reproduce-figures)

FNUG uses option quotes to adjust a classical hedge while keeping delta and vega nearly unchanged.

[![Left, an illustration of position changes that preserve delta and vega. Right, each pair compares normalized losses over the same five trading days, labeled by start date. The second panel compares each strategy’s own worst 5%.](docs/assets/fnug-overview.gif)](docs/assets/fnug-overview.gif)

In the primary SPX test, FNUG lost less than LSDeltaVega in all seven of their shared worst periods. FNUG’s CVaR₉₅ was 0.0945 (**16.9% lower than LSDeltaVega**). The gap to IVGrid-HedgeSet was [not statistically significant](results/analysis/e1008_primary_moving_block_bootstrap.csv).

## Model and data

The released main specification is the budgeted FNUG policy selected under a
validation excess-CVaR95 budget of 0.008. It uses a latent quote-set state,
an always-active LSDeltaVega anchor, residual scale 0.10, trust gate
initialization -1.0, trust penalty 0.003, and factor-neutral residual
projection.

Raw SPX option quote data and model checkpoints are not redistributed. The
repository keeps derived analysis tables and figure files needed to reproduce
the included analyses.

## Contents

- `src/fnug.py`: training, evaluation, baseline, and selector code.
- `src/plot_fnug.py`: regenerates the released figures from the analysis files.
- `configs/fnug_main.json`: released budgeted FNUG configuration.
- `configs/ablation_no_factorneutral.json`,
  `configs/ablation_no_trustgate.json`, and
  `configs/ablation_no_auxrisk.json`: ablation configurations.
- `configs/modern_baselines.json`, `configs/qiao_residual_ls.json`, and
  `configs/hard_ls_only.json`: comparator configurations.
- `results/analysis/e1008_final_*.csv`: final combined metrics,
  episode panel, heatmap values, reductions, and paired-bootstrap summaries.
- `results/analysis/e1008_ablation_*.csv`: ATM-call, 2 bps, three-seed
  ablation summaries and bootstrap outputs.
- `results/analysis/e1008_ivgrid_matched_cell_summary.csv`: matched IVGrid
  summary for the released artifact.
- `results/analysis/e1008_primary_moving_block_bootstrap.csv`: paired
  moving-block bootstrap summary for the primary CVaR95 comparisons.
- `results/figures/`: CSV, PDF, and PNG outputs for the released figures.
- `scripts/rebuild_e1008_final_analysis.py` and
  `scripts/rebuild_e1008_ablation.py`: rebuild the released analysis tables
  from source run outputs when those outputs are available.
- `scripts/run_e1008_moving_block_bootstrap.py`: recomputes the primary
  moving-block bootstrap summary from the released episode panel.
- `data/README.md`: raw data availability and expected local file layout.

## Reproduce Figures

The figures can be regenerated from the released derived results:

```bash
pip install -r requirements.txt
python src/plot_fnug.py --input results --outdir results/figures_rebuilt
```

Expected outputs:

- `figure2_tail_loss_survival.{pdf,png}`
- `figure3_paired_excess_loss_vs_ls.{pdf,png}`
- `figure4_cost_seed_robustness_heatmap.{pdf,png}`
- `figure5_residual_diagnostics.{pdf,png}`

## Rebuild Analysis Tables

If source run outputs are available, rebuild the released analysis files
with:

```bash
python scripts/rebuild_e1008_final_analysis.py --root <local-results-root> --outdir results/analysis
python scripts/rebuild_e1008_ablation.py --root <local-results-root> --outdir results/analysis
```

The checked-in CSV files under `results/analysis/` are the released derived
outputs for this artifact.

## Additional Robustness Analyses

The aggregate comparison across 27 settings and the component comparison under
a common validation selection rule are released under
[`results/analysis/e1011_robustness/`](results/analysis/e1011_robustness/README.md).
This directory documents the validation score and fixed weights and includes
the derived inputs and outputs needed to recompute the two additional tables.

From the repository root:

```bash
python scripts/run_e1011_grid_mbb.py --validate --run
python scripts/run_e1011_matched_selection.py
```

These commands use the released validation summaries and normalized episode
losses. They do not require raw option quotes or model checkpoints and do not
retrain models. The original released main results remain unchanged.

## Raw Data

Raw option-chain data are not redistributed because they are subject to
data-licensing restrictions. To rerun training or evaluation from raw data,
place the required parquet files in a local data directory and set:

```bash
export FNUG_DATA_DIR=/path/to/raw/option/data
```

On Windows PowerShell:

```powershell
$env:FNUG_DATA_DIR="<path-to-raw-option-data>"
```

## License

The original software and accompanying software documentation are licensed under the [MIT License](LICENSE). The license does not grant rights to third-party data, dependencies, paper content, or other materials subject to separate terms. Data access and redistribution remain subject to the applicable source licenses.
