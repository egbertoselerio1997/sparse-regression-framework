# Estimating wastewater quality from hydraulic arrivals and returned laboratory assays

This analysis estimates biochemical oxygen demand and suspended solids at three locations in each of two operating wastewater treatment plants. Each plant has its own chronological calibration and evaluation. The hydraulic regression and its assay summaries are implemented in [returned_state.py](src/ismailia_lagoon_dynamics/returned_state.py).

## Reproduce the assessment

Clone this repository and run the following commands from its root in PowerShell on 64-bit Windows. Install uv first. The lockfile selects Python 3.12 and the benchmark uses a CPU with four available threads. Allow time for repeated model selection and the download of the pinned TabICLv2 checkpoint. The estimator verifies its SHA-256 before use. The raw input files, attribution and source identifiers accompany the code in [data](data/README.md).

~~~powershell
uv sync --frozen --python 3.12
$ckpt = Join-Path $env:TEMP 'ismailia-tabicl-regressor-v2-20260212.ckpt'
curl.exe -fLsS 'https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt' -o $ckpt
uv run --frozen python -m unittest discover -s tests/unit -v
uv run --frozen python -m ismailia_lagoon_dynamics.development data/raw/ismailia-v1.csv $ckpt --families tabicl
uv run --frozen python -m ismailia_lagoon_dynamics.article_evaluation predict --checkpoint $ckpt
uv run --frozen python -m ismailia_lagoon_dynamics.article_evaluation score
uv run --frozen python -m ismailia_lagoon_dynamics.article_evaluation profile --checkpoint $ckpt
uv run --frozen python -m ismailia_lagoon_dynamics.external_case
uv run --frozen python -m ismailia_lagoon_dynamics.external_case --profile
uv run --frozen python -m ismailia_lagoon_dynamics.tuned_comparison --checkpoint $ckpt
uv run --frozen python -m ismailia_lagoon_dynamics.assay_study develop
uv run --frozen python -m ismailia_lagoon_dynamics.assay_study assess
uv run --frozen python -m ismailia_lagoon_dynamics.pooling_study
uv run --frozen python -m ismailia_lagoon_dynamics.direct_benchmarks
uv run --frozen python -m ismailia_lagoon_dynamics.monitoring_assessment
uv run --frozen python -m ismailia_lagoon_dynamics.article_assets
~~~

The development command regenerates the TabICLv2 fold predictions needed for tuning. The frozen configuration in config/article_models.json initializes the inlet benchmarks. The assay and pooling studies select settings on earlier dates. The final assessment replays reporting delays on 489 later dates at Ismailia and 55 at the urban plant.

Results are written locally. In results/monitoring, holdout_scores.csv and external_scores.csv contain the final errors, and the corresponding baseline_scores files contain inlet benchmarks. The paired tables report uncertainty, the coefficient tables describe the fitted equations and the training time tables report machine-dependent timings. The artwork command creates vector PDFs in results/monitoring/figures in a clean checkout and writes final_solids_diagnostics.csv alongside the score tables.
