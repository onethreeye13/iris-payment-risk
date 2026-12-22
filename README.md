# Iris · Payment Fraud Detection & Risk Analytics

**[Launch the live demo ↗](https://iris-payment-risk.streamlit.app/)** · Synthetic payments · No local installation required

**How can a model rank payments well and still miss every fraud case in December?** Iris is a Streamlit application for investigating that question on simulated SEPA transfers. It combines a searchable ledger, live XGBoost inference, TreeSHAP explanations and an interactive review queue experiment.

![Iris dashboard with Q4 payment volume, fraud trends and searchable ledger](docs/0.png)

## Run the app

Use Python 3.12 on Linux x86-64. The CPU wheel keeps the cloud install small. For native Windows or macOS change the package name from `xgboost-cpu` to `xgboost` at the same version, or use Linux under WSL. Native Windows and macOS are untested.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. Run all commands from the repository root. Open http://localhost:8501. The included artifacts support the full demo offline after installation. No secrets, training job or upstream account required.

## A two-minute walkthrough

1. **Risk overview** — compare November with December. Clear filters and search for P287630. The ledger uses anonymous display IDs.
2. **[Transaction simulator](docs/1.png)** — switch among Routine payment, Repeat transfer and Night transfer. Change the amount or recipient relationship, then select **Analyse payment**. The default scenario is scored immediately. Edits take effect on submit.
3. **[Explainability](docs/2.png)** — enter P287630 to compare one payment against typical feature contributions. Hover over the bars to inspect them.
4. **[Performance lab](docs/3.png)** — select XGBoost, compare October and December, then return to All Q4 and set the cutoff to 0.10. Watch the review queue grow. The comparison table stays fixed for reference.

## Benchmark

| Model | ROC AUC | PR AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | .8744 | .0351 | .0142 | .0723 | .0237 |
| Random forest | .6423 | .0429 | .2222 | .0236 | .0427 |
| XGBoost | .9064 | .0894 | .6250 | .0369 | .0696 |

Q4 2024 contains 92,877 payments including 678 fraud labels. The validation-selected XGBoost cutoff missed all 601 December positives. **Do not use Iris to authorize payments.** The [evaluation report](docs/report.md) explains this failure and the difference between PR AUC and AP.

## Reproduce the experiment

```bash
python train.py
python evaluate.py
python -m pytest -q
```

Training downloads a 299 MiB CSV over HTTPS if absent, verifies SHA-256, processes a fixed account cohort and replaces the demo artifacts. Restart Streamlit after retraining to clear cached resources. Use a local machine for training. Small numerical differences across builds can move scores near thresholds.

| Component | Responsibility |
|---|---|
| data.py | Pinned acquisition, cleaning and strictly historical features |
| risk.py | Shared feature contract, score bands, metrics and TreeSHAP |
| train.py | EDA, chronological split, model search, threshold selection, export |
| evaluate.py | Full curve integration, confusion counts and monthly diagnostics |
| artifacts/ | Native XGBoost model, evaluation scores in Parquet, JSON metrics and global importance |
| app.py, iris.css and charts.py | Streamlit session interactions and Plotly views |
| tests/ | Data, policy, inference and UI regression checks |

[Data card](docs/data.md) · [Validation and deployment](docs/deploy.md)

## Attribution

Original code is [MIT licensed](LICENSE). Gaurav Bajaj (2026), [SynSEPA](https://huggingface.co/datasets/EpiphanyTech/SynSEPA), SEPAGen, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled evaluation extract and summaries are modified, sampled and enriched with predictions. Retain this credit and licence link when sharing those materials. All transactions are synthetic. No employer records or private customer data were used.
