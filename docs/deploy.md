# Verification and deployment

## Local verification

On Linux x86-64, Python 3.12.16, a fresh virtual environment installed requirements.txt. The suite ran via `python -m pytest -q`. See [the test log](tests.txt). Coverage includes equal-time histories, duplicate removal, input bounds, column order, exclusion of labels, score parity, TreeSHAP additivity, threshold boundaries, confusion counts and Streamlit AppTest interactions. A separate headless Chromium session opened the running Streamlit server and captured all four pages. Mobile layouts and hosted performance have not been verified.

Two local training runs produced identical XGBoost model bytes, classification metrics and confusion counts. With single-thread OpenBLAS, the logistic validation cutoff differed by about 7.4e-15, so the full Parquet and JSON files were not byte-identical.

## Deploy a fork on Streamlit Community Cloud

1. Fork this repository and retain the artifacts and .streamlit directories.
2. Sign into [Streamlit Community Cloud](https://share.streamlit.io/) and authorize access to the new repository. Create an app from GitHub. Choose branch main, entry point app.py and Python 3.12 in Advanced settings. Use public visibility for a shared demo. No secrets are required.
3. Deploy and review the build logs. Open the generated URL in a signed-out browser. Verify 92,877 payments, the Night transfer scenario, explanations for P287630 and 3,658 false alerts at XGBoost cutoff 0.10 on All Q4. Add the verified URL to README.
4. If deployment fails, check that the cloud runtime supports the pinned CPU wheel and that artifact files are present at the repository root under artifacts/. Do not start training on app startup.

[Official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
