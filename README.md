# Fraud Detection MLOps Project

Build a local, zero-budget fraud triage service that scores transactions, supports a configurable review threshold, and records how its decisions trade off fraud caught against legitimate transactions flagged.

## Scope

- **Dataset:** ULB Credit Card Fraud Detection (`creditcard.csv`), downloaded locally and kept out of Git. The [Kaggle source page](https://www.kaggle.com/mlg-ulb/creditcardfraud/) provides the CSV; the public [OpenML copy (dataset 43627)](https://www.openml.org/d/43627) is an alternative. Both are attributed to the ULB/Worldline collaboration and include `Time` for chronological splitting.
- **Target:** `Class` (`1` = fraud, `0` = legitimate).
- **Models:** a simple baseline, class-weighted models, and training-only resampling experiments such as SMOTE.
- **Tracking:** local MLflow runs and model registration.
- **Serving:** a FastAPI risk-scoring endpoint, runnable locally and packaged with Docker.
- **Monitoring:** local Evidently reports comparing a reference dataset with simulated incoming transactions.
- **Automation:** GitHub Actions for the lightweight repository workflow.

## Evaluation rules

1. Split transactions in time order into training, validation, and final test partitions.
2. Use average precision (AP) as the main precision-recall ranking metric. Also report precision, recall, and false-positive/false-negative counts at the selected threshold.
3. Choose the decision threshold on validation data. Do not use the final test partition to tune it.
4. Apply resampling only to training data and compare it with class-weighted approaches.
5. Report latency with the machine and request setup used; do not claim a result before measuring it.

The review threshold and any assumed review capacity will be configuration values, so the README can show the trade-off without presenting an invented business cost as fact.

## Zero-budget setup

Run training, MLflow, the API, and drift reports on the local computer. Keep the dataset and generated model artifacts out of Git. No credit card, cloud database, hosted model registry, or paid API is part of this workflow. GitHub Actions is optional. [GitHub documents standard hosted runners as free for public repositories](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). Private repositories have plan-dependent allowances. The checks can also be run locally.

## Day 1: data and baseline

- **Data:** 284,807 rows, 31 columns, 492 frauds (0.1727%), no missing cells, and 1,081 exact duplicate rows.
- **Split:** sorted by `Time`, with identical timestamps kept in the same partition. Train: 199,364 rows / 384 frauds; validation: 42,722 / 56; test: 42,721 / 52. No exact duplicate rows cross partitions.
- **First model:** class-weighted logistic regression with preprocessing inside a scikit-learn pipeline.
- **Validation baseline:** average precision (AP) 0.8393 at the model-ranking level. At the untuned 0.50 threshold: precision 5.31%, recall 92.86%, with 928 false positives and 4 false negatives.
- **Test set:** reserved for the Day 4 final evaluation.

The exact duplicates are retained. Keeping each timestamp group intact prevents identical rows from crossing the chronological split.

## Day 2: local experiments

Install the training dependencies in the project virtual environment, then run the experiment grid from PowerShell.

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -u -m scripts.run_experiments
```

The runner compares 18 configurations. Four use logistic regression, six use XGBoost with different depths and class weights, and eight use XGBoost with SMOTE. Preprocessing and SMOTE are fitted on the training partition only.

The runner ranks models by validation average precision. For each model, it chooses a score threshold that catches as many validation frauds as possible within the review capacity. The default capacity is 0.5% of transactions and can be changed with `--review-fraction 0.01` for 1%. Tied scores stay together. The capacity is a demo assumption.

### Validation results

The leading configuration was XGBoost with depth 7 and no class weighting or SMOTE. It achieved average precision of 0.8590 on the validation partition. The class-weighted logistic baseline achieved 0.8393, and the best SMOTE configuration achieved 0.8571. These are validation results from 56 fraud cases.

The table shows how the review capacity changes decisions for the selected model. The threshold favors the fewest reviews when multiple thresholds catch the same number of frauds, so the actual review rate can be below the capacity.

| Maximum review capacity | Reviews | Fraud caught | False alerts | Fraud missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 0.1% | 42 | 41 | 1 | 15 | 97.6% | 73.2% |
| 0.2% | 75 | 48 | 27 | 8 | 64.0% | 85.7% |
| 0.5% | 124 | 50 | 74 | 6 | 40.3% | 89.3% |
| 1.0% | 415 | 51 | 364 | 5 | 12.3% | 91.1% |

The default threshold is approximately 0.00723. It is a model score cutoff selected on validation data. The Day 4 evaluation uses this fixed cutoff.

The completed experiment is `fraud-day2-76274b691b-289d2643-r0.005`. An earlier experiment remains in MLflow from before the model output signature was corrected. The `candidate` alias points to version 2, which records probability outputs.

Runs and model artifacts are stored locally in `mlflow.db` and `mlruns/`. The selected model is registered as `fraud-triage` with the `candidate` alias. The runner writes `artifacts/validation_summary.csv` and `artifacts/candidate.json` for the serving step. Repeating the command with the same data, code, package versions and capacity reuses completed runs.

Open the local MLflow interface from the project folder with

```powershell
.\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

Then visit [http://localhost:5000](http://localhost:5000).

## Day 3: local inference service

Export the registered candidate from the local MLflow database and build the image from the project folder.

```powershell
.\.venv\Scripts\python -m scripts.export_model
docker build -t fraud-triage:local .
docker run --rm -p 127.0.0.1:8000:8000 fraud-triage:local
```

The export contains the fitted preprocessing, XGBoost model, feature order, threshold and model version. The container loads the exported files at startup. The dataset and generated bundle remain outside Git. A fresh checkout needs the training runs and export before building this image.

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the API interface. The `POST /predict` endpoint accepts `Time`, `V1` through `V28`, and `Amount`. It returns a score, the review action, the threshold and the model version. `GET /health` reports the loaded model version.

In another PowerShell window, send a synthetic request and measure sequential HTTP latency.

```powershell
.\.venv\Scripts\python -m scripts.demo_request
.\.venv\Scripts\python -m scripts.benchmark_api --label docker --output reports/latency-docker.json
```

For a local process without Docker, run `.\.venv\Scripts\python -m uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000` from the project folder after exporting.

The ULB dataset contains anonymized PCA features. A caller needs the same feature representation used during training. The demo request uses synthetic values to show the API format.

### Local Docker latency

The Docker image ran on Windows 11 with 12 logical CPUs. The benchmark sent 200 sequential synthetic HTTP requests after 20 warmup requests. It measured the full round trip, including JSON encoding and decoding.

| Mean | P50 | P95 | P99 |
|---:|---:|---:|---:|
| 18.161 ms | 14.595 ms | 36.147 ms | 41.911 ms |

These numbers describe this computer and request setup. The [benchmark report](reports/latency-docker.json) records the environment and measurement details.

## Day 4: drift monitoring, CI and final evaluation

Install the local monitoring and development dependencies in the project environment. The commands below assume the Day 2 model and Day 3 bundle already exist.

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-serving.txt -e ".[monitoring,dev]"
.\.venv\Scripts\python -m scripts.monitor_drift
```

The demo compares two disjoint 3,000-row samples from the training partition. It also creates a shifted copy of the incoming sample by multiplying `Amount` by three and adding 100, and shifting the four most important PCA features by four reference standard deviations. The elapsed `Time` field is excluded from drift comparison because it advances by design.

| Batch | Drifted features | Dataset drift |
|---|---:|---|
| Normal | 0 of 29 | No |
| Deliberately shifted | 5 of 29 | Yes |

The dataset alert threshold is 10% of monitored features. Evidently selects a feature-level method based on data type and sample size. For these batches, it used normalized Wasserstein distance with a 0.1 threshold. The [drift summary](reports/drift-summary.json) records the results. Open `reports/drift-normal.html` or `reports/drift-shifted.html` locally for feature plots. Full HTML and JSON reports stay out of Git.

To compare actual incoming batches, supply two CSV files containing numeric `V1` through `V28` and `Amount` columns. Labels are optional.

```powershell
.\.venv\Scripts\python -m scripts.monitor_drift --reference reference.csv --current incoming.csv --drift-share 0.10
```

This writes local reports to `reports/incoming/`. Run it on each collected batch to monitor over time. Drift indicates a distribution change. Confirm any effect on fraud detection using fresh labels when they become available.

### Final holdout

The frozen `fraud-triage` version 2 scored 42,721 chronological holdout transactions, including 52 fraud cases. The threshold of 0.00723256 came from validation.

| Average precision | Precision | Recall | Reviews | False alerts | Fraud missed |
|---:|---:|---:|---:|---:|---:|
| 0.7448 | 38.1% | 76.9% | 105 | 65 | 12 |

The model caught 40 frauds. Validation AP was 0.8590. The lower holdout AP and the small number of fraud cases warrant caution when estimating future performance. The [final evaluation report](reports/final-evaluation.json) records the fixed threshold, dataset hash and confusion counts.

`python -m scripts.evaluate_holdout` creates the report once and refuses to overwrite it. Preserve the report and keep subsequent tuning on validation data.

### Data-free CI

The [GitHub Actions workflow](.github/workflows/ci.yml) runs Ruff, four synthetic tests and a Docker build on pushes and pull requests. It generates a small synthetic model for the build. The real dataset, MLflow database and trained candidate are unnecessary for CI.

Run the same checks locally with the serving and development dependencies.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-serving.txt -e ".[dev]"
.\.venv\Scripts\python -m ruff check .
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m scripts.create_demo_bundle
docker build --build-arg MODEL_DIR=artifacts/ci-serving -t fraud-triage:ci .
```

The synthetic image is for CI only. The default Docker build uses the exported candidate from Day 3.

## Build sequence

1. Download and inspect the dataset; confirm the time ordering and class distribution.
2. Create preprocessing and time-based splits, then record a baseline.
3. Add the reproducible experiment pipeline and compare 15–20 runs in MLflow.
4. Select a model and threshold using validation results, then register the candidate.
5. Export the candidate and expose it through FastAPI.
6. Package and measure the local service with Docker.
7. Add drift reporting, GitHub Actions, final test evaluation and results documentation.

The sections above record the measured results and the local reproduction commands.

## Triage Studio dashboard

The responsive dashboard presents the saved holdout results, validation trade-offs, local latency measurements, drift reports and pipeline milestones. Its live scoring form sends synthetic transactions to the FastAPI model. The dashboard labels historical measurements and demonstration batches explicitly.

The hosted demo is at [Triage Studio](https://triage-studio.vercel.app). The [Render API health endpoint](https://fraud-triage-api.onrender.com/health) reports the deployed model version. Verify the hosted connection with `node scripts/check_deployment.mjs`.

For local development, start the API with the exported model and then run the frontend.

```powershell
docker run --rm -p 127.0.0.1:8000:8000 fraud-triage:local
npm ci
npm run dev
```

Open the URL printed by Vite. The development proxy forwards `/api` requests to the local API on port 8000. The dashboard can also be built and tested in Docker.

```powershell
docker build -f Dockerfile.frontend -t triage-studio:preview .
docker run --rm -p 127.0.0.1:4173:4173 -e LOCAL_API_URL=http://host.docker.internal:8000 triage-studio:preview
```

The frontend preview is available at [http://127.0.0.1:4173](http://127.0.0.1:4173). Run `npm test` for the API relay tests and `npm run build` for the production frontend build.

### Deploy the portfolio demo

The Vercel project hosts the Vite dashboard and two serverless routes. Render hosts the Dockerized FastAPI service. The `deploy/model/` directory contains the exported model bundle required to run the hosted service. The raw dataset and MLflow database remain local.

1. Connect the GitHub repository to Render and create a Blueprint from `render.yaml`, or create a Docker web service using `Dockerfile.render` with the Free instance type. Check that `/health` returns the model version.
2. Import the same repository into Vercel as a Vite project. Use the Hobby plan for a personal, non-commercial portfolio.
3. Set `RENDER_API_URL` in the Vercel project to the Render service URL, such as `https://your-service.onrender.com`, then deploy or redeploy.
4. Open the Vercel site and use Live scoring to try both synthetic examples.

Render Free services can spin down after 15 idle minutes. The first request may take about a minute while the service starts. Free hosting has usage limits. See [Render Free](https://render.com/docs/free) and [Vercel Hobby](https://vercel.com/docs/plans/hobby).

The dashboard reports are snapshots. To update the hosted model, export the new candidate, copy the three serving files into `deploy/model/`, regenerate the synthetic examples with `python -m scripts.generate_dashboard_examples`, and update the published reports before redeploying.
