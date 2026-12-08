# Chicago Permit Delay Triage

**AI Layer 02 · Traditional Machine Learning**  
A permit manager has time to look into only a fixed number of cases. This demo replays the question: does a learned ranking flag more of the permits whose issuance eventually took over 30 calendar days than a historical permit-type rate or a first-in-first-out queue?

[Open the offline demo](docs/index.html) · [Benchmark totals](docs/results.json)

## Run locally

Python 3.12 and Node are used in verification. No API key is required.

```bash
pip install -r requirements.txt
OMP_NUM_THREADS=2 python project.py
python -m unittest -v
node test_dashboard.cjs
python -m http.server --directory docs 8000
```

Visit `http://localhost:8000`, or open `docs/index.html` directly. Use the capacity selector and download the weekly aggregates. The published replay works without fetching data or running the model in your browser. Rerun with `--refresh` to refresh the source; the source can backfill and revise records, so check the partition hashes in the report when comparing runs.

## Data contract

- Primary source: [City of Chicago Building Permits](https://data.cityofchicago.org/Buildings/Building-Permits/ydr8-5enu) and its [Socrata data endpoint](https://data.cityofchicago.org/resource/ydr8-5enu.json).
- Included row: city review start and issuance dates present, nonnegative duration at most 180 days, calculated and reported processing times agree, permit type present. The public table contains issued permits, so this is the cohort of **permits issued within 180 days**, not everyone who applied or an estimate of the entire pending backlog.
- Label: greater than 30 days from the published application review start to issuance. This analytical threshold is neither a statutory deadline nor a city service promise. Case-level addresses, descriptions, fees, identity fields and contact data are not downloaded; the row identifier is used locally for verification and tie breaks, and is excluded from the published outputs.
- Model features: recorded permit type and calendar at review start. Reported processing time and issuance date are labels only; recorded permit type may still differ from original routing and requires provenance validation before use.
- Chronological train/validation/test: validation starts 1 August 2024. Historical training windows end at least 180 days before the next split; no later-issued labels are used in training. Validation cases are also allowed at least 180 days before the January 2026 test cutoff. Refit on outcomes available through training cutoff and test on starts 1 January through 31 May 2026. No thresholds or coefficients tuned on test. The August 2024 cut leaves a meaningful time gap and does not use 2026 outcomes to select a policy.

## Compare policies

Choose model family by validation captures with 20 review slots each calendar week. Use the historical prior if boosting ties or loses. A fixed-capacity queue at 5, 10, 20, 35 or 50 slots ranks cases within their application-start week. This is a **weekly batch planning replay**: it assumes the week's cohort is known before allocating the weekly reviews and uses the first observed dates and permit IDs as deterministic ties. No downstream actions are taken.

Baselines: earliest available start first, and a shrinkage estimate of the historical over-30-day rate by permit type. Boosting uses permit type and calendar. Report average precision, ROC AUC, Brier score, captures, precision and recall. High precision alone does not establish fair allocation or improved service.

## Verified results

This run ingested 134,219 public permit records; 130,177 met the declared cohort contract. Validation selected gradient boosting (631 delayed cases flagged vs 546 for historical type rates at the same 980 review slots). The 2026 holdout contains 12,115 starts, of which 2,738 exceeded 30 days. At 20 slots per week (440 total slots):

| Queue policy | Delayed cases flagged | Precision | Recall |
|---|---:|---:|---:|
| First in, first out | 256 | 58.2% | 9.35% |
| Historical rates by permit type | 290 | 65.9% | 10.59% |
| Gradient boosting | 302 | 68.6% | 11.03% |

Holdout average precision was 0.597 for boosting vs 0.547 for the historical rate baseline; Brier scores were 0.126 and 0.127 respectively. The paired three-week block bootstrap interval for extra weekly captures, at 20 slots, was **−0.77 to +2.02** around a 0.55 point estimate, so the observed gain does not establish a reliable improvement. Retain the simpler queue pending prospective testing. Full weekly and scenario results are available in the demo and the machine-readable report.

## Boundaries and rollout

The queue restricts to eligible historic issued cases and tests ranking, not whether a review improves throughput. It excludes applications that never issue, exceed 180 days, or have inconsistent records. Because the source is not a versioned intake feed and permit type may be recorded after the start date, we would require an as-of municipal intake/decision feed, rolling evaluation, review with service owners, subgroup and workflow assessment, calibration verification, and a monitored shadow pilot before use. Never use the model to deny a permit or replace formal queue priorities.
