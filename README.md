# ClawHub Skill Ecosystem Analysis
[huggingface](https://huggingface.co/datasets/tomhu/ClawSkills) | [paper](./clawhub_skill_paper.pdf)

This repository contains a data-analysis and modeling pipeline for studying public skill ecosystems, with a focus on ClawHub / OpenClaw skills. The project covers four major directions:

- Crawling and normalizing skill metadata and content from ClawHub
- Descriptive analysis of the skill ecosystem, including popularity, temporal activity, and content structure
- Function-oriented clustering of skills, with separate processing for English and Chinese skills
- Safety analysis and submission-time risk prediction using only information available when a skill is published

The codebase is designed for empirical research on skill ecosystems, skill risk, and early-stage governance of public agent capability registries.

## Repository Overview

- [clawhub_crawler.py](clawhub_crawler.py): crawl and normalize ClawHub skill data
- [skill_risk_judge.py](skill_risk_judge.py): risk inference and evaluation utilities
- [basic_information.py](basic_information.py): descriptive statistics and publication-style figures for ecosystem-level analysis
- [quality_filter_and_cluster.py](quality_filter_and_cluster.py): quality filtering and language-specific clustering
- [safety_analysis.py](safety_analysis.py): safety-oriented descriptive analysis
- [build_submission_risk_dataset.py](build_submission_risk_dataset.py): build the binary benchmark for submission-time risk prediction
- [train_submission_risk_model.py](train_submission_risk_model.py): baseline TF-IDF + structure binary classifier
- [benchmark_submission_risk_models.py](benchmark_submission_risk_models.py): benchmark multiple classical classifiers and ablations
- [train_submission_risk_embedding_mlp.py](train_submission_risk_embedding_mlp.py): embedding-based submission-time risk prediction with an MLP head

## Data Products

The repository currently contains several analysis outputs:

- [basic_full_data](basic_full_data): full-dataset ecosystem statistics, tables, and figures
- [quality_clustered](quality_clustered): quality-filtered bilingual clustering outputs
- [safety](safety): safety analysis outputs and summary tables
- [risk_submission_dataset](risk_submission_dataset): binary benchmark dataset for submission-time risk prediction
- [risk_submission_model](risk_submission_model): baseline binary classification results
- [risk_submission_benchmark](risk_submission_benchmark): multi-model benchmark and ablation results

## Current Dataset Snapshot

Based on the latest processed outputs in this repository:

- Full normalized dataset size: `26,502` skills
- Quality-filtered bilingual clustering set: `21,382` skills
- English skills after filtering: `17,499`
- Chinese skills after filtering: `3,882`

For submission-time risk prediction:

- Benchmark dataset size: `11010`, 5505 negative, 5505 positive
- Best full-feature classical model: logistic regression with `F1 = 0.7258` and `AUROC = 0.7895`

## Environment

The scripts are written in Python 3 and mainly rely on:

- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Some embedding-based experiments additionally require:

- `torch`
- `transformers`
- `accelerate`

A typical dependency installation looks like:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
pip install torch transformers accelerate
```

## Typical Workflow

### 1. Crawl and normalize ClawHub skills

```bash
python clawhub_crawler.py
```

This step produces normalized JSONL records under the project data directory.

### 2. Run ecosystem-level descriptive analysis

```bash
python basic_information.py
```

This generates summary tables and publication-style figures for:

- creation and update activity
- installs and popularity
- stars, downloads, comments, versions
- content structure
- rule-based functionality distribution
- unsupervised clustering
- risk counts and risk ratios across categories

Outputs are written to [basic_full_data](basic_full_data).

### 3. Filter low-quality skills and run bilingual clustering

```bash
python quality_filter_and_cluster.py
```

This pipeline:

- removes incomplete or low-information skills
- splits English and Chinese skills
- builds a concise function-oriented text representation from titles, summaries, and tags
- removes template-like tokens and stopwords
- applies TF-IDF + TruncatedSVD + KMeans clustering

Outputs are written to [quality_clustered](quality_clustered).

### 4. Run safety analysis

```bash
python safety_analysis.py
```

This script summarizes:

- risk label distribution
- reason code frequencies
- missing scan / moderation signals
- language-level risk rates
- feature-risk correlations
- owner concentration and temporal activity

Outputs are written to [safety](safety).

### 5. Build the submission-time risk prediction benchmark

```bash
python build_submission_risk_dataset.py \
  --input data/clawhub_all_normalized.jsonl \
  --output-dir risk_submission_dataset
```

This constructs a balanced binary dataset in which:

- positive samples are skills labeled as `suspicious` or `malicious` with retained reason codes
- negative samples are selected from `clean` skills using popularity-oriented priority rules

### 6. Train the baseline submission-time classifier

```bash
python train_submission_risk_model.py \
  --input risk_submission_dataset/submission_risk_binary.jsonl \
  --output-dir risk_submission_model
```

The baseline model uses:

- TF-IDF text features
- structured submission-time metadata features
- logistic regression with balanced class weights

### 7. Benchmark multiple classical models and ablations

```bash
python benchmark_submission_risk_models.py \
  --input risk_submission_dataset/submission_risk_binary.jsonl \
  --output-dir risk_submission_benchmark
```

The benchmark includes:

- 21 classifiers
- multiple feature families
- leave-one-component-out ablations over:
  - `name_text`
  - `summary_text`
  - `tags_text`
  - `changelog_text`
  - `file_paths_text`
  - `primary_doc_text`
  - structured numeric features

### 8. Train an embedding-based MLP classifier

```bash
python train_submission_risk_embedding_mlp.py \
  --input risk_submission_dataset/submission_risk_binary.jsonl \
  --output-dir risk_submission_embedding_mlp \
  --embedding-models qwen3-0.6b \
  --text-fields submission_text \
  --include-structure \
  --no-check
```

This script supports:

- modern embedding models
- GPU / multi-GPU embedding inference
- optional token-length precheck
- optional structured feature concatenation
- MLP-based downstream classification

## Main Research Questions Supported by This Repository

This repository is suitable for studying questions such as:

- How are public skills distributed across languages, functions, and popularity levels?
- How do English and Chinese skill ecosystems differ in functionality and specialization?
- What risk signals are observable from public skill metadata and content?
- Can we predict skill risk at submission time, before any downstream interaction occurs?
- Which parts of a skill submission are most informative for early-stage risk assessment?

## Output Structure

The analysis scripts generate:

- `summary.json` files for machine-readable summaries
- `README.md` files for human-readable reports in output folders
- `tables/*.csv` for paper-ready statistics
- `figures/*.png` and `figures/*.svg` for publication-quality plots

## Notes

- Clustering is performed separately for English and Chinese skills because tokenization behavior differs substantially across the two languages.
- The function clustering pipeline intentionally uses short functional descriptions rather than full long-form documentation to reduce template noise.
- Safety labels in the raw corpus depend on the platform-visible signals available during crawling; missing scan or moderation signals should not be interpreted as benign evidence.
- Submission-time risk prediction uses only information visible at publication time and does not depend on future interaction logs.


