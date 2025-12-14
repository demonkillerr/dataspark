# LLM LoRA Fine-Tuning ETL Data Pipeline

## PySpark → Databricks-Compatible

---

## 1. Project Overview

This project implements a distributed ETL (Extract, Transform, Load) pipeline using PySpark and Delta Lake to prepare high-quality instruction–response datasets for LoRA fine-tuning of large language models on a single GPU.

The pipeline focuses exclusively on the data engineering layer of the LLM fine-tuning workflow. No model training or inference is performed as part of this project.

The resulting dataset is structured to be directly consumable by PyTorch-based LoRA fine-tuning workflows and is fully portable to Databricks-managed Spark environments.

---

## 2. Problem Statement

Fine-tuning large language models using LoRA on a single GPU is highly sensitive to data quality and structure. Common challenges include:

- Large raw text corpora that do not fit in memory
- Inconsistent or noisy instruction formats
- Duplicate or low-quality samples
- Lack of reproducible data processing pipelines
- Difficulty scaling data preparation workflows

This project addresses these challenges by building a scalable, reproducible ETL pipeline that transforms raw text into clean, structured, LoRA-ready training examples.

---

## 3. Goals and Non-Goals

### Goals

- Build a Spark-based ETL pipeline for LLM fine-tuning data
- Use a Bronze / Silver / Gold layered architecture
- Store intermediate outputs as Delta Lake tables
- Produce LoRA-ready prompt–response records
- Ensure portability to Databricks ETL jobs
- Keep the pipeline runnable locally in under one day

### Non-Goals

- No model training or fine-tuning
- No GPU usage
- No tokenizer or token-level processing
- No hyperparameter tuning
- No evaluation or inference

---

## 4. Architecture Overview

```
Raw Text Files
      ↓
Bronze Layer (Raw Ingestion)
      ↓
Silver Layer (Cleaned & Deduplicated)
      ↓
Gold Layer (LoRA-Ready Prompt Formatting)
      ↓
Export (JSONL / Parquet for PyTorch)
```

---

## 5. Technology Stack

| Component | Purpose |
|-----------|---------|
| PySpark | Distributed data processing |
| Apache Spark | Execution engine |
| Delta Lake | ACID-compliant storage |
| YAML | Configuration management |
| JSONL / Parquet | Training data export |
| Databricks (target) | Production ETL platform |

---

## 6. Repository Structure

```
llm-lora-etl/
├── README.md
├── PROJECT.md
├── requirements.txt
├── configs/
│   └── etl_config.yaml
├── data/
│   └── raw/
├── delta/
│   ├── bronze/
│   ├── silver/
│   └── gold/
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── spark/
│   │   └── session.py
│   ├── etl/
│   │   ├── bronze.py
│   │   ├── silver.py
│   │   └── gold.py
│   └── utils/
│       └── text_cleaning.py
└── scripts/
    └── run_local_etl.py
```

---

## 7. Data Layer Definitions

### 7.1 Bronze Layer — Raw Ingestion

**Purpose:**
Preserve raw data exactly as ingested from source systems.

**Characteristics:**
- Append-only
- Minimal transformation
- Schema may evolve
- Used for reprocessing

**Stored As:** Delta Lake

**Example Fields:**
- `value` (raw text)
- `source_file` (origin filename)
- `ingest_ts` (timestamp)

### 7.2 Silver Layer — Cleaned & Standardized

**Purpose:**
Prepare clean, high-quality text suitable for LLM fine-tuning.

**Transformations:**
- Remove empty or very short samples
- Deduplicate records
- Normalize column names
- Optional language filtering
- Text normalization

**Stored As:** Delta Lake

**Example Fields:**
- `text` (cleaned content)
- `text_length` (character count)
- `content_hash` (for deduplication)

### 7.3 Gold Layer — LoRA-Ready Training Data

**Purpose:**
Produce structured prompt–response records optimized for LoRA fine-tuning.

**Transformations:**
- Apply consistent instruction templates
- Format records for causal language modeling
- Ensure one record per training example
- Add metadata for training

**Stored As:** Delta Lake

**Example Fields:**
- `prompt` (final formatted text)
- `instruction` (task instruction)
- `input` (context/input text)
- `response` (expected output)

---

## 8. LoRA-Specific Design Considerations

This pipeline is designed specifically for single-GPU LoRA fine-tuning, which imposes additional constraints:

- High signal-to-noise ratio in training data
- Consistent prompt formatting
- Avoidance of excessively long samples
- Lightweight, easy-to-shard output formats

The Gold layer output is intentionally compatible with common Hugging Face LoRA training scripts.

---

## 9. Configuration Management

Pipeline behavior is controlled via `etl_config.yaml`, including:

- Input/output paths
- Minimum text length thresholds
- Maximum text length limits
- Prompt templates
- Environment-specific overrides

This allows the same codebase to run locally or in Databricks with minimal changes.

---

## 10. Execution Instructions (Local)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python scripts/run_local_etl.py
```

### 3. Output

- Delta tables in `delta/`
- Training-ready JSONL or Parquet files in `output/`

---

## 11. Portability to Databricks

This project is intentionally structured to be Databricks-compatible:

| Local | Databricks |
|-------|------------|
| Local Spark session | Managed cluster |
| Local filesystem | S3 / ADLS / GCS |
| Python scripts | Databricks Jobs |
| Delta directories | Managed Delta tables |

No core ETL logic changes are required when migrating to Databricks.

---

## 12. Data Quality & Reliability

- Delta Lake provides ACID guarantees
- Bronze layer enables full reprocessing
- Clear separation of concerns across layers
- Deterministic transformations
- Content hashing for deduplication

---

## 13. Future Extensions (Out of Scope)

- Incremental ETL with CDC
- Token-length validation
- PII detection and removal
- Dataset balancing
- Automated data quality checks
- Integration with MLflow or Feature Store
- Multi-language support
- Advanced text quality scoring

---

## 14. Summary

This project demonstrates a production-oriented data engineering pipeline for LLM fine-tuning workloads. It applies modern Spark and Databricks ETL patterns to a realistic ML use case, emphasizing scalability, reproducibility, and clean separation between data preparation and model training.
