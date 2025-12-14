# LLM LoRA Fine-Tuning ETL Data Pipeline

[![PySpark](https://img.shields.io/badge/PySpark-3.5.0-orange)](https://spark.apache.org/)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-3.0.0-blue)](https://delta.io/)
[![Python](https://img.shields.io/badge/Python-3.9+-green)](https://python.org/)

A distributed ETL (Extract, Transform, Load) pipeline using PySpark and Delta Lake to prepare high-quality instruction–response datasets for LoRA fine-tuning of large language models.

## 🎯 Overview

This project implements a **Bronze / Silver / Gold** layered data architecture for processing raw text corpora into LoRA-ready training datasets. The pipeline is designed to be:

- **Scalable**: Handles large datasets using distributed Spark processing
- **Reproducible**: Deterministic transformations with Delta Lake ACID guarantees
- **Portable**: Runs locally or on Databricks with minimal changes

## 🏗️ Architecture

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

## 📁 Project Structure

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

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Add Raw Data

Place your raw text files (`.txt`, `.json`, `.jsonl`) in the `data/raw/` directory.

### 3. Configure Pipeline

Edit `configs/etl_config.yaml` to customize:
- Input/output paths
- Text length thresholds
- Prompt templates

### 4. Run Pipeline

```bash
python scripts/run_local_etl.py
```

### 5. Access Output

- Delta tables: `delta/bronze/`, `delta/silver/`, `delta/gold/`
- Export files: `output/` (JSONL/Parquet)

## 📊 Data Layers

| Layer | Purpose | Storage |
|-------|---------|---------|
| **Bronze** | Raw ingestion, append-only | Delta Lake |
| **Silver** | Cleaned, deduplicated | Delta Lake |
| **Gold** | LoRA-ready prompt formatting | Delta Lake |

## ⚙️ Configuration

See `configs/etl_config.yaml` for all options:

```yaml
etl:
  min_text_length: 50
  max_text_length: 4096
  deduplicate: true

prompt_template:
  instruction: "Below is an instruction. Write a response."
  format: "{instruction}\n\n### Input:\n{input}\n\n### Response:\n{response}"
```

## 🔄 Databricks Compatibility

| Local | Databricks |
|-------|------------|
| Local Spark session | Managed cluster |
| Local filesystem | S3 / ADLS / GCS |
| Python scripts | Databricks Jobs |
| Delta directories | Managed Delta tables |

## 📝 License

MIT License

## 🤝 Contributing

Contributions welcome! Please read the contributing guidelines first.
