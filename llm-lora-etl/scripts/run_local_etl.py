#!/usr/bin/env python
"""
Local ETL Pipeline Runner

This script orchestrates the full Bronze → Silver → Gold ETL pipeline
for preparing LLM fine-tuning data. It can be run locally for development
or adapted for Databricks jobs.

Usage:
    python scripts/run_local_etl.py
    python scripts/run_local_etl.py --config configs/etl_config.yaml
    python scripts/run_local_etl.py --layer bronze  # Run only bronze layer
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import yaml

# Add src to path for imports
SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spark.session import get_spark_session, SparkSessionFactory
from etl.bronze import BronzeLayer
from etl.silver import SilverLayer
from etl.gold import GoldLayer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return {}
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from: {config_path}")
    return config


def resolve_paths(config: Dict[str, Any], project_root: Path) -> Dict[str, Any]:
    """
    Resolve relative paths to absolute paths.
    
    Args:
        config: Configuration dictionary
        project_root: Project root directory
        
    Returns:
        Configuration with resolved paths
    """
    paths = config.get("paths", {})
    
    resolved = {}
    for key, value in paths.items():
        if value and not Path(value).is_absolute():
            resolved[key] = str(project_root / value)
        else:
            resolved[key] = value
    
    config["paths"] = resolved
    return config


def ensure_directories(config: Dict[str, Any]) -> None:
    """
    Create necessary directories if they don't exist.
    
    Args:
        config: Configuration dictionary
    """
    paths = config.get("paths", {})
    
    directories = [
        paths.get("raw_data"),
        paths.get("bronze_table"),
        paths.get("silver_table"),
        paths.get("gold_table"),
        paths.get("output_dir"),
    ]
    
    for directory in directories:
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")


def run_bronze_layer(spark, config: Dict[str, Any]) -> None:
    """
    Execute the Bronze layer ETL.
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
    """
    paths = config.get("paths", {})
    bronze_config = config.get("bronze", {})
    
    bronze = BronzeLayer(
        spark=spark,
        input_path=paths.get("raw_data"),
        output_path=paths.get("bronze_table"),
        config=bronze_config
    )
    
    df = bronze.run(mode="overwrite")
    
    # Log statistics
    stats = bronze.get_stats()
    logger.info(f"Bronze layer stats: {stats}")


def run_silver_layer(spark, config: Dict[str, Any]) -> None:
    """
    Execute the Silver layer ETL.
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
    """
    paths = config.get("paths", {})
    silver_config = config.get("silver", {})
    
    silver = SilverLayer(
        spark=spark,
        input_path=paths.get("bronze_table"),
        output_path=paths.get("silver_table"),
        config=silver_config
    )
    
    df = silver.run(mode="overwrite")
    
    # Log statistics
    stats = silver.get_stats()
    logger.info(f"Silver layer stats: {stats}")


def run_gold_layer(spark, config: Dict[str, Any]) -> None:
    """
    Execute the Gold layer ETL.
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
    """
    paths = config.get("paths", {})
    gold_config = config.get("gold", {})
    export_config = config.get("export", {})
    
    # Determine export paths
    export_formats = export_config.get("formats", ["jsonl", "parquet"])
    jsonl_path = paths.get("export_jsonl") if "jsonl" in export_formats else None
    parquet_path = paths.get("export_parquet") if "parquet" in export_formats else None
    
    gold = GoldLayer(
        spark=spark,
        input_path=paths.get("silver_table"),
        output_path=paths.get("gold_table"),
        config=gold_config
    )
    
    df = gold.run(
        mode="overwrite",
        export_jsonl_path=jsonl_path,
        export_parquet_path=parquet_path
    )
    
    # Log statistics
    stats = gold.get_stats()
    logger.info(f"Gold layer stats: {stats}")


def run_full_pipeline(spark, config: Dict[str, Any]) -> None:
    """
    Execute the full ETL pipeline (Bronze → Silver → Gold).
    
    Args:
        spark: SparkSession
        config: Configuration dictionary
    """
    start_time = datetime.now()
    
    logger.info("=" * 70)
    logger.info("Starting LLM LoRA Fine-Tuning ETL Pipeline")
    logger.info("=" * 70)
    
    try:
        # Bronze Layer
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 1: Bronze Layer (Raw Ingestion)")
        logger.info("=" * 70)
        run_bronze_layer(spark, config)
        
        # Silver Layer
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 2: Silver Layer (Cleaning & Deduplication)")
        logger.info("=" * 70)
        run_silver_layer(spark, config)
        
        # Gold Layer
        logger.info("\n" + "=" * 70)
        logger.info("PHASE 3: Gold Layer (LoRA-Ready Formatting)")
        logger.info("=" * 70)
        run_gold_layer(spark, config)
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        logger.info("\n" + "=" * 70)
        logger.info("ETL Pipeline Completed Successfully!")
        logger.info(f"Total Duration: {duration}")
        logger.info("=" * 70)
        
        # Print output locations
        paths = config.get("paths", {})
        logger.info("\nOutput Locations:")
        logger.info(f"  Bronze Delta: {paths.get('bronze_table')}")
        logger.info(f"  Silver Delta: {paths.get('silver_table')}")
        logger.info(f"  Gold Delta:   {paths.get('gold_table')}")
        logger.info(f"  JSONL Export: {paths.get('export_jsonl')}")
        logger.info(f"  Parquet Export: {paths.get('export_parquet')}")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        raise


def main():
    """Main entry point for the ETL pipeline."""
    parser = argparse.ArgumentParser(
        description="LLM LoRA Fine-Tuning ETL Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/etl_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--layer",
        type=str,
        choices=["bronze", "silver", "gold", "all"],
        default="all",
        help="Which layer(s) to run"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    config_path = PROJECT_ROOT / args.config
    config = load_config(str(config_path))
    
    # Resolve paths
    config = resolve_paths(config, PROJECT_ROOT)
    
    # Ensure directories exist
    ensure_directories(config)
    
    # Get Spark configuration
    spark_config = config.get("spark", {})
    environment = config.get("environment", {}).get("name", "local")
    
    # Create Spark session
    spark = get_spark_session({
        "app_name": spark_config.get("app_name", "LLM-LoRA-ETL-Pipeline"),
        "master": spark_config.get("master", "local[*]"),
        "spark_config": spark_config.get("config", {}),
        "environment": environment
    })
    
    try:
        # Run requested layer(s)
        if args.layer == "bronze":
            run_bronze_layer(spark, config)
        elif args.layer == "silver":
            run_silver_layer(spark, config)
        elif args.layer == "gold":
            run_gold_layer(spark, config)
        else:
            run_full_pipeline(spark, config)
            
    finally:
        # Stop Spark session
        SparkSessionFactory.stop()


if __name__ == "__main__":
    main()
