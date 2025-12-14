"""
Spark Session Factory Module

This module provides a configurable SparkSession factory that works both
locally and in Databricks environments. It handles Delta Lake configuration
and provides consistent session management across the pipeline.
"""

import os
import logging
from typing import Optional, Dict, Any

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


class SparkSessionFactory:
    """
    Factory class for creating and managing SparkSession instances.
    
    Supports both local development and Databricks production environments
    with automatic Delta Lake configuration.
    """
    
    _instance: Optional[SparkSession] = None
    
    @classmethod
    def get_or_create(
        cls,
        app_name: str = "LLM-LoRA-ETL-Pipeline",
        master: str = "local[*]",
        config: Optional[Dict[str, Any]] = None,
        environment: str = "local"
    ) -> SparkSession:
        """
        Get existing SparkSession or create a new one.
        
        Args:
            app_name: Name of the Spark application
            master: Spark master URL (ignored in Databricks)
            config: Additional Spark configurations
            environment: Execution environment ('local' or 'databricks')
            
        Returns:
            Configured SparkSession instance
        """
        if cls._instance is not None:
            return cls._instance
        
        logger.info(f"Creating new SparkSession for environment: {environment}")
        
        if environment == "databricks":
            cls._instance = cls._create_databricks_session()
        else:
            cls._instance = cls._create_local_session(app_name, master, config)
        
        return cls._instance
    
    @classmethod
    def _create_local_session(
        cls,
        app_name: str,
        master: str,
        config: Optional[Dict[str, Any]] = None
    ) -> SparkSession:
        """
        Create a local SparkSession with Delta Lake support.
        
        Args:
            app_name: Name of the Spark application
            master: Spark master URL
            config: Additional Spark configurations
            
        Returns:
            Configured SparkSession for local execution
        """
        builder = (
            SparkSession.builder
            .appName(app_name)
            .master(master)
        )
        
        # Default Delta Lake configurations
        default_config = {
            "spark.sql.extensions": "io.delta.sql.DeltaSparkSessionExtension",
            "spark.sql.catalog.spark_catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            "spark.driver.memory": "4g",
            "spark.executor.memory": "4g",
            "spark.sql.shuffle.partitions": "8",
            "spark.default.parallelism": "8",
            # Delta Lake optimizations
            "spark.databricks.delta.retentionDurationCheck.enabled": "false",
            "spark.databricks.delta.schema.autoMerge.enabled": "true",
        }
        
        # Merge with provided config
        if config:
            default_config.update(config)
        
        # Apply configurations
        for key, value in default_config.items():
            builder = builder.config(key, value)
        
        session = builder.getOrCreate()
        
        # Set log level
        session.sparkContext.setLogLevel("WARN")
        
        logger.info(f"Created local SparkSession: {app_name}")
        logger.info(f"Spark version: {session.version}")
        
        return session
    
    @classmethod
    def _create_databricks_session(cls) -> SparkSession:
        """
        Get the existing SparkSession in Databricks environment.
        
        In Databricks, SparkSession is pre-configured and available.
        
        Returns:
            Databricks-managed SparkSession
        """
        session = SparkSession.builder.getOrCreate()
        logger.info("Using Databricks-managed SparkSession")
        logger.info(f"Spark version: {session.version}")
        return session
    
    @classmethod
    def stop(cls) -> None:
        """Stop the current SparkSession and reset the singleton."""
        if cls._instance is not None:
            logger.info("Stopping SparkSession")
            cls._instance.stop()
            cls._instance = None


def get_spark_session(config: Optional[Dict[str, Any]] = None) -> SparkSession:
    """
    Convenience function to get a SparkSession.
    
    Args:
        config: Optional configuration dictionary with keys:
            - app_name: Application name
            - master: Spark master URL
            - spark_config: Spark configuration dict
            - environment: 'local' or 'databricks'
    
    Returns:
        Configured SparkSession
    """
    if config is None:
        config = {}
    
    return SparkSessionFactory.get_or_create(
        app_name=config.get("app_name", "LLM-LoRA-ETL-Pipeline"),
        master=config.get("master", "local[*]"),
        config=config.get("spark_config"),
        environment=config.get("environment", "local")
    )


def is_databricks() -> bool:
    """
    Check if running in Databricks environment.
    
    Returns:
        True if running in Databricks, False otherwise
    """
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_project_root() -> str:
    """
    Get the project root directory.
    
    Returns:
        Absolute path to the project root
    """
    # Navigate from src/spark/session.py to project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    return project_root
