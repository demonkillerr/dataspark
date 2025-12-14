"""
Spark module initialization.

Provides SparkSession factory and utilities for distributed processing.
"""

from .session import (
    SparkSessionFactory,
    get_spark_session,
    is_databricks,
    get_project_root,
)

__all__ = [
    "SparkSessionFactory",
    "get_spark_session",
    "is_databricks",
    "get_project_root",
]
