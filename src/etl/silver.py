"""
Silver Layer ETL Module

This module handles the data cleaning and deduplication layer of the pipeline.
It reads from the Bronze layer, applies text cleaning transformations,
removes duplicates, and outputs clean, standardized records.
"""

import logging
import hashlib
from typing import Optional, Dict, Any, List

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, IntegerType
from pyspark.sql.window import Window

from delta import DeltaTable

logger = logging.getLogger(__name__)


class SilverLayer:
    """
    Silver Layer: Data Cleaning & Deduplication
    
    Responsibilities:
    - Read from Bronze Delta table
    - Apply text cleaning transformations
    - Filter by text length constraints
    - Remove duplicate records
    - Write to Silver Delta table
    """
    
    def __init__(
        self,
        spark: SparkSession,
        input_path: str,
        output_path: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the Silver Layer processor.
        
        Args:
            spark: Active SparkSession
            input_path: Path to Bronze Delta table
            output_path: Path for Silver Delta table
            config: Optional configuration dictionary
        """
        self.spark = spark
        self.input_path = input_path
        self.output_path = output_path
        self.config = config or {}
        
        # Text length constraints
        self.min_text_length = self.config.get("min_text_length", 50)
        self.max_text_length = self.config.get("max_text_length", 8192)
        
        # Deduplication settings
        self.deduplicate = self.config.get("deduplicate", True)
        self.dedup_column = self.config.get("dedup_column", "content_hash")
        
        # Cleaning options
        cleaning_config = self.config.get("cleaning", {})
        self.normalize_whitespace = cleaning_config.get("normalize_whitespace", True)
        self.fix_unicode = cleaning_config.get("fix_unicode", True)
        self.remove_urls = cleaning_config.get("remove_urls", False)
        self.remove_emails = cleaning_config.get("remove_emails", False)
        self.lowercase = cleaning_config.get("lowercase", False)
        self.strip_html = cleaning_config.get("strip_html", True)
        
        logger.info(f"Silver Layer initialized: {input_path} -> {output_path}")
    
    def read_bronze(self) -> DataFrame:
        """
        Read data from the Bronze Delta table.
        
        Returns:
            DataFrame from Bronze table
        """
        logger.info(f"Reading Bronze table: {self.input_path}")
        return self.spark.read.format("delta").load(self.input_path)
    
    def clean_text(self, df: DataFrame) -> DataFrame:
        """
        Apply text cleaning transformations.
        
        Args:
            df: Input DataFrame with 'value' column
            
        Returns:
            DataFrame with cleaned 'text' column
        """
        logger.info("Applying text cleaning transformations")
        
        # Start with the raw value
        df = df.withColumn("text", F.col("value"))
        
        # Normalize whitespace: replace multiple spaces/newlines with single space
        if self.normalize_whitespace:
            df = df.withColumn(
                "text",
                F.regexp_replace(F.col("text"), r"\s+", " ")
            )
            df = df.withColumn("text", F.trim(F.col("text")))
        
        # Strip HTML tags
        if self.strip_html:
            df = df.withColumn(
                "text",
                F.regexp_replace(F.col("text"), r"<[^>]+>", " ")
            )
        
        # Remove URLs
        if self.remove_urls:
            df = df.withColumn(
                "text",
                F.regexp_replace(
                    F.col("text"),
                    r"https?://\S+|www\.\S+",
                    ""
                )
            )
        
        # Remove email addresses
        if self.remove_emails:
            df = df.withColumn(
                "text",
                F.regexp_replace(
                    F.col("text"),
                    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
                    ""
                )
            )
        
        # Convert to lowercase
        if self.lowercase:
            df = df.withColumn("text", F.lower(F.col("text")))
        
        # Final trim
        df = df.withColumn("text", F.trim(F.col("text")))
        
        return df
    
    def add_text_metrics(self, df: DataFrame) -> DataFrame:
        """
        Add text analysis metrics.
        
        Args:
            df: Input DataFrame with 'text' column
            
        Returns:
            DataFrame with added metrics columns
        """
        logger.info("Computing text metrics")
        
        # Text length
        df = df.withColumn("text_length", F.length(F.col("text")))
        
        # Word count
        df = df.withColumn(
            "word_count",
            F.size(F.split(F.col("text"), r"\s+"))
        )
        
        # Content hash for deduplication
        df = df.withColumn(
            "content_hash",
            F.sha2(F.col("text"), 256)
        )
        
        return df
    
    def filter_by_length(self, df: DataFrame) -> DataFrame:
        """
        Filter records by text length constraints.
        
        Args:
            df: Input DataFrame with 'text_length' column
            
        Returns:
            Filtered DataFrame
        """
        initial_count = df.count()
        
        df = df.filter(
            (F.col("text_length") >= self.min_text_length) &
            (F.col("text_length") <= self.max_text_length) &
            (F.col("text").isNotNull()) &
            (F.col("text") != "")
        )
        
        final_count = df.count()
        filtered_count = initial_count - final_count
        
        logger.info(
            f"Length filter: {initial_count} -> {final_count} "
            f"(removed {filtered_count} records)"
        )
        
        return df
    
    def remove_duplicates(self, df: DataFrame) -> DataFrame:
        """
        Remove duplicate records based on content hash.
        
        Args:
            df: Input DataFrame with dedup column
            
        Returns:
            Deduplicated DataFrame
        """
        if not self.deduplicate:
            logger.info("Deduplication disabled, skipping")
            return df
        
        initial_count = df.count()
        
        # Use window function to keep first occurrence
        window = Window.partitionBy(self.dedup_column).orderBy(F.col("ingest_ts").asc())
        
        df = (
            df
            .withColumn("row_num", F.row_number().over(window))
            .filter(F.col("row_num") == 1)
            .drop("row_num")
        )
        
        final_count = df.count()
        duplicate_count = initial_count - final_count
        
        logger.info(
            f"Deduplication: {initial_count} -> {final_count} "
            f"(removed {duplicate_count} duplicates)"
        )
        
        return df
    
    def select_silver_columns(self, df: DataFrame) -> DataFrame:
        """
        Select and order final Silver layer columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with Silver schema
        """
        silver_columns = [
            "text",
            "text_length",
            "word_count",
            "content_hash",
            "source_file",
            "ingest_ts",
        ]
        
        # Only select columns that exist
        available_columns = [c for c in silver_columns if c in df.columns]
        
        return df.select(available_columns)
    
    def write_delta(self, df: DataFrame, mode: str = "overwrite") -> None:
        """
        Write DataFrame to Delta Lake.
        
        Args:
            df: DataFrame to write
            mode: Write mode ('append', 'overwrite')
        """
        logger.info(f"Writing to Delta table: {self.output_path} (mode={mode})")
        
        (
            df.write
            .format("delta")
            .mode(mode)
            .option("mergeSchema", "true")
            .save(self.output_path)
        )
        
        record_count = df.count()
        logger.info(f"Successfully wrote {record_count} records to Silver layer")
    
    def run(self, mode: str = "overwrite") -> DataFrame:
        """
        Execute the Silver layer ETL process.
        
        Args:
            mode: Write mode ('append', 'overwrite')
            
        Returns:
            Processed DataFrame
        """
        logger.info("=" * 60)
        logger.info("Starting Silver Layer ETL")
        logger.info("=" * 60)
        
        # Read from Bronze
        df = self.read_bronze()
        initial_count = df.count()
        logger.info(f"Read {initial_count} records from Bronze layer")
        
        # Apply transformations
        df = self.clean_text(df)
        df = self.add_text_metrics(df)
        df = self.filter_by_length(df)
        df = self.remove_duplicates(df)
        df = self.select_silver_columns(df)
        
        # Write to Delta
        self.write_delta(df, mode)
        
        final_count = df.count()
        logger.info(
            f"Silver Layer ETL completed: {initial_count} -> {final_count} records"
        )
        
        return df
    
    def read_silver_table(self) -> DataFrame:
        """
        Read the Silver Delta table.
        
        Returns:
            DataFrame from Silver table
        """
        return self.spark.read.format("delta").load(self.output_path)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Silver table.
        
        Returns:
            Dictionary with table statistics
        """
        df = self.read_silver_table()
        
        stats = {
            "total_records": df.count(),
            "unique_hashes": df.select("content_hash").distinct().count(),
            "avg_text_length": df.agg(F.avg("text_length")).collect()[0][0],
            "min_text_length": df.agg(F.min("text_length")).collect()[0][0],
            "max_text_length": df.agg(F.max("text_length")).collect()[0][0],
            "avg_word_count": df.agg(F.avg("word_count")).collect()[0][0],
        }
        
        return stats


def run_silver_etl(
    spark: SparkSession,
    input_path: str,
    output_path: str,
    config: Optional[Dict[str, Any]] = None,
    mode: str = "overwrite"
) -> DataFrame:
    """
    Convenience function to run the Silver layer ETL.
    
    Args:
        spark: Active SparkSession
        input_path: Path to Bronze Delta table
        output_path: Path for Silver Delta table
        config: Optional configuration dictionary
        mode: Write mode ('append', 'overwrite')
        
    Returns:
        Processed DataFrame
    """
    silver = SilverLayer(spark, input_path, output_path, config)
    return silver.run(mode)
