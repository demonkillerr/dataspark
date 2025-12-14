"""
Bronze Layer ETL Module

This module handles the raw data ingestion layer of the pipeline.
It reads raw text files and stores them as Delta Lake tables with
minimal transformation, preserving the original data for reprocessing.
"""

import os
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, TimestampType

from delta import DeltaTable

logger = logging.getLogger(__name__)


class BronzeLayer:
    """
    Bronze Layer: Raw Data Ingestion
    
    Responsibilities:
    - Read raw text files from source directory
    - Add ingestion metadata (timestamp, source file)
    - Write to Delta Lake in append mode
    - Preserve original data without transformation
    """
    
    # Schema for bronze table
    BRONZE_SCHEMA = StructType([
        StructField("value", StringType(), True),
        StructField("source_file", StringType(), True),
        StructField("ingest_ts", TimestampType(), True),
        StructField("file_format", StringType(), True),
    ])
    
    def __init__(
        self,
        spark: SparkSession,
        input_path: str,
        output_path: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the Bronze Layer processor.
        
        Args:
            spark: Active SparkSession
            input_path: Path to raw data directory
            output_path: Path for Bronze Delta table
            config: Optional configuration dictionary
        """
        self.spark = spark
        self.input_path = input_path
        self.output_path = output_path
        self.config = config or {}
        
        # Configuration options
        self.input_formats = self.config.get("input_formats", ["txt", "json", "jsonl"])
        self.merge_schema = self.config.get("merge_schema", True)
        self.partition_by = self.config.get("partition_by", None)
        
        logger.info(f"Bronze Layer initialized: {input_path} -> {output_path}")
    
    def read_text_files(self, file_format: str = "txt") -> DataFrame:
        """
        Read text files from the input directory.
        
        Args:
            file_format: File extension to read ('txt', 'json', 'jsonl')
            
        Returns:
            DataFrame with raw text content
        """
        input_pattern = os.path.join(self.input_path, f"*.{file_format}")
        logger.info(f"Reading files: {input_pattern}")
        
        if file_format == "txt":
            # Read as text, one record per file
            df = (
                self.spark.read
                .text(input_pattern, wholetext=True)
                .withColumnRenamed("value", "value")
            )
        elif file_format in ["json", "jsonl"]:
            # Read JSON/JSONL files
            df = (
                self.spark.read
                .option("multiline", file_format == "json")
                .json(input_pattern)
            )
            # If JSON has a 'text' field, use it as value
            if "text" in df.columns:
                df = df.withColumnRenamed("text", "value")
            elif "content" in df.columns:
                df = df.withColumnRenamed("content", "value")
            else:
                # Convert entire record to JSON string
                df = df.withColumn("value", F.to_json(F.struct("*")))
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        
        return df
    
    def add_ingestion_metadata(
        self,
        df: DataFrame,
        file_format: str
    ) -> DataFrame:
        """
        Add ingestion metadata columns to the DataFrame.
        
        Args:
            df: Input DataFrame
            file_format: Source file format
            
        Returns:
            DataFrame with metadata columns
        """
        ingest_timestamp = datetime.now()
        
        df = (
            df
            .withColumn("source_file", F.input_file_name())
            .withColumn("ingest_ts", F.lit(ingest_timestamp).cast(TimestampType()))
            .withColumn("file_format", F.lit(file_format))
        )
        
        # Ensure we have the expected columns
        if "value" not in df.columns:
            logger.warning("No 'value' column found, creating empty column")
            df = df.withColumn("value", F.lit(""))
        
        # Select only bronze schema columns
        df = df.select("value", "source_file", "ingest_ts", "file_format")
        
        return df
    
    def process_all_formats(self) -> DataFrame:
        """
        Process all supported file formats and union the results.
        
        Returns:
            Combined DataFrame from all file formats
        """
        dfs = []
        
        for fmt in self.input_formats:
            input_pattern = os.path.join(self.input_path, f"*.{fmt}")
            
            # Check if files exist for this format
            try:
                df = self.read_text_files(fmt)
                if df.count() > 0:
                    df = self.add_ingestion_metadata(df, fmt)
                    dfs.append(df)
                    logger.info(f"Processed {df.count()} records from *.{fmt} files")
            except Exception as e:
                logger.warning(f"No files found or error reading *.{fmt}: {e}")
                continue
        
        if not dfs:
            logger.warning("No data found in any format, creating empty DataFrame")
            return self.spark.createDataFrame([], self.BRONZE_SCHEMA)
        
        # Union all DataFrames
        result = dfs[0]
        for df in dfs[1:]:
            result = result.unionByName(df)
        
        return result
    
    def write_delta(self, df: DataFrame, mode: str = "append") -> None:
        """
        Write DataFrame to Delta Lake.
        
        Args:
            df: DataFrame to write
            mode: Write mode ('append', 'overwrite')
        """
        logger.info(f"Writing to Delta table: {self.output_path} (mode={mode})")
        
        writer = df.write.format("delta").mode(mode)
        
        # Apply partitioning if configured
        if self.partition_by:
            writer = writer.partitionBy(*self.partition_by)
        
        # Enable schema merge if configured
        if self.merge_schema:
            writer = writer.option("mergeSchema", "true")
        
        writer.save(self.output_path)
        
        record_count = df.count()
        logger.info(f"Successfully wrote {record_count} records to Bronze layer")
    
    def run(self, mode: str = "append") -> DataFrame:
        """
        Execute the Bronze layer ETL process.
        
        Args:
            mode: Write mode ('append', 'overwrite')
            
        Returns:
            Processed DataFrame
        """
        logger.info("=" * 60)
        logger.info("Starting Bronze Layer ETL")
        logger.info("=" * 60)
        
        # Process all file formats
        df = self.process_all_formats()
        
        # Write to Delta
        self.write_delta(df, mode)
        
        logger.info("Bronze Layer ETL completed successfully")
        
        return df
    
    def read_bronze_table(self) -> DataFrame:
        """
        Read the Bronze Delta table.
        
        Returns:
            DataFrame from Bronze table
        """
        return self.spark.read.format("delta").load(self.output_path)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Bronze table.
        
        Returns:
            Dictionary with table statistics
        """
        df = self.read_bronze_table()
        
        stats = {
            "total_records": df.count(),
            "file_formats": df.groupBy("file_format").count().collect(),
            "earliest_ingest": df.agg(F.min("ingest_ts")).collect()[0][0],
            "latest_ingest": df.agg(F.max("ingest_ts")).collect()[0][0],
        }
        
        return stats


def run_bronze_etl(
    spark: SparkSession,
    input_path: str,
    output_path: str,
    config: Optional[Dict[str, Any]] = None,
    mode: str = "append"
) -> DataFrame:
    """
    Convenience function to run the Bronze layer ETL.
    
    Args:
        spark: Active SparkSession
        input_path: Path to raw data directory
        output_path: Path for Bronze Delta table
        config: Optional configuration dictionary
        mode: Write mode ('append', 'overwrite')
        
    Returns:
        Processed DataFrame
    """
    bronze = BronzeLayer(spark, input_path, output_path, config)
    return bronze.run(mode)
