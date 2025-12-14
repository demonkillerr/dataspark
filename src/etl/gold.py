"""
Gold Layer ETL Module

This module handles the final transformation layer of the pipeline.
It reads from the Silver layer and produces LoRA-ready prompt-response
records formatted for training large language models.
"""

import logging
from typing import Optional, Dict, Any, List

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from delta import DeltaTable

logger = logging.getLogger(__name__)


class GoldLayer:
    """
    Gold Layer: LoRA-Ready Training Data
    
    Responsibilities:
    - Read from Silver Delta table
    - Apply prompt templates for LoRA fine-tuning
    - Format records for causal language modeling
    - Validate and filter final training examples
    - Export to training-ready formats (JSONL, Parquet)
    """
    
    # Default Alpaca-style prompt template
    DEFAULT_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{response}"""
    
    DEFAULT_COMPLETION_TEMPLATE = """### Instruction:
Continue the following text in a coherent and informative manner.

### Input:
{text}

### Response:
"""
    
    def __init__(
        self,
        spark: SparkSession,
        input_path: str,
        output_path: str,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the Gold Layer processor.
        
        Args:
            spark: Active SparkSession
            input_path: Path to Silver Delta table
            output_path: Path for Gold Delta table
            config: Optional configuration dictionary
        """
        self.spark = spark
        self.input_path = input_path
        self.output_path = output_path
        self.config = config or {}
        
        # Output format configuration
        self.output_format = self.config.get("output_format", "alpaca")
        
        # Template configuration
        prompt_config = self.config.get("prompt_template", {})
        self.instruction = prompt_config.get(
            "instruction",
            "Below is an instruction that describes a task. Write a response that appropriately completes the request."
        )
        self.template = prompt_config.get("format", self.DEFAULT_TEMPLATE)
        
        # Completion template for raw text
        completion_config = self.config.get("completion_template", {})
        self.completion_instruction = completion_config.get(
            "instruction",
            "Continue the following text in a coherent and informative manner."
        )
        self.completion_template = completion_config.get(
            "format",
            self.DEFAULT_COMPLETION_TEMPLATE
        )
        
        # Validation settings
        validation_config = self.config.get("validation", {})
        self.max_prompt_length = validation_config.get("max_prompt_length", 4096)
        self.require_non_empty = validation_config.get("require_non_empty_response", True)
        
        logger.info(f"Gold Layer initialized: {input_path} -> {output_path}")
        logger.info(f"Output format: {self.output_format}")
    
    def read_silver(self) -> DataFrame:
        """
        Read data from the Silver Delta table.
        
        Returns:
            DataFrame from Silver table
        """
        logger.info(f"Reading Silver table: {self.input_path}")
        return self.spark.read.format("delta").load(self.input_path)
    
    def format_alpaca_prompt(self, df: DataFrame) -> DataFrame:
        """
        Format records into Alpaca-style prompts.
        
        For datasets without explicit instruction/input/response splits,
        this creates a completion-style prompt from the raw text.
        
        Args:
            df: Input DataFrame with 'text' column
            
        Returns:
            DataFrame with formatted prompt fields
        """
        logger.info("Formatting records as Alpaca-style prompts")
        
        # Check if the data already has instruction/input/response structure
        has_structured = all(
            col in df.columns for col in ["instruction", "input", "response"]
        )
        
        if has_structured:
            logger.info("Using existing instruction/input/response structure")
            # Use existing structure
            df = df.withColumn(
                "prompt",
                F.concat(
                    F.lit("### Instruction:\n"),
                    F.col("instruction"),
                    F.lit("\n\n### Input:\n"),
                    F.coalesce(F.col("input"), F.lit("")),
                    F.lit("\n\n### Response:\n"),
                    F.col("response")
                )
            )
        else:
            logger.info("Creating completion-style prompts from text")
            # Create completion-style prompt from raw text
            # Split text into context and continuation for training
            df = self._create_completion_pairs(df)
        
        return df
    
    def _create_completion_pairs(self, df: DataFrame) -> DataFrame:
        """
        Create instruction/input/response pairs from raw text.
        
        Splits text at a natural point to create input-response pairs
        suitable for training continuation models.
        
        Args:
            df: Input DataFrame with 'text' column
            
        Returns:
            DataFrame with instruction, input, response, and prompt columns
        """
        # Add instruction column
        df = df.withColumn("instruction", F.lit(self.completion_instruction))
        
        # For raw text, we'll use the first portion as input
        # and the remainder as the expected response
        # Split at approximately 60% of the text
        
        # Calculate split position
        df = df.withColumn(
            "split_pos",
            (F.length(F.col("text")) * 0.6).cast("int")
        )
        
        # Find a good split point (end of sentence near split_pos)
        # Look for period, question mark, or exclamation near the split point
        df = df.withColumn(
            "input",
            F.expr("""
                CASE 
                    WHEN locate('. ', text, cast(split_pos * 0.8 as int)) > 0 
                         AND locate('. ', text, cast(split_pos * 0.8 as int)) < split_pos * 1.2
                    THEN substring(text, 1, locate('. ', text, cast(split_pos * 0.8 as int)))
                    ELSE substring(text, 1, split_pos)
                END
            """)
        )
        
        # Response is the remainder
        df = df.withColumn(
            "response",
            F.trim(F.expr("substring(text, length(input) + 1)"))
        )
        
        # Trim input
        df = df.withColumn("input", F.trim(F.col("input")))
        
        # Create the full prompt
        df = df.withColumn(
            "prompt",
            F.concat(
                F.lit("### Instruction:\n"),
                F.col("instruction"),
                F.lit("\n\n### Input:\n"),
                F.col("input"),
                F.lit("\n\n### Response:\n"),
                F.col("response")
            )
        )
        
        # Clean up temporary column
        df = df.drop("split_pos")
        
        return df
    
    def format_sharegpt_prompt(self, df: DataFrame) -> DataFrame:
        """
        Format records into ShareGPT conversation format.
        
        Args:
            df: Input DataFrame with 'text' column
            
        Returns:
            DataFrame with ShareGPT-style formatting
        """
        logger.info("Formatting records as ShareGPT-style conversations")
        
        # Create conversation structure
        df = df.withColumn("instruction", F.lit(self.completion_instruction))
        
        # Split for input/response
        df = df.withColumn(
            "split_pos",
            (F.length(F.col("text")) * 0.6).cast("int")
        )
        
        df = df.withColumn(
            "input",
            F.substring(F.col("text"), 1, F.col("split_pos"))
        )
        
        df = df.withColumn(
            "response",
            F.trim(F.substring(F.col("text"), F.col("split_pos") + 1, F.length(F.col("text"))))
        )
        
        # Create ShareGPT conversation format
        df = df.withColumn(
            "conversations",
            F.array(
                F.struct(
                    F.lit("human").alias("from"),
                    F.concat(F.col("instruction"), F.lit("\n\n"), F.col("input")).alias("value")
                ),
                F.struct(
                    F.lit("gpt").alias("from"),
                    F.col("response").alias("value")
                )
            )
        )
        
        # Create prompt as concatenated conversation
        df = df.withColumn(
            "prompt",
            F.concat(
                F.lit("Human: "),
                F.col("instruction"),
                F.lit("\n\n"),
                F.col("input"),
                F.lit("\n\nAssistant: "),
                F.col("response")
            )
        )
        
        df = df.drop("split_pos")
        
        return df
    
    def format_raw_prompt(self, df: DataFrame) -> DataFrame:
        """
        Keep text as-is for raw causal language modeling.
        
        Args:
            df: Input DataFrame with 'text' column
            
        Returns:
            DataFrame with prompt column (same as text)
        """
        logger.info("Using raw text format (no templating)")
        
        df = df.withColumn("prompt", F.col("text"))
        df = df.withColumn("instruction", F.lit(""))
        df = df.withColumn("input", F.col("text"))
        df = df.withColumn("response", F.lit(""))
        
        return df
    
    def apply_prompt_formatting(self, df: DataFrame) -> DataFrame:
        """
        Apply the appropriate prompt formatting based on configuration.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with formatted prompts
        """
        if self.output_format == "alpaca":
            return self.format_alpaca_prompt(df)
        elif self.output_format == "sharegpt":
            return self.format_sharegpt_prompt(df)
        elif self.output_format == "raw":
            return self.format_raw_prompt(df)
        else:
            logger.warning(f"Unknown format '{self.output_format}', using alpaca")
            return self.format_alpaca_prompt(df)
    
    def add_training_metadata(self, df: DataFrame) -> DataFrame:
        """
        Add metadata useful for training.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with training metadata
        """
        # Prompt length
        df = df.withColumn("prompt_length", F.length(F.col("prompt")))
        
        # Unique training ID
        df = df.withColumn(
            "training_id",
            F.sha2(F.concat(F.col("content_hash"), F.col("prompt")), 256)
        )
        
        return df
    
    def validate_records(self, df: DataFrame) -> DataFrame:
        """
        Validate and filter training records.
        
        Args:
            df: Input DataFrame with prompt column
            
        Returns:
            Validated DataFrame
        """
        initial_count = df.count()
        
        # Filter by prompt length
        df = df.filter(F.col("prompt_length") <= self.max_prompt_length)
        
        # Filter empty prompts
        df = df.filter(
            (F.col("prompt").isNotNull()) &
            (F.length(F.trim(F.col("prompt"))) > 0)
        )
        
        # Filter empty responses if required
        if self.require_non_empty and "response" in df.columns:
            df = df.filter(
                (F.col("response").isNotNull()) &
                (F.length(F.trim(F.col("response"))) > 0)
            )
        
        final_count = df.count()
        filtered = initial_count - final_count
        
        logger.info(
            f"Validation: {initial_count} -> {final_count} "
            f"(filtered {filtered} records)"
        )
        
        return df
    
    def select_gold_columns(self, df: DataFrame) -> DataFrame:
        """
        Select and order final Gold layer columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with Gold schema
        """
        # Core training columns
        gold_columns = [
            "training_id",
            "prompt",
            "instruction",
            "input",
            "response",
            "prompt_length",
            "content_hash",
        ]
        
        # Add conversations column for ShareGPT format
        if self.output_format == "sharegpt" and "conversations" in df.columns:
            gold_columns.append("conversations")
        
        # Only select columns that exist
        available_columns = [c for c in gold_columns if c in df.columns]
        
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
        logger.info(f"Successfully wrote {record_count} records to Gold layer")
    
    def export_jsonl(self, df: DataFrame, output_path: str) -> None:
        """
        Export DataFrame to JSONL format for training.
        
        Args:
            df: DataFrame to export
            output_path: Output file path
        """
        logger.info(f"Exporting to JSONL: {output_path}")
        
        # Select training columns
        export_columns = ["instruction", "input", "response"]
        if self.output_format == "sharegpt":
            export_columns = ["conversations"]
        elif self.output_format == "raw":
            export_columns = ["prompt"]
        
        available = [c for c in export_columns if c in df.columns]
        export_df = df.select(available)
        
        (
            export_df.coalesce(1)
            .write
            .mode("overwrite")
            .json(output_path)
        )
        
        logger.info(f"Exported {export_df.count()} records to JSONL")
    
    def export_parquet(self, df: DataFrame, output_path: str) -> None:
        """
        Export DataFrame to Parquet format for training.
        
        Args:
            df: DataFrame to export
            output_path: Output file path
        """
        logger.info(f"Exporting to Parquet: {output_path}")
        
        (
            df.write
            .mode("overwrite")
            .option("compression", "snappy")
            .parquet(output_path)
        )
        
        logger.info(f"Exported {df.count()} records to Parquet")
    
    def run(
        self,
        mode: str = "overwrite",
        export_jsonl_path: Optional[str] = None,
        export_parquet_path: Optional[str] = None
    ) -> DataFrame:
        """
        Execute the Gold layer ETL process.
        
        Args:
            mode: Write mode ('append', 'overwrite')
            export_jsonl_path: Optional path for JSONL export
            export_parquet_path: Optional path for Parquet export
            
        Returns:
            Processed DataFrame
        """
        logger.info("=" * 60)
        logger.info("Starting Gold Layer ETL")
        logger.info("=" * 60)
        
        # Read from Silver
        df = self.read_silver()
        initial_count = df.count()
        logger.info(f"Read {initial_count} records from Silver layer")
        
        # Apply transformations
        df = self.apply_prompt_formatting(df)
        df = self.add_training_metadata(df)
        df = self.validate_records(df)
        df = self.select_gold_columns(df)
        
        # Write to Delta
        self.write_delta(df, mode)
        
        # Export if paths provided
        if export_jsonl_path:
            self.export_jsonl(df, export_jsonl_path)
        
        if export_parquet_path:
            self.export_parquet(df, export_parquet_path)
        
        final_count = df.count()
        logger.info(
            f"Gold Layer ETL completed: {initial_count} -> {final_count} records"
        )
        
        return df
    
    def read_gold_table(self) -> DataFrame:
        """
        Read the Gold Delta table.
        
        Returns:
            DataFrame from Gold table
        """
        return self.spark.read.format("delta").load(self.output_path)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the Gold table.
        
        Returns:
            Dictionary with table statistics
        """
        df = self.read_gold_table()
        
        stats = {
            "total_records": df.count(),
            "output_format": self.output_format,
            "avg_prompt_length": df.agg(F.avg("prompt_length")).collect()[0][0],
            "min_prompt_length": df.agg(F.min("prompt_length")).collect()[0][0],
            "max_prompt_length": df.agg(F.max("prompt_length")).collect()[0][0],
        }
        
        return stats


def run_gold_etl(
    spark: SparkSession,
    input_path: str,
    output_path: str,
    config: Optional[Dict[str, Any]] = None,
    mode: str = "overwrite",
    export_jsonl_path: Optional[str] = None,
    export_parquet_path: Optional[str] = None
) -> DataFrame:
    """
    Convenience function to run the Gold layer ETL.
    
    Args:
        spark: Active SparkSession
        input_path: Path to Silver Delta table
        output_path: Path for Gold Delta table
        config: Optional configuration dictionary
        mode: Write mode ('append', 'overwrite')
        export_jsonl_path: Optional path for JSONL export
        export_parquet_path: Optional path for Parquet export
        
    Returns:
        Processed DataFrame
    """
    gold = GoldLayer(spark, input_path, output_path, config)
    return gold.run(mode, export_jsonl_path, export_parquet_path)
