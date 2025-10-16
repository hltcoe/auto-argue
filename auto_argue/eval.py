"""Command line interface for report evaluation.

This module provides the command-line interface for running report evaluations.
It handles:
1. Command line argument parsing
2. Input validation and error handling
3. Parallel processing of reports
4. Progress tracking and logging
5. Results saving
"""

import argparse
import json
import os
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from tqdm.asyncio import tqdm_asyncio

import sys
import logging

from .judge import evaluate_report, ModelProvider, Report, JudgedReport
from .prompts import ArguePromptConfig
from .score import score
from .utils import (
    load_jsonl,
    save_jsonl,
    truncate_report,
    NEUCLIR_LOOKUP,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REPORT_MAX_CHARS,
)

from rag_run_validator import validate, ValidationError

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def _file_exist(fn: str) -> Path:
    """Check if a file exists and return its Path.
    Args:
        fn: The file path to check
    Returns:
        Path object of the file if it exists
    Raises:
        FileNotFoundError: If the file does not exist
    """
    if Path(fn).exists():
        return Path(fn)
    raise FileNotFoundError(f"File not found: {fn}")


async def process_report(
    report: Report,
    nuggets_file: Path,
    collection_ids: List[str],
    collection_dir: Path = NEUCLIR_LOOKUP,
    prompt_config: ArguePromptConfig = ArguePromptConfig(),
    do_nugget_alignment_check: bool = False,
    always_check_all_nuggets: bool = False,
    provider: str = ModelProvider.HLTCOE_LOCAL,
    model_name: Optional[str] = None,
    disable_cache: bool = False,
    verbose: bool = False,
) -> Union[JudgedReport, Dict[str, Any]]:
    """Process a single report with error handling.

    Args:
        report: The report to process
        collection_ids: List of collection IDs to use for citation lookups
        collection_dir: Directory containing the collection(s)
        nuggets_file: Path to the nuggets file
        prompt_config: The prompt configuration to use
        do_nugget_alignment_check: Check which documents support which nuggets
            by querying a model, rather than via lookup on annotations.
        provider: The model provider to use
        model_name: Optional specific model name
        disable_cache: Whether to disable caching for the LLM API
        verbose: Whether to enable verbose logging

    Returns:
        The evaluation results or None if processing failed

    Note:
        This function wraps evaluate_report with additional validation
        and error handling suitable for batch processing.
    """
    run_id = report.metadata.run_id
    topic_id = report.metadata.topic_id
    try:
        logger.info(f"Processing report for run_id={run_id} and topic_id={topic_id}")

        # Process the report with evaluate_report
        if verbose:
            logger.info(f"Starting evaluation for report {run_id}")
        result = await evaluate_report(
            report,
            nuggets_file,
            collection_ids,
            collection_dir=collection_dir,
            prompt_config=prompt_config,
            do_nugget_alignment_check=do_nugget_alignment_check,
            always_check_all_nuggets=always_check_all_nuggets,
            provider=provider,
            model_name=model_name,
            disable_cache=disable_cache,
            verbose=verbose,
        )

        if result is None:
            raise ValueError("Failed to evaluate report")

        if verbose:
            logger.info(f"Completed processing report {run_id}")
        return result
    except Exception as e:
        if verbose:
            logger.error(
                f"Error processing report for run_id={run_id} and topic_id={topic_id}: {str(e)}"
            )
            logger.debug("Stack trace:", exc_info=True)
        return {"error": str(e)}


async def judge_run(args, output_file: str) -> Optional[str]:
    """Judge a full run with ARGUE

    Args:
        args: command line arguments for evaluating the run
            (see argparse.ArgumentParser for details)
        output_file: Path to save the output JSONL file with judgments

    Returns:
        The path to the output file containing the judgments

    Raises:
        ValueError: If input files are invalid or empty
    """

    # Validate output directory
    logger.info("Setting up output directory...")
    Path(args.output_file_prefix).parent.mkdir(exist_ok=True, parents=True)

    # Load input data
    logger.info(f"Loading reports from {args.input_file}")
    try:
        reports = load_jsonl(args.input_file)
        validate(reports)

        if not reports:
            raise ValueError("Input file contains no reports")

        logger.info(f"Loaded {len(reports)} reports")

        # Convert to our internal Report format
        reports = [Report.model_validate(report) for report in reports]

    except (json.JSONDecodeError, ValidationError) as e:
        raise ValueError(f"Failed to parse input file {args.input_file}: {str(e)}")

    orig_num_reports = len(reports)
    if args.topics:
        topics = set(args.topics)
        reports = [report for report in reports if report.metadata.topic_id in topics]
        new_num_reports = len(reports)
        logger.info(
            f"Found {new_num_reports} of {orig_num_reports} reports that match the following topics: {', '.join(sorted(topics))}"
        )

    if args.truncate_reports:
        reports = [
            truncate_report(
                report,
                max_chars=DEFAULT_REPORT_MAX_CHARS,
                verbose=args.verbose,
            )
            for report in reports
        ]

    if args.prompt_config_file:
        # Load custom prompt configuration if provided
        try:
            with open(args.prompt_config_file, "r") as f:
                prompt_config = json.load(f)
            logger.info(
                f"Loaded custom prompt configuration from {args.prompt_config_file}"
            )
        except Exception as e:
            raise ValueError(f"Failed to load prompt configuration: {str(e)}")

        prompt_config = ArguePromptConfig(**prompt_config)
    else:
        # Use default prompt configuration
        prompt_config = ArguePromptConfig()

    logger.info(
        f"Processing {len(reports)} reports with maximum {int(os.environ.get('ARGUE_MAX_CONCURRENCY', DEFAULT_MAX_CONCURRENCY))} concurrent API calls"
    )
    results = []
    failed_reports = []

    if isinstance(args.collection, str):
        # If collection is a single string, convert to list
        collection_ids = [args.collection]
    else:
        # Ensure collection_ids is a list of strings
        collection_ids = [str(c) for c in args.collection]

    logger.info(f"Using collection directory: {args.collection_dir}")
    logger.info(f"Using collection IDs: {', '.join(collection_ids)}")

    future_to_report = [
        process_report(
            report,
            args.nuggets_file,
            collection_ids,
            collection_dir=args.collection_dir,
            prompt_config=prompt_config,
            do_nugget_alignment_check=args.do_nugget_alignment_check,
            always_check_all_nuggets=args.always_check_all_nuggets,
            provider=args.model_provider,
            model_name=args.model_name,
            disable_cache=args.disable_cache,
            verbose=args.verbose,
        )
        for report in reports
    ]

    raw_results = await tqdm_asyncio.gather(
        *future_to_report,
        desc="Processing reports",
    )

    for result, report in zip(raw_results, reports):
        if "error" not in result:
            results.append(result.model_dump(mode="json"))
        else:
            failed_reports.append(report)

    # Report summary
    logger.info("\nProcessing complete:")
    logger.info(f"- Successfully processed: {len(results)} reports")
    if failed_reports:
        logger.warning(f"- Failed to process: {len(failed_reports)} reports")

        # Save failed reports for debugging
        # TODO: enable specification of output directory
        failed_judgments_file = f"{args.output_file_prefix}.failed_judgments.jsonl"
        Path(failed_judgments_file).parent.mkdir(exist_ok=True, parents=True)
        logger.info(f"Saving failed reports to {failed_judgments_file}")
        failed_reports = [fr.model_dump(mode="json") for fr in failed_reports]
        save_jsonl(failed_reports, f"{args.output_file_prefix}.failed_judgments.jsonl")

    # Save successful results
    if results:
        logger.info(f"Saving successful results to {output_file}")
        save_jsonl(results, output_file)

        return output_file

    logger.warning("No successful results to save")

    # Exit with error if any reports failed
    if failed_reports:
        sys.exit(1)


def main():
    """Main entry point for the CLI.

    This function:
    1. Parses command line arguments
    2. Validates input files and settings
    3. Processes reports in parallel batches
    4. Saves results and handles errors
    """
    parser = argparse.ArgumentParser(
        description="Evaluate report sentences from JSONL file"
    )
    parser.add_argument("input_file", type=_file_exist, help="Path to input JSONL file")
    parser.add_argument(
        "nuggets_file",
        type=_file_exist,
        help="Path to nuggets file containing evaluation criteria",
    )
    parser.add_argument("output_file_prefix", type=str, help="Output file prefix.")
    parser.add_argument(
        "-a",
        "--actions",
        type=str,
        choices=["annotate", "score"],
        nargs="+",
        default=["annotate", "score"],
        help="Actions for the script to do.",
    )
    parser.add_argument(
        "-p",
        "--model-provider",
        type=str,
        choices=[
            "openai",
            "anthropic",
            "together",
            "huggingface",
            "huggingface_local",
            "hltcoe_local",
            "from_env",
        ],
        default="together",
        help="Model provider to use (default: together)",
    )
    parser.add_argument(
        "-P",
        "--prompt-config-file",
        type=_file_exist,
        help="Path to prompt configuration file (JSONL format)",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        type=str,
        help="Specific model name to use (defaults to provider-specific default)",
    )
    parser.add_argument(
        "-c",
        "--collection",
        nargs="+",
        default=["neuclir/1/zho", "neuclir/1/fas", "neuclir/1/rus"],
        help="Collections to get the document content",
    )
    parser.add_argument(
        "-C",
        "--collection-dir",
        type=Path,
        default=NEUCLIR_LOOKUP,
        help="Directory containing the collection(s)",
    )
    parser.add_argument(
        "-t",
        "--topics",
        nargs="*",
        help="Topic to filter reports by (default: all topics)",
    )
    parser.add_argument(
        "--validate-judgments",
        action="store_true",
        help="Whether to validate the judgment jsonl file",
    )
    parser.add_argument(
        "-R",
        "--rerun",
        action="store_true",
        help="Whether to rerun existing output files when scoring. ",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose logging"
    )
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        help="Whether to turn off LLM API server prompt caching",
    )
    parser.add_argument(
        "--truncate-reports",
        action="store_true",
        help="Whether to truncate reports to the maximum character limit",
    )
    parser.add_argument(
        "--penalize-missing-topics",
        action="store_true",
        help="Whether to penalize missing topics in scoring. If set, missing topics will receive a score of 0. If not set, missing topics will be skipped in scoring.",
    )
    parser.add_argument(
        "--do-nugget-alignment-check",
        action="store_true",
        default=True,
        help="Whether to check which documents support which nuggets by querying a model, rather than via lookup on annotations.",
    )
    parser.add_argument(
        "--always-check-all-nuggets",
        action="store_true",
        default=False,
        help="Check every nugget against each sentence, regardless of whether the nugget is attested by a document cited for that sentence (the default behavior).",
    )
    args = parser.parse_args()

    if args.topics is not None:
        topics_str = "_".join(sorted(args.topics))
        args.output_file_prefix = f"{args.output_file_prefix}_{topics_str}"

    # Set logging level based on verbosity
    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s"
        )
        logger.setLevel(logging.INFO)  # Set level to INFO so it's verbose
    else:
        logging.basicConfig(
            level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s"
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logger.setLevel(logging.WARNING)  # Set level to WARNING or higher

    judgment_file = f"{args.output_file_prefix}.judgments.jsonl"
    if "annotate" in args.actions and (not Path(judgment_file).exists() or args.rerun):
        asyncio.run(judge_run(args, judgment_file))

    if "score" in args.actions and judgment_file is not None:
        score_file = f"{args.output_file_prefix}.scores.tsv"
        score(
            judgments_jsonl=judgment_file,
            nuggets_path=args.nuggets_file,
            output_tsv=score_file,
            topics=args.topics or [],
            run_ids=[],
            validate=args.validate_judgments,
            penalize_missing_topics=args.penalize_missing_topics,
        )


if __name__ == "__main__":
    main()
