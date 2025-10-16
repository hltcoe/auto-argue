"""Auto-ARGUE: LLM-based implementation of the ARGUE framework for report generation evaluation.

This package provides tools for systematically evaluating AI-generated (or human-written)
reports based on citation usage, factual accuracy, and information coverage using the
ARGUE framework from Mayfield et al. (2024).

For more information, see:
- Auto-ARGUE paper: https://arxiv.org/abs/2509.26184
- ARGUE framework paper: https://arxiv.org/abs/2405.00982
- Documentation: https://github.com/hltcoe/auto-argue
"""

__version__ = "0.1.0"
__author__ = "William Walden, Marc Mason, Orion Weller, Laura Dietz, and others"
__license__ = "MIT"

# Core imports for convenience
from auto_argue.judge import (
    evaluate_report,
    JudgedReport,
    ModelProvider,
)
from auto_argue.score import score
from auto_argue.utils import (
    Report,
    ReportMetadata,
    ReportResponse,
    JudgmentType,
    load_jsonl,
    save_jsonl,
)

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    # Main evaluation functions
    "evaluate_report",
    "score",
    # Core classes
    "JudgedReport",
    "ModelProvider",
    "Report",
    "ReportMetadata",
    "ReportResponse",
    "JudgmentType",
    # Utility functions
    "load_jsonl",
    "save_jsonl",
]
