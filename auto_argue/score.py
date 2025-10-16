import json
import logging
import numpy as np
import pandas as pd
import random
import unicodedata

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set
from tqdm import tqdm

from auto_argue.utils import load_nugget_questions, JudgmentType
from auto_argue.judge import (
    JudgedReport,
    SentenceJudgments,
    CitedDocumentRelevanceJudgment,
    SentenceAnswersQuestionJudgment,
    SentenceAttestedJudgment,
    RequiresCitationJudgment,
    FirstInstanceJudgment,
)
from auto_argue.validation.nugget_data import AggregatorType, NuggetQuestion

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


SEED = 1337
random.seed(SEED)
np.random.seed(SEED)

#
# All the metrics output by the scoring script
#
OUTPUT_FIELD_ORDER = (
    # Total sentences in the report
    "sentences",
    # Total number of characters in the report
    "character_count",
    # Denominator for the sentence precision calculation
    "sentences_with_citations_or_requiring_citations",
    # Citation-bearing sentences where ALL citations are valid
    "correctly_cited_sentences",
    "first_instance_sentences_missing_citation",
    # Total nuggets in the report
    "nuggets",
    # Total nuggets in the report, weighted by their importance labels
    "nuggets_weighted",
    # Number of nuggets that were answered correctly
    "correct_nuggets",
    # Number of nuggets that were answered correctly, weighted by their importance labels
    "correct_nuggets_weighted",
    # Total citations in the report
    "citations",
    # Number of relevant citations in the report
    # (a citation is relevant iff it answers a question in the nugget bank)
    "relevant_citations",
    # Number of citations judged to support the sentence
    # they're attached to
    "supporting_citations",
    # Proportion of citations that are citations
    # to relevant documents
    "citation_relevance",
    # Proportion of citations that are judged to support
    # the sentence they're attached to
    "citation_support",
    # Proportion of sentences that either have or are judged
    # to require citations that are fully correctly cited
    # (i.e. all citations for that sentence support the sentence)
    "sentence_support",
    # Proportion of nuggets that were answered correctly
    "nugget_coverage",
    # Proportion of nuggets that were answered correctly,
    # weighted by their importance labels
    "nugget_coverage_weighted",
    # F1 over sentence_support and nugget_coverage
    "f1",
    # F1 over sentence_support and nugget_coverage_weighted
    "f1_weighted",
    # Median number of characters in a report over all topics
    "character_count_median",
    # Maximum number of characters in a report over all topics
    "character_count_max",
    # Citation relevance micro-averaged over all topics
    "citation_relevance_micro",
    # Citation relevance macro-averaged over all topics
    "citation_relevance_macro",
    # Citation support micro-averaged over all topics
    "citation_support_micro",
    # Citation support macro-averaged over all topics
    "citation_support_macro",
    # Sentence support micro-averaged over all topics
    "sentence_support_micro",
    # Sentence support macro-averaged over all topics
    "sentence_support_macro",
    # Nugget coverage micro-averaged over all topics
    "nugget_coverage_micro",
    # Nugget coverage macro-averaged over all topics
    "nugget_coverage_macro",
    # Weighted nugget coverage micro-averaged over all topics
    "nugget_coverage_weighted_micro",
    # Weighted nugget coverage macro-averaged over all topics
    "nugget_coverage_weighted_macro",
    # F1 over sentence_support_micro and nugget_coverage_micro
    "f1_micro",
    # F1 over sentence_support_macro and nugget_coverage_macro
    "f1_macro",
    # F1 over sentence_support_micro and nugget_coverage_weighted_micro
    "f1_weighted_micro",
    # F1 over sentence_support_macro and nugget_coverage_weighted_macro
    "f1_weighted_macro",
)


# For nuggets with importance labels, this is how
# they will be weighted in the nugget_coverage calculation
# (Labels not represented here are assumed to have a weight of 0.0)
DEFAULT_NUGGET_IMPORTANCE_WEIGHTS = {"vital": 2.0, "okay": 1.0}


def validate_sentence_judgments(segment: SentenceJudgments) -> bool:
    """Validate a set of ARGUE judgments for a sentence

    Args:
        segment: The SentenceJudgments object to validate

    Returns:
        bool: True if the segment is valid, False otherwise

    Raises:
        ValueError: If the segment contains unrecognized judgment types or if the counts of judgments do not match expectations
    """
    if len(segment.judgments) == 0:
        print(f"Found segment with no judgments! Segment: {segment.text}")
        return False
    num_citations_for_segment = len(segment.citations)
    num_requires_citation_judgments = 0
    requires_citation = None
    num_first_instance_judgments = 0
    num_citation_relevance_judgments = 0
    num_relevant_citations = 0
    num_irrelevant_citations = 0
    num_sentence_answers_question_judgments = 0
    num_sentence_answers_question_no_responses = 0
    num_sentence_attested_judgments = 0
    for judgment in segment.judgments:
        # Judgment types for segments WITH citations
        if isinstance(judgment, CitedDocumentRelevanceJudgment):
            num_citation_relevance_judgments += 1
            if judgment.response.is_relevant:
                num_relevant_citations += 1
            else:
                num_irrelevant_citations += 1
        elif isinstance(judgment, SentenceAnswersQuestionJudgment):
            num_sentence_answers_question_judgments += 1
            if not judgment.response.matched_nuggets:
                num_sentence_answers_question_no_responses += 1
        elif isinstance(judgment, SentenceAttestedJudgment):
            num_sentence_attested_judgments += 1

        # Judgment types for segments WITHOUT citations
        elif isinstance(judgment, RequiresCitationJudgment):
            num_requires_citation_judgments += 1
            requires_citation = judgment.response.requires_citation
        elif isinstance(judgment, FirstInstanceJudgment):
            num_first_instance_judgments += 1

        # Error on unrecognized judgment types
        else:
            raise ValueError(
                f"Judgment of unrecognized class {judgment.__class__} in segment: {segment.text}"
            )

    # Number of CITED_DOCUMENT_RELEVANCE judgments must match the number of citations
    if num_citation_relevance_judgments != num_citations_for_segment:
        print(
            f"Found segment with {num_citations_for_segment} citations but "
            + f"{num_citation_relevance_judgments} CITATION_RELEVANCE judgments! "
            + f"Segment: {segment.text}"
        )
        return False

    # Must have one SENTENCE_ANSWERS_QUESTION judgment for each relevant citation
    if num_sentence_answers_question_judgments != num_relevant_citations:
        print(
            f"Found segment with {num_relevant_citations} relevant citations but "
            + f"{num_sentence_answers_question_judgments} SENTENCE_ANSWERS_QUESTION judgments! "
            + f"Segment: {segment.text}"
        )
        return False

    if num_sentence_attested_judgments != (
        num_irrelevant_citations + num_relevant_citations
    ):
        print(
            f"The number of SENTENCE_ATTESTED judgments ({num_sentence_attested_judgments}) "
            + f"should be equal to the sum of relevant ({num_relevant_citations}) "
            + f"and irrelevant ({num_irrelevant_citations}) citations! "
        )
        return False

    # We should never have more than one REQUIRES_CITATION judgment per segment
    if num_requires_citation_judgments > 1:
        print(
            f"Found segment with multiple REQUIRES_CITATION judgments! Segment: {segment.text}"
        )
        return False

    # We should also never have more than one FIRST_INSTANCE judgment per segment
    if num_first_instance_judgments > 1:
        print(
            f"Found segment with multiple FIRST_INSTANCE judgments! Segment: {segment.text}"
        )
        return False

    # If the segment has citations, it SHOULD NOT have a REQUIRES_CITATION judgment or a FIRST_INSTANCE judgment
    if segment.citations:
        if num_requires_citation_judgments > 0:
            print(
                f"Found segment with citations AND a REQUIRES_CITATION judgment! Segment: {segment.text}"
            )
            return False
        elif num_first_instance_judgments > 0:
            print(
                f"Found segment with citations AND a FIRST_INSTANCE judgment! Segment: {segment.text}"
            )
            return False

    # If the segment has no citations, it MUST have a REQUIRES_CITATION judgment
    else:
        if num_requires_citation_judgments == 1:
            if requires_citation:
                # Segments deemed to require a citation should also have a FIRST_INSTANCE judgment
                if num_first_instance_judgments != 1:
                    print(
                        f"Found segment with no citations that had a REQUIRES_CITATION judgment "
                        + f"but no FIRST_INSTANCE judgment! Segment: {segment.text}"
                    )
                    return False
        else:
            print(
                f"Found segment with no citations and no REQUIRES_CITATION judgment! Segment: {segment.text}"
            )
            return False

    # Passed all the validation checks
    return True


def score(
    judgments_jsonl: Path,
    nuggets_path: Path,
    output_tsv: Path,
    topics: Iterable[str] = set(),
    run_ids: Iterable[str] = set(),
    validate: bool = True,
    penalize_missing_topics: bool = False,
    nugget_importance_weights: Dict[str, float] = DEFAULT_NUGGET_IMPORTANCE_WEIGHTS,
) -> None:
    """Score a judged ARGUE run

    Args:
        judgments_jsonl: Path to the JSONL file containing judged reports
        nuggets_path: Path to a file or directory containing nuggets
        output_tsv: Path to the output TSV file where scores will be saved
        topics: Optional set of topic IDs to filter the reports by
        run_ids: Optional set of run IDs to filter the reports by
        validate: Whether to validate the sentence judgments in the reports
        penalize_missing_topics: If True, penalizes runs that do not have results for
            all topics represented in the nuggets_path
        nugget_importance_weights: Weights for nugget importance labels in the
            nugget_coverage calculation

    Raises:
        ValueError: If no nuggets are found for the specified topic ID

    """

    assert (
        nuggets_path is not None
    ), "Must provide a path to a file or directory of nuggets"

    topics_in_runs = set()  # topics present in the judged runs
    unique_topics = set(topics)
    unique_run_ids = set(run_ids)
    judged_reports: List[JudgedReport] = []
    with open(judgments_jsonl, "r") as f:
        for line in f:
            judged_report: JudgedReport = JudgedReport.model_validate(json.loads(line))
            run_id = judged_report.report.metadata.run_id
            topic_id = judged_report.report.metadata.topic_id
            is_valid_report = True
            if unique_topics and topic_id not in unique_topics:
                is_valid_report = False
            if unique_run_ids and run_id not in unique_run_ids:
                is_valid_report = False
            if is_valid_report:
                judged_reports.append(judged_report)
            topics_in_runs.add(topic_id)

    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    try:
        nuggets: List[NuggetQuestion] = load_nugget_questions(
            nuggets_path, None, verbose=False
        )
        topics_in_nuggets = set(nugget.query_id for nugget in nuggets)
        topics_in_nuggets_but_not_in_runs = topics_in_nuggets - topics_in_runs
        topics_in_runs_but_not_in_nuggets = topics_in_runs - topics_in_nuggets
    except:
        raise ValueError(
            f"Failed to load nuggets from {nuggets_path}. "
            + "Ensure the path is correct and the file format is supported."
        )

    # Handle topics that are represented in the nugget bank
    # but not in any judged reports
    if penalize_missing_topics and topics_in_nuggets_but_not_in_runs:
        for topic_id in sorted(topics_in_nuggets_but_not_in_runs):
            # Most metrics are set to 0.0 for these topics
            logger.warning(
                f"Topic {topic_id} is missing from the judged reports. "
                + "Scores for this topic will be set to 0."
            )
            scores[run_id][topic_id] = {k: 0.0 for k in OUTPUT_FIELD_ORDER}

            # Load the nuggets for this topic
            nuggets: List[NuggetQuestion] = load_nugget_questions(
                nuggets_path, topic_id, verbose=False
            )
            nuggets: List[NuggetQuestion] = [
                n for n in nuggets if n.query_id == topic_id
            ]

            # importance weights associated with each nugget
            reference_nugget_importance: Dict[str, float] = {
                nugget.question: nugget_importance_weights.get(
                    nugget.importance, 0.0
                )  # Default to 0.0 if importance not found
                for nugget in nuggets
            }

            # if all nuggets have been given weights of 0.0,
            # this means weights weren't provided; set the default to 1.0
            if not any(reference_nugget_importance.values()):
                logger.warning(
                    f"No nugget importance weights found for topic_id={topic_id}, run_id={run_id}."
                )
                reference_nugget_importance = {
                    k: 1.0 for k in reference_nugget_importance.keys()
                }

            # Some statistics (those based on reference nugget counts)
            # need to be non-zero for correct micro-averaging
            scores[run_id][topic_id]["nuggets"] = len(nuggets)
            scores[run_id][topic_id]["nuggets_weighted"] = sum(
                reference_nugget_importance.values()
            )
            scores[run_id][topic_id]["character_count"] = 0

            scores[run_id]["all"]["nuggets"] += len(nuggets)
            scores[run_id]["all"]["nuggets_weighted"] += sum(
                reference_nugget_importance.values()
            )

    # Score the judged reports
    for judged_report in tqdm(judged_reports, desc="Scoring reports"):
        topic_id = judged_report.report.metadata.topic_id

        # Can't score this report
        if topic_id in topics_in_runs_but_not_in_nuggets:
            logger.warning(
                f"NO NUGGETS FOUND FOR topic_id={topic_id}, run_id={run_id}. "
                + "This report is unscorable and will be skipped."
            )
            continue

        run_id = judged_report.report.metadata.run_id
        report_nugget_questions = set()
        report_nugget_answers = defaultdict(set)

        nuggets: List[NuggetQuestion] = load_nugget_questions(
            nuggets_path, topic_id, verbose=False
        )
        nuggets: List[NuggetQuestion] = [n for n in nuggets if n.query_id == topic_id]

        # If we get here, we should always have nuggets for this topic
        assert len(nuggets) > 0, (
            f"No nuggets found for topic_id={topic_id}, run_id={run_id}. "
            + "Ensure the nuggets_path is correct and contains nuggets for this topic."
        )

        reference_nugget_questions = set(nugget.question for nugget in nuggets)
        reference_nugget_answers: Dict[str, Set[str]] = {
            nugget.question: {
                answer_obj.answer for answer_obj in (nugget.answers or {}).values()
            }
            for nugget in nuggets
            if nugget.answers is not None
        }
        # question text to aggregator
        reference_nugget_type: Dict[str, AggregatorType] = {
            nugget.question: nugget.aggregator_type or AggregatorType.OR
            for nugget in nuggets
        }
        # importance weights associated with each nugget
        reference_nugget_importance: Dict[str, float] = {
            nugget.question: nugget_importance_weights.get(
                nugget.importance, 0.0
            )  # Default to 0.0 if importance not found
            for nugget in nuggets
        }
        # if all nuggets have been given weights of 0.0,
        # this means weights weren't provided; set the default to 1.0
        if not any(reference_nugget_importance.values()):
            logger.warning(
                f"No nugget importance weights found for topic_id={topic_id}, run_id={run_id}."
            )
            reference_nugget_importance = {
                k: 1.0 for k in reference_nugget_importance.keys()
            }

        # Importance-weighted nugget count
        # (denominator for the weighted nugget coverage calculation)
        total_nugget_importance_weight = sum(reference_nugget_importance.values())

        scores[run_id]["all"]["sentences"] += len(judged_report.report.responses)
        scores[run_id][topic_id]["sentences"] = len(judged_report.report.responses)

        scores[run_id][topic_id]["character_count"] = sum(
            [
                len(unicodedata.normalize("NFKC", response.text))
                for response in judged_report.report.responses
            ]
        )

        for s_, sentence_judgments in enumerate(judged_report.sentence_judgments):
            if validate:
                assert validate_sentence_judgments(sentence_judgments)
            requires_citation = False
            is_first_instance = False
            supporting_citations = 0
            processed_judgments = 0
            for judgment in sentence_judgments.judgments:
                # Identify correctly answered nuggets
                judgment_type = judgment.judgment_type_id
                if judgment_type == JudgmentType.SENTENCE_ANSWERS_QUESTION:
                    processed_judgments += 1
                    for nugget in judgment.response.matched_nuggets:
                        assert (
                            # nugget.question in reference_nugget_questions
                            nugget["question_text"]
                            in reference_nugget_questions
                        ), f"Nugget question not in reference set: {nugget['question_text']}"
                        report_nugget_questions.add(nugget["question_text"])
                        report_nugget_answers[nugget["question_text"]] |= set(
                            nugget["matched_answer"]
                        )

                # Does this segment require a citation?
                if judgment_type == JudgmentType.REQUIRES_CITATION:
                    processed_judgments += 1
                    requires_citation = judgment.response.requires_citation

                # Identify segments that represent the first occurrence of
                # a particular statement ("first instance" segments)
                if judgment_type == JudgmentType.FIRST_INSTANCE:
                    processed_judgments += 1
                    is_first_instance = judgment.response.is_first_instance

                # Identify relevant citations
                if judgment_type == JudgmentType.CITED_DOCUMENT_RELEVANCE:
                    processed_judgments += 1
                    is_relevant = judgment.response.is_relevant
                    if is_relevant:
                        scores[run_id]["all"]["relevant_citations"] += 1
                        scores[run_id][topic_id]["relevant_citations"] += 1

                # Identify *correct* citations (ones that support the sentence)
                if judgment_type == JudgmentType.SENTENCE_ATTESTED:
                    processed_judgments += 1
                    is_attested = judgment.response.is_attested
                    if is_attested:
                        supporting_citations += 1
                        scores[run_id]["all"]["supporting_citations"] += 1
                        scores[run_id][topic_id]["supporting_citations"] += 1

            assert processed_judgments == len(sentence_judgments.judgments), (
                f"Processed {processed_judgments} judgments but segment has "
                + f"{len(sentence_judgments.judgments)} judgments"
            )

            # Tally the total number of citations for this segment
            scores[run_id]["all"]["citations"] += len(sentence_judgments.citations)
            scores[run_id][topic_id]["citations"] += len(sentence_judgments.citations)

            # Evaluate citations
            if sentence_judgments.citations:
                if len(sentence_judgments.citations) > 0:
                    scores[run_id]["all"][
                        "sentences_with_citations_or_requiring_citations"
                    ] += 1
                    scores[run_id][topic_id][
                        "sentences_with_citations_or_requiring_citations"
                    ] += 1

                # This segment has been correctly cited iff all its citations are
                # correct (=RELEVANT). Note that the question of whether a cited
                # document supports a provided nugget answer should ostensibly be
                # baked into the nugget recall calculation---filtering nugget questions
                # and answers based on those supported by the cited documents---but
                # this filtering is done only for the questions at the moment
                if supporting_citations == len(sentence_judgments.citations):
                    scores[run_id]["all"]["correctly_cited_sentences"] += 1
                    scores[run_id][topic_id]["correctly_cited_sentences"] += 1

            # If the segment has no citations, it may still require citations
            elif requires_citation:
                if is_first_instance:

                    # This is a first instance segment that requires a citation
                    scores[run_id]["all"][
                        "first_instance_sentences_missing_citation"
                    ] += 1
                    scores[run_id][topic_id][
                        "first_instance_sentences_missing_citation"
                    ] += 1

                    # Only first instance segments contribute
                    # to the denominator for sentence precision
                    scores[run_id]["all"][
                        "sentences_with_citations_or_requiring_citations"
                    ] += 1
                    scores[run_id][topic_id][
                        "sentences_with_citations_or_requiring_citations"
                    ] += 1

        # Of citations, provided, how many are relevant?
        assert (
            scores[run_id][topic_id]["relevant_citations"]
            <= scores[run_id][topic_id]["citations"]
        ), (
            f"Request {topic_id} has {scores[run_id][topic_id]['relevant_citations']} relevant citations "
            + f"and {scores[run_id][topic_id]['citations']} total citations"
        )
        scores[run_id][topic_id]["citation_relevance"] = scores[run_id][topic_id][
            "relevant_citations"
        ] / max(scores[run_id][topic_id]["citations"], 1)

        # Of citations provided, how many are correct?
        assert scores[run_id][topic_id]["supporting_citations"] <= max(
            scores[run_id][topic_id]["citations"], 1
        ), (
            f"Request {topic_id} has {scores[run_id][topic_id]['supporting_citations']} correct citations "
            + f"and {scores[run_id][topic_id]['citations']} total citations"
        )
        scores[run_id][topic_id]["citation_support"] = scores[run_id][topic_id][
            "supporting_citations"
        ] / max(scores[run_id][topic_id]["citations"], 1)

        # Of segments in the report, how many are fully correctly cited
        # (i.e. all citations for that segment support the segment)?
        assert (
            scores[run_id][topic_id]["sentences"] > 0
        ), f"Request {topic_id} has 0 segments"
        assert (
            scores[run_id][topic_id]["correctly_cited_sentences"]
            <= scores[run_id][topic_id][
                "sentences_with_citations_or_requiring_citations"
            ]
        ), (
            f"Request {topic_id} has {scores[run_id][topic_id]['correctly_cited_sentences']} correctly cited segments "
            + f"and {scores[run_id][topic_id]['segments']} total segments"
        )
        scores[run_id][topic_id]["sentence_support"] = scores[run_id][topic_id][
            "correctly_cited_sentences"
        ] / max(
            scores[run_id][topic_id]["sentences_with_citations_or_requiring_citations"],
            1,
        )

        # Nugget recall
        nugget_questions_correct = 0
        nugget_questions_correct_weighted = 0.0
        for q, a in report_nugget_answers.items():
            assert (
                q in reference_nugget_answers
            ), f"Nugget question {q} not found in reference nuggets for topic_id={topic_id}, run_id={run_id}. Reference_nugget_answers = {reference_nugget_answers}"

            reference_aggregator = reference_nugget_type[q] or AggregatorType.OR
            if (
                reference_aggregator == AggregatorType.AND
                and a == reference_nugget_answers[q]
            ):  # AND answers
                nugget_questions_correct += 1
                nugget_questions_correct_weighted += reference_nugget_importance[q]
            elif (
                reference_aggregator == AggregatorType.OR
                and a
                and a.issubset(reference_nugget_answers[q])
            ):  # OR answers
                nugget_questions_correct += 1
                nugget_questions_correct_weighted += reference_nugget_importance[q]
            elif (
                reference_aggregator != AggregatorType.AND
                and reference_aggregator != AggregatorType.OR
            ):
                raise TypeError(
                    f"AggregatorType {reference_aggregator} is not implemented. Only supporting AND and OR"
                )

        scores[run_id]["all"]["nuggets"] += len(reference_nugget_questions)
        scores[run_id]["all"]["nuggets_weighted"] += sum(
            reference_nugget_importance.values()
        )
        scores[run_id]["all"]["correct_nuggets"] += nugget_questions_correct
        scores[run_id]["all"][
            "correct_nuggets_weighted"
        ] += nugget_questions_correct_weighted

        scores[run_id][topic_id]["nuggets"] = float(len(reference_nugget_questions))
        scores[run_id][topic_id]["nuggets_weighted"] = float(
            sum(reference_nugget_importance.values())
        )
        scores[run_id][topic_id]["correct_nuggets"] = float(nugget_questions_correct)
        scores[run_id][topic_id]["correct_nuggets_weighted"] = float(
            nugget_questions_correct_weighted
        )
        scores[run_id][topic_id]["nugget_coverage"] = float(
            nugget_questions_correct / max(len(reference_nugget_questions), 1)
        )
        scores[run_id][topic_id]["nugget_coverage_weighted"] = float(
            nugget_questions_correct_weighted / max(total_nugget_importance_weight, 1)
        )

        # F1 combining sentence support and nugget recall
        if (
            scores[run_id][topic_id]["sentence_support"] == 0.0
            or scores[run_id][topic_id]["nugget_coverage"] == 0.0
        ):
            scores[run_id][topic_id]["f1"] = 0.0
        else:
            scores[run_id][topic_id]["f1"] = (
                2
                * (
                    scores[run_id][topic_id]["sentence_support"]
                    * scores[run_id][topic_id]["nugget_coverage"]
                )
                / (
                    scores[run_id][topic_id]["sentence_support"]
                    + scores[run_id][topic_id]["nugget_coverage"]
                )
            )

        # Weighted F1 combining sentence support and weighted nugget recall
        if (
            scores[run_id][topic_id]["sentence_support"] == 0.0
            or scores[run_id][topic_id]["nugget_coverage_weighted"] == 0.0
        ):
            scores[run_id][topic_id]["f1_weighted"] = 0.0
        else:
            scores[run_id][topic_id]["f1_weighted"] = (
                2
                * (
                    scores[run_id][topic_id]["sentence_support"]
                    * scores[run_id][topic_id]["nugget_coverage_weighted"]
                )
                / (
                    scores[run_id][topic_id]["sentence_support"]
                    + scores[run_id][topic_id]["nugget_coverage_weighted"]
                )
            )

    # Compute micro-, macro-averaged, and other aggregations scores across all topics
    for run_id in scores.keys():
        all_character_counts = [
            ss["character_count"]
            for topic_id, ss in scores[run_id].items()
            if topic_id != "all"
        ]
        scores[run_id]["all"]["character_count_median"] = np.median(
            all_character_counts
        )
        scores[run_id]["all"]["character_count_max"] = max(all_character_counts)

        scores[run_id]["all"]["citation_relevance_micro"] = scores[run_id]["all"][
            "relevant_citations"
        ] / max(scores[run_id]["all"]["citations"], 1)
        scores[run_id]["all"]["citation_support_micro"] = scores[run_id]["all"][
            "supporting_citations"
        ] / max(scores[run_id]["all"]["citations"], 1)
        scores[run_id]["all"]["sentence_support_micro"] = scores[run_id]["all"][
            "correctly_cited_sentences"
        ] / max(
            scores[run_id]["all"]["sentences_with_citations_or_requiring_citations"], 1
        )

        scores[run_id]["all"]["nugget_coverage_micro"] = scores[run_id]["all"][
            "correct_nuggets"
        ] / max(scores[run_id]["all"]["nuggets"], 1)
        scores[run_id]["all"]["nugget_coverage_weighted_micro"] = scores[run_id]["all"][
            "correct_nuggets_weighted"
        ] / max(scores[run_id]["all"]["nuggets_weighted"], 1)

        if (
            scores[run_id]["all"]["sentence_support_micro"] == 0.0
            or scores[run_id]["all"]["nugget_coverage_micro"] == 0.0
        ):
            scores[run_id]["all"]["f1_micro"] = 0.0
        else:
            scores[run_id]["all"]["f1_micro"] = (
                2
                * (
                    scores[run_id]["all"]["sentence_support_micro"]
                    * scores[run_id]["all"]["nugget_coverage_micro"]
                )
                / (
                    scores[run_id]["all"]["sentence_support_micro"]
                    + scores[run_id]["all"]["nugget_coverage_micro"]
                )
            )

        if (
            scores[run_id]["all"]["sentence_support_micro"] == 0.0
            or scores[run_id]["all"]["nugget_coverage_weighted_micro"] == 0.0
        ):
            scores[run_id]["all"]["f1_weighted_micro"] = 0.0
        else:
            scores[run_id]["all"]["f1_weighted_micro"] = (
                2
                * (
                    scores[run_id]["all"]["sentence_support_micro"]
                    * scores[run_id]["all"]["nugget_coverage_weighted_micro"]
                )
                / (
                    scores[run_id]["all"]["sentence_support_micro"]
                    + scores[run_id]["all"]["nugget_coverage_weighted_micro"]
                )
            )

        citation_relevance_per_run = []
        citation_support_per_run = []
        sentence_support_per_run = []
        nugget_coverage_per_run = []
        weighted_nugget_coverage_per_run = []
        f1_per_run = []
        f1_weighted_per_run = []
        # macro-average over all topics
        for topic_id in sorted(topics_in_nuggets):
            # Aggregate scores are computed further down
            if topic_id == "all":
                continue

            # If not penalizing missing topics, skip this topic
            if topic_id not in topics_in_runs and not penalize_missing_topics:
                continue

            citation_relevance_per_run.append(
                scores[run_id][topic_id]["relevant_citations"]
                / max(scores[run_id][topic_id]["citations"], 1)
            )
            citation_support_per_run.append(
                scores[run_id][topic_id]["supporting_citations"]
                / max(scores[run_id][topic_id]["citations"], 1)
            )
            sentence_support_per_run.append(
                scores[run_id][topic_id]["correctly_cited_sentences"]
                / max(
                    scores[run_id][topic_id][
                        "sentences_with_citations_or_requiring_citations"
                    ],
                    1,
                )
            )
            nugget_coverage_per_run.append(
                scores[run_id][topic_id]["correct_nuggets"]
                / max(scores[run_id][topic_id]["nuggets"], 1)
            )
            weighted_nugget_coverage_per_run.append(
                scores[run_id][topic_id]["correct_nuggets_weighted"]
                / max(scores[run_id][topic_id]["nuggets_weighted"], 1)
            )
            f1_per_run.append(scores[run_id][topic_id]["f1"])
            f1_weighted_per_run.append(scores[run_id][topic_id]["f1_weighted"])

        scores[run_id]["all"]["citation_relevance_macro"] = np.mean(
            citation_relevance_per_run
        )
        scores[run_id]["all"]["citation_support_macro"] = np.mean(
            citation_support_per_run
        )
        scores[run_id]["all"]["sentence_support_macro"] = np.mean(
            sentence_support_per_run
        )
        scores[run_id]["all"]["nugget_coverage_macro"] = np.mean(
            nugget_coverage_per_run
        )
        scores[run_id]["all"]["nugget_coverage_weighted_macro"] = np.mean(
            weighted_nugget_coverage_per_run
        )
        scores[run_id]["all"]["f1_macro"] = np.mean(f1_per_run)
        scores[run_id]["all"]["f1_weighted_macro"] = np.mean(f1_weighted_per_run)

        run_ids = []
        topic_ids = []
        metrics = []
        values = []
        for run_id, topics in sorted(scores.items()):
            ordered_topics = ["all"] + sorted(topics.keys() - {"all"})
            for topic_id in ordered_topics:
                scores_dict = topics[topic_id]
                for k in OUTPUT_FIELD_ORDER:
                    if k in scores_dict:
                        run_ids.append(run_id)
                        topic_ids.append(topic_id)
                        metrics.append(k)
                        values.append(scores_dict[k])

        scores_df = pd.DataFrame(
            {
                "run_id": run_ids,
                "request_id": topic_ids,
                "metric": metrics,
                "value": values,
            }
        )
        scores_df.to_csv(output_tsv, sep="\t", index=False)
