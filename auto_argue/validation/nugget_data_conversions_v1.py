from pathlib import Path
from typing import Any, Dict
from auto_argue.validation.nugget_data import (
    AggregatorType,
    Creator,
    NuggetBank,
    NuggetQuestion,
    str_nugget_json,
    write_nugget_bank_json,
)
import json
import argparse


def convert_nugget_data_v1(root: Dict[str, Any], is_human: bool) -> NuggetBank:

    nugget_bank = NuggetBank(
        query_id=root["query_id"],
        title_query=root["query_text"],
        test_collection=root["test_collection"],
    )

    for nugget in root["items"]:
        nugget_new = NuggetQuestion.from_lazy(
            question_id=nugget["question_id"],
            question=nugget["question_text"]
            # , gold_answers=nugget['matched_answer']
            ,
            query_id=nugget["query_id"],
        )
        if "info" in nugget:
            info = nugget["info"]
            if "importance" in info:
                nugget_new.importance = info["importance"]
            if "aggregator_type" in info:
                aggregator_type = info["aggregator_type"]
                if aggregator_type.lower() == "or":
                    nugget_new.aggregator_type = AggregatorType.OR
                if aggregator_type.lower() == "and":
                    nugget_new.aggregator_type = AggregatorType.AND
            nugget_new.metadata = info

        else:
            nugget_new.metadata = dict()

        if "matched_answer" in nugget:
            nugget_new.add_answers(gold_answers=nugget["matched_answer"] or [])

        if "gold_answers" in nugget:
            gold_answers = nugget["gold_answers"]
            nugget_new.add_answers(
                gold_answers=[x["answer"] for x in gold_answers if "answer" in x]
            )

            for record in gold_answers:
                answer = record["answer"]
                if "citations" in record:
                    citations = record["citations"]
                    ans = nugget_new.answers[answer]
                    ans.add_references(citations)

        nugget_new.add_creator(Creator(format="v1", is_human=is_human))
        nugget_bank.add_nuggets(nugget_new)
    return nugget_bank


def open_nugget_file_v1(input_path: Path, topic_id: str, is_human: bool) -> NuggetBank:
    """Load nugget_data from v1 (jsonlines) file format"""
    print(input_path)
    nugget_bank = None
    with open(input_path) as f:
        for line in f:
            root = json.loads(line)
            candidate_nugget_bank = convert_nugget_data_v1(root=root, is_human=is_human)
            if candidate_nugget_bank.query_id == topic_id:
                nugget_bank = candidate_nugget_bank
                break
    if nugget_bank is None:
        raise ValueError(f"No nuggets found for topic_id: {topic_id} in {input_path}")
    return nugget_bank


def convert_nugget_file_v1(
    input_path: Path, output_path: Path, is_human: bool
) -> NuggetBank:
    print(input_path)
    with open(input_path) as f:

        root = json.load(f)
        nugget_bank = convert_nugget_data_v1(root=root, is_human=is_human)
        write_nugget_bank_json(nugget_bank=nugget_bank, out=output_path)

    return nugget_bank


def main():
    parser = argparse.ArgumentParser(
        description="Convert nugget JSON file from v1 to v3 format."
    )

    parser.add_argument(
        "input_path", type=Path, help="Path to the input JSON file (v1 format)"
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Path to save the converted JSON file (v3 format)",
    )
    parser.add_argument(
        "--is-human",
        action="store_true",
        help="Flag to indicate if the source is a human",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable more output"
    )
    args = parser.parse_args()

    if args.verbose:
        print(f"Reading from : {args.input_path}")

    nugget_bank = convert_nugget_file_v1(
        input_path=args.input_path, output_path=args.output, is_human=args.is_human
    )

    if args.verbose:
        print(str_nugget_json(d=nugget_bank))

    print(f"Converted file: {args.output}")


if __name__ == "__main__":
    main()
