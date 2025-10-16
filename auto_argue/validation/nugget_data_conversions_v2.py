from pathlib import Path
from typing import Optional

from auto_argue.validation.nugget_data import (
    AggregatorType,
    Creator,
    NuggetBank,
    NuggetQuestion,
    AggregatorType,
    str_nugget_json,
    write_nugget_bank_json,
)
import json
import argparse


def convert_nugget_data_v2(
    root,
    query_id: str,
    query_text: str,
    is_human: bool,
    test_collection: Optional[str] = None,
) -> NuggetBank:
    nuggetBank = NuggetBank(
        query_id=query_id, title_query=query_text, test_collection=test_collection
    )
    for question_text, data in root.items():
        if len(data) < 2:
            raise TypeError(
                f"data is expected to be a list of two elements: the AND/OR operator and the answer. Instead received {data}"
            )

        aggregator_type_str = data[0]
        if not isinstance(aggregator_type_str, str):
            raise TypeError(
                f"First entry must be of type str but is of type {type(aggregator_type_str)}; data={data}"
            )
        aggregator_type: Optional[AggregatorType] = (
            AggregatorType.OR
            if aggregator_type_str == "OR"
            else AggregatorType.AND if aggregator_type_str == "AND" else None
        )

        nugget_new = NuggetQuestion(
            question=question_text,
            query_id=query_id,
            test_collection=test_collection,
            aggregator_type=aggregator_type,
        )

        # answer candidates
        answers = data[1]
        if not isinstance(answers, dict):
            raise TypeError(
                f"Second entry must be of type dictionary but is of type {type(answers)}; data={data}"
            )
        for answer, refs in answers.items():
            if not isinstance(answer, str):
                raise TypeError(
                    f"Key must be an answer string, but is of type {type(answer)}, answer:{answer}"
                )
        nugget_new.add_answers(list(answers.keys()))

        # references

        for answer, refs in answers.items():
            if not isinstance(refs, list) and any(
                not isinstance(ref, str) for ref in refs
            ):
                raise TypeError(
                    f"References must be a list of str, but is: {type(refs)}; answer={answer}, refs={refs}"
                )
            if nugget_new.answers is None or not answer in nugget_new.answers:
                raise TypeError("Not Possible.")
            nugget_new.answers[answer].add_references(refs)
            nugget_new.creator = [Creator(is_human=is_human, format="v2")]

        nuggetBank.add_nuggets(nugget_new)
    return nuggetBank


def open_nugget_file_v2(
    input_path: Path,
    query_text: str,
    is_human: bool,
    test_collection: Optional[str] = None,
) -> NuggetBank:
    """Load nugget_data from v2 (Eugene's) file format"""
    with open(input_path) as f:
        root = json.load(f)
        query_id = get_query_id_from_file_name(input_path)
        nuggetBank = convert_nugget_data_v2(
            root=root,
            query_id=query_id,
            query_text=query_text,
            test_collection=test_collection,
            is_human=is_human,
        )

    return nuggetBank


def convert_nugget_file_v2(
    input_path: Path,
    output_path: Path,
    query_id: str,
    query_text: str,
    is_human: bool,
    test_collection: Optional[str] = None,
) -> NuggetBank:
    with open(input_path) as f:
        root = json.load(f)
        nuggetBank = convert_nugget_data_v2(
            root=root,
            query_id=query_id,
            query_text=query_text,
            test_collection=test_collection,
            is_human=is_human,
        )
        write_nugget_bank_json(nugget_bank=nuggetBank, out=output_path)

    return nuggetBank


def main():
    parser = argparse.ArgumentParser(
        description="Convert nugget JSON file from v2 to v3 format."
    )

    parser.add_argument(
        "input_path", type=Path, help="Path to the input JSON file (v2 format)"
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Path to save the converted JSON file (v3 format)",
    )
    parser.add_argument(
        "--query-id", required=True, help="Query/Report ID to assign to nuggets"
    )
    parser.add_argument(
        "--query-text",
        required=True,
        help="Query/Report text (if unknown, defaults to 'cannot reconstruct')",
    )
    parser.add_argument(
        "--test-collection", help="Test collection (neuclir24, ragtime25)"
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

    nugget_bank = convert_nugget_file_v2(
        input_path=args.input_path,
        output_path=args.output,
        query_id=args.query_id,
        query_text=args.query_text,
        test_collection=args.test_collection,
        is_human=args.is_human,
    )

    if args.verbose:

        print(str_nugget_json(nugget_bank))

    print(f"Converted file: {args.output}")


if __name__ == "__main__":
    main()


def get_query_id_from_file_name(nuggets_file):
    query_id = nuggets_file.name.split(".")[0].split("_")[-1]
    if not query_id.isdigit():
        raise ValueError(
            f"Query ID {query_id} extracted from file name '{nuggets_file}' is not a valid integer. "
            + f"Please rename your nuggets file so that it ends with '_<query_id>.json' "
        )
    return query_id
