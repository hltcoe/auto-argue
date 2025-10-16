import asyncio
import json
import os

from auto_argue.judge import evaluate_report, ModelProvider
from auto_argue.utils import Report
from pathlib import Path


async def evaluate():
    my_reports = []
    with open("assets/sample-inputs/sample_report.jsonl", "r") as f:
        for line in f:
            my_reports.append(Report.model_validate(json.loads(line)))

    collection_dir = "assets/sample-inputs/sample-docs-lookup/"
    assert os.path.isdir(
        collection_dir
    ), f"Collection path {collection_dir} does not exist!"
    collection_ids = ["neuclir/1/ru", "neuclir/1/fa", "neuclir/1/zh"]
    return await asyncio.gather(
        *[
            evaluate_report(
                r,
                Path("assets/sample-inputs/sample_nuggets_388.v3.json"),
                collection_ids,
                collection_dir,
                provider=ModelProvider.TOGETHER,
            )
            for r in my_reports
        ]
    )


if __name__ == "__main__":
    import asyncio

    results = asyncio.run(evaluate())
    print(results)
