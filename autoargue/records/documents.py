import argparse
import gzip
import json
import sqlite3
from pathlib import Path

from autoargue.records.report import Report


class DocumentStore:
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(path)
        # text NULL marks a doc id that was looked up and is in no collection
        self.connection.execute("CREATE TABLE IF NOT EXISTS documents (doc_id TEXT PRIMARY KEY, title TEXT, text TEXT)")

    def get(self, doc_ids: list[str]) -> dict[str, tuple[str | None, str | None]]:
        found = {}
        for start in range(0, len(doc_ids), 500):
            chunk = doc_ids[start:start + 500]
            rows = self.connection.execute(f"SELECT doc_id, title, text FROM documents WHERE doc_id IN ({', '.join('?' * len(chunk))})", chunk)
            found |= {doc_id: (title, text) for doc_id, title, text in rows}
        return found

    def put(self, documents: dict[str, tuple[str | None, str | None]]):
        rows = [(doc_id, title, text) for doc_id, (title, text) in documents.items()]
        with self.connection:
            self.connection.executemany(
                "INSERT INTO documents VALUES (?, ?, ?) "
                "ON CONFLICT (doc_id) DO UPDATE SET title = excluded.title, text = excluded.text WHERE documents.text IS NULL",
                rows,
            )

    def add_from_collection(self, path: Path, wanted: set[str]) -> tuple[set[str], set[str]]:
        found = {}
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for count, line in enumerate(lines, 1):
                quick_id = line[8:line.index('"', 8)] if line.startswith('{"id": "') else None
                doc_id = quick_id if quick_id is not None and "\\" not in quick_id else json.loads(line)["id"]
                if doc_id in wanted and doc_id not in found:
                    record = json.loads(line)
                    found[doc_id] = (record.get("title", ""), record["text"])
                if count % 1_000_000 == 0:
                    print(f"{Path(path).name}: {count:,} records scanned, {len(found)} cited documents found", flush=True)
        stored_by_an_earlier_file = {doc_id for doc_id, (_, text) in self.get(sorted(found)).items() if text is not None}
        self.put(found)
        return set(found), stored_by_an_earlier_file

    def close(self):
        self.connection.close()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="python -m autoargue.records.documents", description="Store the collection documents that run files cite.")
    parser.add_argument("collections", nargs="+", type=Path, help="collection files (jsonl.gz, one record per document: id, text, optional title)")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="report-generation run files whose citations to keep")
    parser.add_argument("--out", type=Path, required=True, help="SQLite document store; an existing store is topped up")
    args = parser.parse_args(argv)

    cited = {doc_id for path in args.runs for report in Report.load_run(path) for sentence in report.sentences for doc_id in sentence.citations}
    store = DocumentStore(args.out)
    already_stored = {doc_id for doc_id, (_, text) in store.get(sorted(cited)).items() if text is not None}
    wanted = cited - already_stored
    print(f"{len(cited)} cited doc ids in {len(args.runs)} run files; {len(already_stored)} already stored; looking for {len(wanted)}", flush=True)
    found_anywhere = set()
    for path in args.collections:
        found, duplicates = store.add_from_collection(path, wanted)
        found_anywhere |= found
        print(f"{path.name}: found {len(found)}, {len(duplicates)} of them already stored from an earlier file and kept as they were"
              f"{': ' + ' '.join(sorted(duplicates)[:20]) if duplicates else ''}; {len(wanted - found_anywhere)} still missing", flush=True)
    missing = wanted - found_anywhere
    store.put(dict.fromkeys(missing, (None, None)))
    empty = sum(1 for _, text in store.get(sorted(cited)).values() if text is not None and not text.strip())
    store.close()
    print(f"done: {len(cited) - len(missing)} of {len(cited)} cited doc ids have a document in {args.out}, {empty} of them with empty text; "
          f"{len(missing)} are in no collection and are recorded as missing: {' '.join(sorted(missing)[:20])}", flush=True)


if __name__ == "__main__":
    main()
