"""Paths, immutable registration verification, and exclusive artifact writes."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
ROOT = HERE.parents[3]
RUNS = ANALYSIS.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "xt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_protocol():
    registration = read_json(HERE / "registration.json")
    for name, expected in registration["hashes"].items():
        assert sha(HERE / name) == expected, "Registration changed: " + name
    protocol = read_json(HERE / "protocol.json")
    for name, expected in protocol["source_sha256"].items():
        assert sha(ROOT / name) == expected, "Frozen source changed: " + name
    return protocol


def verify_evaluation_source():
    freeze = read_json(HERE / "evaluation_source_freeze.json")
    for name, expected in freeze["files"].items():
        assert sha(HERE / name) == expected, "Supplement evaluator changed: " + name
    return freeze
