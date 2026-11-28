import hashlib
import json
from pathlib import Path

from unified.config import ROOT, SOURCE


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest():
    tree_root = SOURCE.parent
    files = sorted(p for p in SOURCE.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".csv", ".urdf", ".dae"))
    files += sorted((tree_root / "scripts").glob("unified_*.py"))
    files += [tree_root / "scripts" / name for name in ("retrain_unified.sh", "eval_unified.sh")]
    entries = {str(p.relative_to(tree_root)): sha(p) for p in files}
    return dict(files=entries, code_hash=hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
