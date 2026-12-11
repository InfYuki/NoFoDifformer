"""Re-hash the published caches, official training IDs and inputs before final training."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    obj = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            obj.update(block)
    return obj.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", action="append", required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    args = parser.parse_args()
    results = {}
    for name in args.cache:
        subdir = args.data / name
        expected = {line.split()[1].removeprefix("*"): line.split()[0] for line in
                    (subdir / "file.sha256").read_text().splitlines() if line.strip()}
        if set(expected) != {"ids.npy", "terms.npy", "metadata.json"}:
            raise RuntimeError(f"Incomplete file manifest in {subdir}")
        for filename, sha in expected.items():
            path = subdir / filename
            actual = digest(path)
            if actual != sha:
                raise RuntimeError(f"Checksum mismatch in {path}")
            results[str(path)] = actual
    years = args.data / "papers100m_train_year"
    manifest = json.loads((years / "metadata.json").read_text())
    for path, key in [(years / "years.npy", "year_sha256"),
                      (args.data / "papers100m_cheb2" / "train.npy", "train_ids_sha256")]:
        actual = digest(path)
        if actual != manifest[key]:
            raise RuntimeError(f"Year cache mismatch for {path}")
        results[str(path)] = actual
    graph = args.data / "papers100m_cheb2"
    for name in ("x.npy", "y_train.npy", "valid.npy", "test.npy", "metadata.json"):
        path = graph / name
        results[str(path)] = digest(path)
    for directory in args.source:
        for path in sorted(directory.glob("*.py")):
            results[str(path)] = digest(path)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"Verified {len(results)} inputs and source files")
