"""Verify that development records match their files and declared partition."""
import argparse
import hashlib
import json
from pathlib import Path


def audit(root):
    evidence = {}
    for folder, expected in (("screen", 30), ("followup", 15)):
        paths = sorted((root / folder).glob("*/*/*/development.json"))
        if len(paths) != expected:
            raise ValueError(f"{folder}: expected {expected}, found {len(paths)}")
        for path in paths:
            record = json.loads(path.read_text())
            training, score = record["training"], record["score"]
            if score["partition"] != "development_score":
                raise ValueError(f"Incorrect scoring partition in {path}")
            if score["total"] != record["partitions"]["score"]["count"]:
                raise ValueError(f"Incorrect scoring denominator in {path}")
            if score["seed"] != training["seed"] or score["epoch"] != training["best_epoch"]:
                raise ValueError(f"Checkpoint metadata mismatch in {path}")
            weight, = path.parent.glob("*.pt")
            if hashlib.sha256(weight.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint digest mismatch in {path}")
        evidence[folder] = len(paths)
    diagnostics = list((root / "diagnostics").glob("*.json"))
    if len(diagnostics) != 13:
        raise ValueError(f"Expected 13 historical-checkpoint diagnostics, found {len(diagnostics)}")
    evidence["diagnostics"] = len(diagnostics)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
