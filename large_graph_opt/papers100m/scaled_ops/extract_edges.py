"""Unpack just the official directed edge array for the shared direction experiments."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    edge = args.work / "edge.npy"
    with prepare.exclusive(args.work / ".lock"):
        if not edge.exists():
            inner = args.work / "data.npz"
            with ZipFile(args.archive) as raw:
                prepare.extract(raw, "raw/data.npz", inner)
            with ZipFile(inner) as raw:
                prepare.extract(raw, "edge_index.npy", edge)
            inner.unlink()
        arr = prepare.load(edge)
        if arr.dtype.kind not in "iu" or arr.shape != (2, prepare.EDGES):
            raise ValueError("Unexpected edge index")
        print(f"Verified {edge} ({arr.shape}, {arr.dtype})", flush=True)
