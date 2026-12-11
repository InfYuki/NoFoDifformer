"""Check that a validation checkpoint differs from its actual seeded initialization."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaled_model import ScaledNoFo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    cfg = json.loads((run / "config.json").read_text())
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(cfg["seed"])
    initial = ScaledNoFo(**checkpoint["model"])
    changed = {}
    for name, param in initial.named_parameters():
        if name.endswith(("raw_gaps", "qkv.weight", "readout.2.weight")):
            delta = (checkpoint["state"][name] - param.detach()).float()
            if not torch.isfinite(delta).all() or delta.abs().max().item() == 0:
                raise RuntimeError(f"Checkpoint failed finite-change audit at {name}")
            changed[name] = {"rms": delta.square().mean().sqrt().item(), "maximum": delta.abs().max().item()}
    if not any(k.endswith("raw_gaps") for k in changed):
        raise RuntimeError("Checkpoint had no frequency gap parameter")
    print(json.dumps(dict(epoch=checkpoint["epoch"], valid=checkpoint["valid"], changes=changed), indent=2))


if __name__ == "__main__":
    main()
