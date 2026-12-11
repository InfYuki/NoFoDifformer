#!/usr/bin/env python3
"""Sample chip-level AICore and HBM during a named run, in host monotonic time."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    pattern = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|[^|]+\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", re.M)
    with args.output.open("x", buffering=1) as out:
        while True:
            start = time.monotonic()
            try:
                lines = args.events.read_text().splitlines()
            except FileNotFoundError:
                if not (args.events.parent / "config.json").is_file():
                    time.sleep(args.interval)
                    continue
                lines = []
            records = []
            for line in lines:
                try: records.append(json.loads(line))
                except json.JSONDecodeError: pass
            if any(r.get("event") in ("benchmark", "result") for r in records):
                break
            epoch = 1 + max((r.get("epoch", 0) for r in records if r.get("event") == "epoch"), default=0)
            data = subprocess.check_output(["npu-smi", "info"], text=True, timeout=20)
            print(json.dumps({"time":time.time(),"epoch":epoch,"chips":[[int(v) for v in row] for row in pattern.findall(data)]}),file=out)
            time.sleep(max(0,args.interval-(time.monotonic()-start)))

if __name__=="__main__":
    main()
