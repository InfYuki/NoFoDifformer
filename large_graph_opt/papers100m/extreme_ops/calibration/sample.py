"""Sample active ExtremeNoFo NPU workers from the host at a one-minute cadence."""
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
interval = 60
header = re.compile(r"^\|\s*(\d+)\s+Ascend")
chip = re.compile(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*[0-9A-Fa-f:]+\.[\d]+\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)")
worker = re.compile(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|")

def active(pid):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        if str(root / "source_v3/extreme_train.py") not in args:
            return
        dest = Path(args[args.index("--out") + 1])
        if dest.parent == root:
            return dest.name
    except (OSError, IndexError, UnicodeError, ValueError):
        return

def sample():
    output = subprocess.check_output(["npu-smi", "info"], timeout=25, text=True)
    devices = {}
    for line in output.splitlines():
        h, c, w = header.match(line), chip.match(line), worker.match(line)
        if h:
            npu = int(h[1])
        elif c:
            number, physical, util, used, capacity = map(int, c.groups())
            devices[npu,number] = dict(npu=npu,chip=number,physical_id=physical,aicore_percent=util,
                                       hbm_used_mb=used,hbm_capacity_mb=capacity,workers=[])
        elif w:
            npu, number, pid = map(int, w.groups())
            key = active(pid)
            if key and (npu,number) in devices:
                devices[npu,number]["workers"].append(dict(pid=pid,run=key))
    return list(devices.values())

with (root/"hbm_calibration_samples.jsonl").open("a",buffering=1) as log:
    while True:
        start = time.monotonic()
        row = dict(host=socket.gethostname(),unix=time.time(),interval_seconds=interval,
                   source="npu-smi info / HBM-Usage(MB)",unit="MB")
        try:
            row["chips"] = sample()
        except (OSError, subprocess.SubprocessError) as exc:
            row["error"] = str(exc)
        log.write(json.dumps(row,separators=(",",":"))+"\n")
        if (root/"calibration.complete").exists() or (root/"calibration.exit").exists():
            break
        time.sleep(max(0,interval-(time.monotonic()-start)))
