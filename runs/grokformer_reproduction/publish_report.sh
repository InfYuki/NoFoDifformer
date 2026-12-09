#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while [[ -r /proc/3869/stat ]] && [[ "$(awk '{print $3}' /proc/3869/stat 2>/dev/null || true)" != Z ]]; do
    /root/miniconda3/envs/diff/bin/python report.py . --output report.md
    sleep 120
done
test -f matched_complete
/root/miniconda3/envs/diff/bin/python report.py . --output report.md --require-complete
