"""Run one preregistered phase, with one independent training job per NPU."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue


def main():
    manifest = Path(sys.argv[1])
    jobs = Queue()
    logdir = Path("logs", manifest.stem)
    logdir.mkdir(parents=True, exist_ok=True)
    records = json.loads(manifest.read_text())
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("Duplicate job name")
    for record in records:
        jobs.put(record)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{Path.cwd()}:{Path.cwd() / 'src'}")

    def worker(device):
        failures = []
        while True:
            try:
                job = jobs.get_nowait()
            except Empty:
                return failures
            name, dataset = job["name"], job["dataset"]
            out = Path("results", job.get("source", manifest.stem), name)
            out.mkdir(parents=True, exist_ok=True)
            edges = "roman_empire.npz" if dataset == "roman-empire" else "arxiv_edges.npz"
            module = job.get("module", "large_graph_opt.round4.run")
            work = Path.cwd() / "r5-training" if module.startswith("large_graph_opt.round5.") else Path.cwd()
            job_env = dict(env, PYTHONPATH=f"{work}:{work / 'src'}")
            cmd = [sys.executable, "-Bu", "-m", module,
                   "--dataset", dataset, "--unit", str(job["unit"]), "--seed", str(job["seed"]),
                   "--arm", job["arm"], "--preset", job.get("preset", "default"),
                   "--root", "data", "--edges", f"data/{edges}", "--out", str(out.resolve()),
                   "--device", f"npu:{device}", *job.get("args", [])]
            with (logdir / f"{name}.log").open("a") as log:
                status = subprocess.run(cmd, cwd=work, env=job_env, stdout=log, stderr=subprocess.STDOUT)
            (logdir / f"{name}.exit.json").write_text(json.dumps(dict(code=status.returncode, device=device, cmd=cmd)))
            print(name, device, status.returncode, flush=True)
            if status.returncode:
                failures.append(name)

    with ThreadPoolExecutor(max_workers=16) as pool:
        failed = [name for group in pool.map(worker, range(16)) for name in group]
    if failed:
        raise SystemExit(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
