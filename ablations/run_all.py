"""Sequential six-dataset launcher, with logs and automatic table export."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from nofo_device import add_device_arguments, device_spec
from ablations.protocol import DATASETS, ROOT, resolve


def launch(command, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        log.write("Command arguments: " + repr(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("ablations/configs"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--protocol", choices=("controlled", "retuned"), default="controlled")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--split-root", type=Path, help="Parent of <dataset>/split_XX/split.npz")
    add_device_arguments(parser)
    parser.add_argument("--epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--matched-layers", type=int, default=2)
    parser.add_argument("--training-seed-offset", type=int, default=1000000)
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("datasets must be unique")
    if (args.protocol == "retuned") != (args.candidates is not None):
        parser.error("--candidates is required exactly when --protocol retuned")
    for dataset in args.datasets:
        path = resolve(args.config_dir) / f"{dataset}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
    output = resolve(args.output_root or Path("ablations/results") / args.protocol /
                     datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    for dataset in args.datasets:
        command = [sys.executable, "-u", "-m", "ablations.run", "--dataset", dataset,
            "--config", str(resolve(args.config_dir) / f"{dataset}.json"),
            "--output-dir", str(output / dataset), "--protocol", args.protocol,
            "--device", device_spec(args), "--epoch", str(args.epoch), "--patience", str(args.patience),
            "--matched-layers", str(args.matched_layers),
            "--training-seed-offset", str(args.training_seed_offset)]
        if args.candidates:
            command += ["--candidates", str(resolve(args.candidates))]
        if args.split_root:
            command += ["--split-dir", str(resolve(args.split_root) / dataset)]
        launch(command, logs / f"{dataset}.log")
    command = [sys.executable, "-u", "-m", "ablations.summarize", "--input", str(output),
               "--output", str(output / "report"), "--protocol", args.protocol]
    if set(args.datasets) != set(DATASETS):
        command.append("--allow-incomplete")
    launch(command, logs / "summarize.log")
    print(f"Reports: {output / 'report'}", flush=True)


if __name__ == "__main__":
    main()
