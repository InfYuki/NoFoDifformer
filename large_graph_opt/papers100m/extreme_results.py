"""Audit a complete capacity curve against the paired official papers100M outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from verify_scaled_runs import read_run, metric, TRAIN, VALID, TEST


SIZES = {(384, 3): 5_932_702, (1024, 8): 102_311_052, (2048, 12): 607_295_884,
         (3072, 12): 1_363_914_316, (4096, 16): 3_227_927_564}
COMMON = dict(architecture="ExtremeNoFo", groups=8, num_freq=32, order=12, k=4, kan_layers=1,
              channel_blocks=8, ff_multiplier=2, bank_init="random", view_norm=True,
              group_encoders=True, pool_views=False, label_input=True, temporal_prior=True,
              graph_roles=1, precision="bf16", backend="hccl", dropout=0.3, lr=0.0002,
              decay=0.0002, epochs=64, patience=16, warmup_epochs=3, lr_schedule="cosine",
              recent_half_life=4.0, recent_floor=0.25, prior_strength=1.0, label_smoothing=0.0)
CACHES = dict(data="papers100m_cheb2", terms_cache="papers100m_selected_cheb12",
              label_cache="papers100m_label_loo2", year_cache="years.npy", symmetric_companion=None)


def paired_comparison(rows, candidate):
    path = Path(__file__).parent / "candidates" / f"{candidate}.json"
    reference = json.loads(path.read_text())
    by_seed = {run["seed"]: run for run in reference["reference"]}
    comparison = {}
    for split in ("valid", "test"):
        count = reference["counts"][split]
        diffs = [row[split] - 100 * by_seed[row["seed"]][split + "_hits"] / count for row in rows]
        comparison[split] = dict(by_seed=diffs, mean=mean(diffs), sample_std=stdev(diffs))
    return comparison


def audit_official(folder):
    row, recipe = read_run(folder, held_out=True)
    config = json.loads((folder / "config.json").read_text())
    result = json.loads((folder / "result.json").read_text())
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    epochs = [event for event in events if event["event"] == "epoch"]
    k = (config["width"], config["depth"])
    if (SIZES.get(k) != config["parameters"] or config["heads"] * 64 != k[0]
            or config["world_size"] * config["batch_size"] != 4096
            or config["world_size"] != (32 if k == (4096, 16) else 16)
            or any(recipe[key] != name for key, name in CACHES.items())
            or any(e["optimizer_steps"] != 295 for e in epochs)
            or any(config.get(key) != value for key, value in COMMON.items())):
        raise ValueError(f"Configuration differs from the capacity protocol in {folder}")
    best_hits, best_epoch = -1, 0
    for e in epochs:
        if e["valid"]["hits"] > best_hits:
            best_hits, best_epoch = e["valid"]["hits"], e["epoch"]
        terminal = e["epoch"] == config["epochs"] or e["epoch"] - best_epoch >= config["patience"]
        if e["best_epoch"] != best_epoch or terminal != (e["epoch"] == len(epochs)):
            raise ValueError(f"Stop epoch or checkpoint history disagrees with validation in {folder}")
    metric(result["restored_valid"], VALID)
    if result["restored_valid"]["hits"] != row["validation_hits"]:
        raise ValueError(f"Restored checkpoint disagrees with validation in {folder}")
    if row["seed"] not in (0, 1, 2):
        raise ValueError(f"Unexpected formal seed in {folder}")
    row.update(train_seconds=sum(e["train_seconds"] for e in epochs),
               valid=row["validation_percent"], test=row["test_percent"],
               train_loss_selected=epochs[row["best_epoch"] - 1]["train_loss"],
               train_loss_final=epochs[-1]["train_loss"], valid_final=metric(epochs[-1]["valid"], VALID))
    return k, row


def summarize(folders, partial=False):
    grouped = {}
    for folder in folders:
        k, row = audit_official(folder)
        runs = grouped.setdefault(k, {})
        seed = row["seed"]
        if seed in runs:
            raise ValueError(f"Duplicate seed {seed} for size {k}")
        runs[seed] = row
    if not partial and set(grouped) != set(SIZES):
        raise ValueError(f"Missing capacity settings: {sorted(SIZES.keys() - grouped.keys())}")
    summary = []
    for k in sorted(grouped):
        runs = grouped[k]
        if set(runs) != {0, 1, 2} or len({r["parameters"] for r in runs.values()}) != 1:
            raise ValueError(f"Unmatched seeds or parameter counts for {k}")
        rows = [runs[s] for s in range(3)]
        paired = {name: paired_comparison(rows, name) for name in ("feature", "label")}
        summary.append(dict(width=k[0], depth=k[1], parameters=rows[0]["parameters"],
                            valid_mean=mean(r["valid"] for r in rows), valid_std=stdev(r["valid"] for r in rows),
                            test_mean=mean(r["test"] for r in rows), test_std=stdev(r["test"] for r in rows),
                            paired_deltas=paired, runs=rows))
    return summary


def resource_summary(folders, evidence):
    """Match sampled device HBM to live training PIDs, including both XXL hosts."""
    records = {}
    for folder in folders:
        size, row = audit_official(folder)
        world = 32 if size == (4096, 16) else 16
        seconds = row["train_seconds"]
        records[folder.name] = dict(train_seconds=seconds, logical_chips=world,
                                    train_chip_hours=world * seconds / 3600,
                                    train_nodes_per_second=TRAIN * row["stop_epoch"] / seconds,
                                    max_sampled_hbm_mb=None, host_samples=0, chips=set())
    for host in ("195", "196"):
        log = evidence / host / "hbm_samples.jsonl"
        if not log.is_file():
            continue
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                sample = json.loads(line)
                if sample["unit"] != "MB" or sample["interval_seconds"] != 60:
                    raise ValueError(f"Unexpected HBM unit or cadence in {log}")
                if "error" in sample:
                    continue
                observed = set()
                for chip in sample["chips"]:
                    runs = {p["run"] for p in chip["workers"] if p["run"] in records}
                    for name in runs:
                        record = records[name]
                        record["chips"].add((host, chip["npu"], chip["chip"]))
                        record["max_sampled_hbm_mb"] = max(record["max_sampled_hbm_mb"] or 0, chip["hbm_used_mb"])
                        observed.add(name)
                for name in observed:
                    records[name]["host_samples"] += 1
    for record in records.values():
        record["observed_logical_chips"] = len(record.pop("chips"))
    return records


def plot_curve(summary, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    reference = json.loads((Path(__file__).parent / "candidates" / "label.json").read_text())
    sizes = [row["parameters"] for row in summary]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, split, title in zip(axes, ("valid", "test"), ("Validation", "Test")):
        baseline = mean(100 * r[split + "_hits"] / reference["counts"][split] for r in reference["reference"])
        ax.axhline(baseline, color="#625867", linestyle="--", linewidth=1,
                   label="Historical label model (mean)")
        for seed, marker in enumerate(("o", "s", "^")):
            observed = [row["runs"][seed][split] for row in summary]
            ax.scatter(sizes, observed, s=20, facecolors="none", edgecolors="#4d7384",
                       linewidths=0.8, marker=marker, label=f"Seed {seed}")
        ax.errorbar(sizes, [row[split + "_mean"] for row in summary],
                    yerr=[row[split + "_std"] for row in summary], fmt=".-", color="#123f51",
                    linewidth=1.25, capsize=4, label="Mean ± sample SD")
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:.0f}M" if x < 1e9 else f"{x/1e9:.2g}B"))
        ax.tick_params(axis="x", labelrotation=28)
        ax.set(xlabel="Trainable parameters (log scale)", ylabel="Accuracy (%)", title=title)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--partial", action="store_true", help="Report only supplied three-seed capacity groups")
    parser.add_argument("--plot", type=Path, help="Write the validation and test curves with all seed outcomes")
    parser.add_argument("--resources", type=Path, help="Evidence root with host-specific HBM sampling logs")
    args = parser.parse_args()
    summary = summarize(args.folders, partial=args.partial)
    if args.plot:
        plot_curve(summary, args.plot)
    result = (dict(capacity_curve=summary, resources=resource_summary(args.folders, args.resources))
              if args.resources else summary)
    print(json.dumps(result, indent=2, allow_nan=False))
