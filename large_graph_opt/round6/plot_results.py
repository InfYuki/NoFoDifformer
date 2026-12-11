"""Plot paired accuracy from a round-six stage, mirrored evidence, or audited decision.json."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


DATASETS = ("roman-empire", "ogbn-arxiv")
TITLES = ("Roman-empire", "ogbn-arxiv")
STAGES = ("screen", "confirm", "official")
STYLE = (
    ("o", "#2b608b", "Development · seed 642"),
    ("D", "#bd5b28", "Development · seed 742"),
    ("s", "#207661", "Official validation"),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_pairs(pairs, dataset, stage):
    units = (3 if dataset == DATASETS[0] else 2) if stage in ("screen", "confirm") else (
        10 if dataset == DATASETS[0] else 3)
    if sorted(row["unit"] for row in pairs) != list(range(units)):
        raise ValueError(f"Incomplete paired units for {dataset}/{stage}")
    for row in pairs:
        seed = {"screen": 642, "confirm": 742}.get(stage, 42 + row["unit"])
        n, c, b = (row[k] for k in ("total", "correct", "reference"))
        if not (row["seed"] == seed and n > 0 and 0 <= c <= n and 0 <= b <= n
                and math.isclose(row["pp"], 100 * (c-b) / n, abs_tol=1e-10)):
            raise ValueError(f"Invalid paired counts in {dataset}/{stage}: {row}")


def tests_from_lock(root, lock):
    groups = {ds: {} for ds in DATASETS}
    for entry in lock["checkpoints"]:
        ds, variant, unit, seed = (entry[k] for k in ("dataset", "variant", "unit", "seed"))
        name = f"{ds}-{variant}-u{unit}-s{seed}"
        record = load(root / "results" / "official" / name / "official_test.json")
        if any(record[k] != entry[k] for k in ("dataset", "unit", "seed", "checkpoint_sha256")):
            raise ValueError(f"Test replay does not match its lock: {name}")
        by_unit = groups[ds].setdefault(variant, {})
        if unit in by_unit or record.get("variant", variant) != variant:
            raise ValueError(f"Duplicate or mismatched replay: {name}")
        by_unit[unit] = (seed, record["test"])
    result = {ds: {} for ds in DATASETS}
    for ds, variants in groups.items():
        if not variants:
            continue
        if "baseline" not in variants or len(variants) != 2:
            raise ValueError(f"Expected the baseline and one locked candidate for {ds}")
        baseline = variants.pop("baseline")
        variant, candidate = next(iter(variants.items()))
        if candidate.keys() != baseline.keys():
            raise ValueError(f"Unpaired official test for {ds}/{variant}")
        pairs = []
        for unit in sorted(candidate):
            seed, score = candidate[unit]
            reference_seed, reference = baseline[unit]
            total = score["total"]
            if seed != reference_seed or total <= 0 or reference["total"] != total:
                raise ValueError(f"Incompatible official test for {ds}/{variant}/{unit}")
            change = 100 * (score["correct"] - reference["correct"]) / total
            pairs.append(dict(unit=unit, seed=seed, total=total, correct=score["correct"],
                              reference=reference["correct"], pp=change))
        result[ds][variant] = dict(pairs=pairs)
    return result


def read_evidence(root):
    # A delivery can contain an evidence mirror, the audited compact export,
    # or both. Raw replay files take precedence when present.
    candidates = (root, root / "evidence", root / "delivery" / "evidence")
    raw = next((p for p in candidates if (p / "screen-summary.json").is_file()), None)
    delivery = root.parent if root.name == "evidence" else root / "delivery"
    decision = next((p / "decision.json" for p in (*candidates, delivery)
                     if (p / "decision.json").is_file()), None)
    if raw is None:
        if decision is None:
            raise FileNotFoundError(f"No round-six screen-summary.json or decision.json under {root}")
        stages = load(decision)["stages"]
    else:
        stages = {stage: load(raw / f"{stage}-summary.json") for stage in STAGES}
        lock_path = raw / "test-lock.json"
        lock = load(lock_path)
        if list((raw / "results" / "official").glob("*/official_test.json")) or not lock["checkpoints"]:
            stages["test"] = tests_from_lock(raw, lock)
        elif decision is not None:
            audited = load(decision)
            if audited["lock_sha256"] != hashlib.sha256(lock_path.read_bytes()).hexdigest():
                raise ValueError("Audited test results are bound to a different lock")
            stages["test"] = audited["stages"]["test"]
        else:
            raise FileNotFoundError(f"Locked official_test.json files are missing from {raw}")
    for stage in (*STAGES, "test"):
        for ds in DATASETS:
            for variant, report in stages[stage][ds].items():
                validate_pairs(report["pairs"], ds, stage)
                if stage != "test":
                    observed = mean(p["pp"] for p in report["pairs"])
                    value = report.get("mean", report.get("mean_pp"))
                    if not math.isclose(value, observed, abs_tol=1e-10):
                        raise ValueError(f"Inconsistent mean in {ds}/{variant}/{stage}")
            if not set(stages[stage][ds]).issubset(stages["screen"][ds]):
                raise ValueError(f"Unscreened variant in {ds}/{stage}")
    return stages


def gain(report):
    return mean(row["pp"] for row in report["pairs"])


def label(variant):
    return variant.replace("_", " ").replace("+", " + ")


def plot(stages, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#aeb8bc",
                         "axes.labelcolor": "#293d48", "xtick.color": "#354b54", "ytick.color": "#293d48"})
    rows = max(len(stages["screen"][ds]) for ds in DATASETS)
    height = max(9.0, 4.5 + rows * .27)
    fig = plt.figure(figsize=(15.4, height), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(.7, rows * .27, 2.15), hspace=.09, wspace=.05)
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    header.text(0, .89, "Paired accuracy changes from the same-run baseline",
                fontsize=17, fontweight="bold", transform=header.transAxes, va="top")
    handles = [Line2D([], [], linestyle="none", marker=m, color=c, markersize=6, label=s)
               for m, c, s in STYLE]
    header.legend(handles=handles, loc="lower left", frameon=False, ncol=3, borderaxespad=0)
    top_axes, test_axes = [], []
    for col, ds in enumerate(DATASETS):
        ax = fig.add_subplot(grid[1, col], sharex=top_axes[0] if top_axes else None)
        top_axes.append(ax)
        variants = sorted(stages["screen"][ds], key=lambda v: (-gain(stages["screen"][ds][v]), v))
        for index, (stage, (marker, color, _)) in enumerate(zip(STAGES, STYLE)):
            values, y = [], []
            for row, variant in enumerate(variants):
                report = stages[stage][ds].get(variant)
                if report:
                    values.append(gain(report))
                    y.append(row + (-.19, 0, .19)[index])
            ax.scatter(values, y, s=27, marker=marker, color=color, zorder=3)
        ax.set_yticks(range(len(variants)), [label(v) for v in variants], fontsize=8.6)
        ax.set_ylim(len(variants)-.45, -.6)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.grid(axis="y", color="#e5eaec", lw=.65)
        ax.grid(axis="x", color="#eef1f2", lw=.65)
        ax.axvline(0, color="#566b75", lw=1, zorder=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.set_xlabel("Mean paired accuracy change (percentage points)")
        info = ("3 development splits  ·  10 official splits" if col == 0
                else "2 development time windows  ·  3 seeds on one official split")
        ax.set_title(f"{TITLES[col]}\n{info}", loc="left", fontsize=11, pad=9)

        bottom = fig.add_subplot(grid[2, col])
        test_axes.append(bottom)
        tests = stages["test"][ds]
        if not tests:
            bottom.set_axis_off()
            bottom.text(0, .82, "Locked test", transform=bottom.transAxes, weight="bold")
            bottom.text(0, .58, "No candidate qualified for locked testing.", transform=bottom.transAxes)
            continue
        if len(tests) != 1:
            raise ValueError(f"Multiple locked candidates for {ds}")
        winner, report = next(iter(tests.items()))
        pairs = sorted(report["pairs"], key=lambda p: p["unit"])
        xs = [p["unit" if col == 0 else "seed"] for p in pairs]
        changes = [p["pp"] for p in pairs]
        center = mean(changes)
        bottom.axhline(0, color="#566b75", lw=1)
        bottom.vlines(xs, 0, changes, color="#8396a0", lw=1.4)
        bottom.scatter(xs, changes, color="#253e50", s=31, zorder=4)
        bottom.axhline(center, color="#207661", linestyle="--", lw=1.1,
                       label=f"Unit mean {center:+.2f} pp")
        bottom.legend(frameon=False, fontsize=8, loc="best")
        bottom.set_xticks(xs)
        bottom.set_xlim(min(xs)-.5, max(xs)+.5)
        bottom.set_xlabel("Official split" if col == 0 else "Training seed on the official time split")
        bottom.set_ylabel("Test change (pp)")
        bottom.set_title("Locked test · " + label(winner), fontsize=10.5, loc="left", pad=5)
        bottom.grid(axis="y", color="#e5eaec", lw=.65)
    # Corresponding stages share numeric scales across the two graphs.
    active = [ax for ax in test_axes if ax.axison]
    if len(active) == 2:
        limits = [ax.get_ylim() for ax in active]
        for ax in active:
            ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Stage, delivery, or delivery/evidence")
    parser.add_argument("--out", type=Path, help="Defaults to paired_accuracy.png inside the delivery directory")
    args = parser.parse_args()
    root = args.root.resolve()
    delivery = root.parent if root.name == "evidence" else root if root.name == "delivery" else root / "delivery"
    output = args.out or delivery / "paired_accuracy.png"
    plot(read_evidence(root), output)
    print(output.resolve())
