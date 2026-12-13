"""Plot the verified ogbn-papers100M development and formal summaries."""
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "frontier_evidence"
LENGTHS = (40, 192, 320)
ENCODERS = {"wordpiece": ("WordPiece", "#24639B"), "scibert": ("SciBERT", "#B64C18")}
REFERENCE = 70.37  # https://ogb.stanford.edu/docs/leader_nodeprop/#ogbn-papers100M


def read(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def checked_stats(stats, source):
    avg, sd = stats["mean"], stats["sample_std"]
    if not (0 <= avg <= 100 and 0 <= sd <= 100):
        raise ValueError(f"{source} has invalid percentage statistics")
    return avg, sd


def check_runs(rows, split, stats, source):
    seeds = [41, 43] if split == "validation" else [0, 1, 2]
    rows = sorted(rows, key=lambda row: row["seed"])
    if [row["seed"] for row in rows] != seeds:
        raise ValueError(f"{source} requires seeds {seeds}")
    scores = [row[f"{split}_percent"] for row in rows]
    if not all(0 <= score <= 100 for score in scores):
        raise ValueError(f"{source} contains invalid {split} percentages")
    for actual, reported in zip((mean(scores), stdev(scores)), checked_stats(stats, source)):
        if not math.isclose(actual, reported, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"{source} {split} summary disagrees with individual seeds")
    return scores


def development(candidates):
    groups = {}
    for row in candidates:
        cfg = row["config"]
        key = (cfg["token_length"], cfg["language_model"])
        if key in groups:
            raise ValueError(f"Duplicate development setting {key}")
        scores = check_runs(row["seeds"], "validation", row["validation"], key)
        groups[key] = row["validation"]["mean"], scores
    expected = {(length, model) for length in LENGTHS for model in ENCODERS}
    if groups.keys() != expected:
        raise ValueError(f"Unexpected development settings {groups.keys() - expected}, "
                         f"missing {expected - groups.keys()}")
    return groups


def load_results():
    baseline = ROOT / "extreme_ops" / "evidence" / "capacity_results.json"
    required = [baseline, *(EVIDENCE / name for name in (
        "text_lock.json", "structure_formal.json", "colossal_formal.json", "text_formal.json"))]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required evidence: " + ", ".join(missing))

    lock = read(EVIDENCE / "text_lock.json")
    groups = development(lock["candidates"])
    base = read(baseline)["capacity_curve"][0]
    stats = dict(mean=base["test_mean"], sample_std=base["test_std"])
    check_runs(base["runs"], "test", stats, baseline.name)
    tests = [("Original S", *checked_stats(stats, baseline.name))]
    for name, label in (("structure", "Shared experts"), ("colossal", "Joint (3.63B)"),
                        ("text", "Selected text")):
        path = EVIDENCE / f"{name}_formal.json"
        row = read(path)[0]
        check_runs(row["seeds"], "test", row["test"], path.name)
        if name == "text":
            cfg = row["config"]
            if cfg != lock["selected"] or cfg not in [c["config"] for c in lock["candidates"]]:
                raise ValueError("Formal text recipe differs from the locked development recipe")
            label = f'{ENCODERS[cfg["language_model"]][0]} ({cfg["token_length"]})'
        tests.append((label, *checked_stats(row["test"], path.name)))
    optional = EVIDENCE / "trend_formal.json"
    if optional.exists():
        tests.append(("Text + trend correction", *checked_stats(read(optional)["test"], optional.name)))
    return groups, tests


def draw(groups, tests):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(12.5, 4.35), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.02, 1]})
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.13, wspace=0.06)
    ink, muted, grid = "#1C3146", "#516678", "#DFE6ED"
    for ax, axis in ((left, "y"), (right, "x")):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color=grid, linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=muted, labelsize=9.5)
        getattr(ax, f"{axis}axis").set_major_locator(
            MaxNLocator(nbins=7, min_n_ticks=4, steps=[1, 2, 2.5, 5, 10]))

    title = dict(loc="left", fontsize=13, fontweight="bold", color=ink, pad=14)
    left.set_title("(a)  Text inputs on the validation set", **title)
    values = [score for _, scores in groups.values() for score in scores]
    span = max(max(values) - min(values), 0.1)
    handles = []
    for (model, (label, color)), offset in zip(ENCODERS.items(), (-0.19, 0.19)):
        handles.append(Line2D([], [], marker="o", markerfacecolor="white", markeredgewidth=1.4,
                              color=color, lw=2, label=label))
        for i, length in enumerate(LENGTHS):
            avg, scores = groups[length, model]
            x = i + offset
            # Separate close seeds horizontally while preserving their exact scores.
            dx = 0.045 if max(scores) - min(scores) < 0.075 * span else 0
            left.plot([x - dx, x + dx], scores, color=color, lw=1.1)
            left.scatter([x - dx, x + dx], scores, s=28, facecolor="white",
                         edgecolor=color, lw=1.4, zorder=4)
            left.hlines(avg, x - 0.12, x + 0.12, colors=color, linewidth=2.6, zorder=3)
            left.annotate(f"{avg:.2f}", (x, max(scores)), xytext=(0, 8),
                          textcoords="offset points", ha="center", color=color, fontsize=9.5)
    left.set_ylim(min(values) - 0.12 * span, max(values) + 0.42 * span)
    left.set_xlim(-0.5, 2.5)
    left.set_xticks(range(3), ["Title\n40 tokens", "Title + abstract\n192 tokens",
                               "Title + abstract\n320 tokens"])
    left.set_ylabel("Validation accuracy (%)", color=ink, labelpad=8)
    left.legend(handles=handles, facecolor="white", edgecolor="none", framealpha=1,
                loc="upper left", ncols=2, handletextpad=0.5, columnspacing=1.3,
                fontsize=9.5, labelcolor=ink)
    left.set_xlabel("Open circles show two seeds. Horizontal bars show means.",
                    color=muted, fontsize=9, labelpad=12)

    right.set_title("(b)  Held-out test results", **title)
    low = min([REFERENCE] + [avg - sd for _, avg, sd in tests])
    high = max([REFERENCE] + [avg + sd for _, avg, sd in tests])
    span = max(high - low, 0.1)
    right.set_xlim(low - 0.09 * span, high + 0.09 * span)
    right.set_ylim(len(tests) - 0.45, -1.1)
    right.set_yticks(range(len(tests)), [label for label, _, _ in tests])
    right.set_xlabel("Test accuracy (%)", color=ink, labelpad=10)
    right.text(0.5, -0.19, "Whiskers show sample SD across three seeds.",
               transform=right.transAxes, color=muted, fontsize=9, ha="center", va="top")
    right.axvline(REFERENCE, color="#986E12", lw=1.3, ls=(0, (4, 3)), ymax=0.87)
    right.text(0.98, 0.95, f"OGB GLEM+GIANT+GAMLP   {REFERENCE:.2f}%",
               transform=right.transAxes, ha="right", va="center", color="#805A08", fontsize=9,
               backgroundcolor="white")
    right.text(1.04, 0.95, "Mean ± SD", transform=right.transAxes, va="center",
               color=muted, fontsize=9, fontweight="bold")
    for i, (_, avg, sd) in enumerate(tests):
        color = "#137A71" if i >= 3 else muted
        right.errorbar(avg, i, xerr=sd, fmt="D" if i >= 3 else "o", color=color,
                       markersize=6, elinewidth=1.6, capsize=4, capthick=1.5)
        right.text(1.04, i, f"{avg:.2f} ± {sd:.2f}", transform=right.get_yaxis_transform(),
                   va="center", color=color, fontsize=9.5)
    return fig


def main():
    try:
        groups, tests = load_results()
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise SystemExit(f"Cannot plot frontier results. {error}") from error

    import matplotlib as mpl
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = draw(groups, tests)
        for ext in ("png", "pdf"):
            fig.savefig(ROOT / f"frontier_comparison.{ext}", dpi=320, facecolor="white")


if __name__ == "__main__":
    main()
