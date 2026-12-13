"""Print the audited, locally synchronized papers100M capacity results as Markdown."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from extreme_results import audit_official
from verify_scaled_runs import TEST, VALID


HERE = Path(__file__).resolve().parent
TIERS = {"S": (384, 3), "M": (1024, 8), "L": (2048, 12), "XL": (3072, 12), "XXL": (4096, 16)}


def collect(evidence):
    accepted = {}
    notices = []
    for tier, size in TIERS.items():
        for seed in range(3):
            name = f"{tier}_seed{seed}_formal_locked"
            copies = []
            for host in ("195", "196"):
                folder = evidence / host / name
                if not (folder / "result.json").is_file():
                    continue
                try:
                    actual, row = audit_official(folder)
                    if actual != size or row["seed"] != seed:
                        raise ValueError("directory and audited size or seed disagree")
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    notices.append(f"{host}/{name} 未通过验收（{exc}）")
                    continue
                copies.append(row)
            if copies and all(row == copies[0] for row in copies):
                accepted[tier, seed] = copies[0]
            elif copies:
                notices.append(f"{name} 的两份正式记录冲突，暂缓计入")
    return accepted, notices


def render(evidence):
    runs, notices = collect(evidence)
    references = {}
    for candidate in ("label", "feature"):
        data = json.loads((HERE / "candidates" / f"{candidate}.json").read_text(encoding="utf-8"))
        references[candidate] = {row["seed"]: row for row in data["reference"]}

    print(f"## 已验收正式结果（{len(runs)}/15）\n")
    print("准确率以 % 表示。配对差以百分点表示，正数表示超过相同种子的历史配置。\n")
    print("| 档位 | 种子 | 最佳/停止轮 | 验证命中 | 验证率 | 测试命中 | 测试率 | Δ标签验证 | Δ标签测试 | Δ特征验证 | Δ特征测试 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    values = {}
    for (tier, seed), row in runs.items():
        diffs = []
        for ref in references.values():
            diffs.extend((100 * (row["validation_hits"] - ref[seed]["valid_hits"]) / VALID,
                          100 * (row["test_hits"] - ref[seed]["test_hits"]) / TEST))
        values.setdefault(tier, []).append([row["valid"], row["test"], *diffs])
        cells = [tier, str(seed), f"{row['best_epoch']}/{row['stop_epoch']}",
                 f"{row['validation_hits']:,}/{VALID:,}", f"{row['valid']:.3f}",
                 f"{row['test_hits']:,}/{TEST:,}", f"{row['test']:.3f}", *(f"{v:+.3f}" for v in diffs)]
        print("| " + " | ".join(cells) + " |")

    triples = {tier: rows for tier, rows in values.items() if len(rows) == 3}
    if triples:
        print("\n## 三种子均值 ± 样本标准差\n")
        print("| 档位 | 验证率 | 测试率 | Δ标签验证 | Δ标签测试 | Δ特征验证 | Δ特征测试 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for tier, rows in triples.items():
            cells = [f"{mean(col):.3f} ± {stdev(col):.3f}" for col in zip(*rows)]
            print("| " + " | ".join([tier, *cells]) + " |")
    if notices:
        print("\n## 待核对记录\n")
        for notice in notices:
            print(f"- {notice}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "extreme_ops" / "evidence",
                        help="Local evidence root containing the 195 and 196 directories")
    args = parser.parse_args()
    if not args.evidence.is_dir():
        parser.error(f"Evidence directory does not exist: {args.evidence}")
    render(args.evidence)
