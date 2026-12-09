"""Development-only screen of neighbor averaging for Photo class probabilities."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import sparse

from ablations.protocol import ROOT, sha256
from scripts.report_nofo_optimization import row, table
from scripts.screen_photo_ensemble import ARMS, RESTARTS, SEEDS, metrics, summarize
from scripts.train_nofo_candidates import read


GRID = (0.0, 0.125, 0.25, 0.5)
RAW = ROOT / "node_raw_data/amazon_electronics_photo/amazon_electronics_photo.npz"


def averaging_matrix(raw_path):
    with np.load(raw_path, allow_pickle=False) as raw:
        adjacency = sparse.csr_matrix(
            (raw["adj_data"], raw["adj_indices"], raw["adj_indptr"]), shape=tuple(raw["adj_shape"])
        )
    adjacency = (adjacency + adjacency.T).tocsr()
    adjacency.eliminate_zeros()
    adjacency.data[:] = 1
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    adjacency = adjacency + sparse.diags((degree == 0).astype(float))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return sparse.diags(1.0 / degree) @ adjacency


def report(run, out):
    meta = read(run / "protocol.json")
    adj = averaging_matrix(RAW)
    scores = {(a, mode, t): [] for a in ARMS for mode in ("single", "ensemble") for t in GRID}
    for seed in SEEDS:
        folder = run / str(seed)
        summarize(folder, seed, meta["config"], meta["strengths"])
        with np.load(folder / "split.npz", allow_pickle=False) as arr:
            val = arr["val"]
            labels = arr["labels"][val]
        for arm in ARMS:
            members = []
            for restart in RESTARTS:
                with np.load(folder / arm / str(restart) / "probabilities.npz", allow_pickle=False) as arr:
                    members.append(arr["probabilities"])
            for mode, p in (("single", members[0]), ("ensemble", np.mean(members, axis=0))):
                local = adj @ p
                for t in GRID:
                    mixed = (1.0 - t) * p[val] + t * local[val]
                    scores[arm, mode, t].append(metrics(mixed, labels))
    lines = ["# Photo 预测概率邻域平均的验证集筛选", "",
             "使用已有检查点的验证预测。每个节点将自己的概率和邻居概率的等权均值做线性混合。"
             "孤立节点保留原预测。未用测试结果选强度，候选收益需要在新划分上确认。", "",
             "输入协议 SHA256 " + sha256(run / "protocol.json"),
             "原图 SHA256 " + sha256(RAW), ""]
    table(lines, ["模型", "预测模式", "邻域权重", "平均验证准确率 %", "较无混合变化（百分点）", "平均验证 NLL"])
    for (arm, mode, t), values in scores.items():
        acc = 100 * mean(r["accuracy"] for r in values)
        base = 100 * mean(r["accuracy"] for r in scores[arm, mode, 0])
        row(lines, arm, mode, t, "%.3f" % acc, "%+.3f" % (acc-base), "%.5f" % mean(r["nll"] for r in values))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.out)
