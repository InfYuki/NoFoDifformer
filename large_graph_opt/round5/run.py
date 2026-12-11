"""Compare training recipes for the registered arxiv quadratic model on the original partitions."""

from contextlib import contextmanager
import math

import numpy as np

from large_graph_opt.round3.run import argument_parser, run, validate_protocol


RECIPES = ("default", "ema98", "ema995", "smooth05", "adamw", "cosine")


class TrainingRecipe:
    def __init__(self, name):
        self.name = name
        self.rate = {"ema98": .98, "ema995": .995}.get(name)
        self.smoothing = .05 if name == "smooth05" else 0.
        self.averages = []
        self.description = dict(optimizer="AdamW" if name == "adamw" else "Adam", label_smoothing=self.smoothing,
                                schedule="cosine" if name == "cosine" else "constant",
                                min_lr=.0005 if name == "cosine" else .005, ema_decay=self.rate,
                                selection_weights="bias_corrected_post_step_ema" if self.rate else "model")

    def optimizer(self, groups, lr):
        import torch

        cls = torch.optim.AdamW if self.name == "adamw" else torch.optim.Adam
        return cls(groups, lr=lr)

    def loss(self, logits, labels):
        from torch.nn.functional import cross_entropy

        if self.smoothing:
            return cross_entropy(logits, labels, label_smoothing=self.smoothing)
        return cross_entropy(logits, labels)

    def start_epoch(self, optimizer, epoch, budget, lr):
        if self.name == "cosine":
            progress = (epoch - 1) / max(1, budget - 1)
            minimum = self.description["min_lr"]
            value = minimum + (lr - minimum) * .5 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = value

    @contextmanager
    def selection_weights(self, model, step):
        if self.rate is None:
            yield
            return
        import torch

        with torch.no_grad():
            params = [p for p in model.parameters() if p.requires_grad]
            if not self.averages:
                self.averages = [p.detach().clone() for p in params]
            else:
                # Normalized geometric weights over optimizer updates 1..step.
                fraction = (1 - self.rate) / (1 - self.rate ** step)
                for average, p in zip(self.averages, params):
                    average.lerp_(p.detach(), fraction)
            # Preserve live Parameter identities and Adam states across evaluation.
            # The best checkpoint is serialized synchronously inside this context.
            originals = [p.detach() for p in params]
            try:
                for p, average in zip(params, self.averages):
                    p.data = average
                yield
            finally:
                for p, original in zip(params, originals):
                    p.data = original


class OfficialPartitions:
    """Open each split member on first use; test is requested only by locked replay."""

    def __init__(self, path, split_id, nodes):
        self.path, self.split_id, self.nodes = path, split_id, nodes
        self.cache = {}

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(3)[index])
        if index not in self.cache:
            name = ("train", "valid", "test")[index]
            with np.load(self.path, allow_pickle=False) as data:
                ids = data[f"{name}_{self.split_id}"]
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or
                    ids.min() < 0 or ids.max() >= self.nodes or np.unique(ids).size != ids.size):
                raise ValueError(f"Invalid {name} indices in {self.path}")
            if any(np.intersect1d(ids, other).size for other in self.cache.values()):
                raise ValueError(f"Overlapping {name} partition in {self.path}")
            if index == 2 and (len(self.cache) != 2 or ids.size + sum(map(len, self.cache.values())) != self.nodes):
                raise ValueError("Incomplete official partitions")
            self.cache[index] = ids
        return self.cache[index]


def load_data(dataset, root, split_id):
    import torch

    folder = root / dataset
    e, u, x, y = torch.load(folder / "graph.pt", map_location="cpu", weights_only=True)
    nodes = x.size(0)
    if (x.ndim != 2 or y.numel() != nodes or e.ndim != 1 or
            not 0 < e.numel() <= nodes or u.shape != (nodes, len(e))):
        raise ValueError(f"Invalid official graph tensors in {folder}")
    return (e, u, x, y.reshape(-1).long()), OfficialPartitions(folder / "splits.npz", split_id, nodes)


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--recipe", choices=RECIPES, default="default")
    args = parser.parse_args()
    validate_protocol(parser, args)
    if (args.dataset, args.arm, args.preset) != ("ogbn-arxiv", "quadratic", "default"):
        parser.error("Training recipe comparisons use --dataset ogbn-arxiv --arm quadratic --preset default")
    run(args, strategy=TrainingRecipe(args.recipe), data_loader=load_data)


if __name__ == "__main__":
    main()
