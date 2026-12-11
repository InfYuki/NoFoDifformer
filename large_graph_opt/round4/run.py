"""Train and replay fourth-round large-graph experiments with the registered splits."""

import hashlib
import math
from pathlib import Path

import numpy as np

from large_graph_opt.round3.run import argument_parser, run, validate_protocol


def load_basis(path):
    """Load only spectral inputs. Features, targets and splits come from the official cache."""
    import torch

    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return torch.from_numpy(data["e"]), torch.from_numpy(data["u"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        return data["e"], data["u"]
    if isinstance(data, (tuple, list)) and len(data) in (2, 4):
        return data[0], data[1]
    raise ValueError("Expected an e/u pair or the native (e, u, x, y) graph.pt format")


def prepare_inputs(args, e, u, x):
    import torch

    if args.basis is not None:
        points, vectors = load_basis(args.basis)
        if not all(isinstance(t, torch.Tensor) and t.is_floating_point() for t in (points, vectors)):
            raise ValueError("The spectral basis must contain floating point e and u tensors")
        if (points.ndim != 1 or not 0 < len(points) <= len(x)
                or vectors.shape != (len(x), len(points))):
            raise ValueError("Expected eigenvalues [rank] and eigenvectors [nodes, rank]")
        e = points.to(e.dtype).contiguous()
        u = vectors.to(u.dtype).contiguous()
        if not torch.isfinite(e).all() or not torch.isfinite(u).all():
            raise ValueError("The spectral basis contains nonfinite values")
    metadata = dict(
        basis_source="official_cache" if args.basis is None else "external",
        basis_rank=e.numel(),
        basis_vectors_sha256=hashlib.sha256(u.contiguous().numpy().data).hexdigest(),
        extra_features=None,
    )
    if args.extra_features is not None:
        extra = np.load(args.extra_features, allow_pickle=False)
        if (not isinstance(extra, np.ndarray) or extra.dtype != np.float32
                or extra.ndim != 2 or extra.shape[0] != len(x) or extra.shape[1] == 0):
            raise ValueError("Expected a float32 .npy matrix [nodes, features] aligned to the official cache")
        extra = np.ascontiguousarray(extra)
        if not np.isfinite(extra).all():
            raise ValueError("Extra features contain nonfinite values")
        metadata["extra_features"] = dict(shape=list(extra.shape), dtype=str(extra.dtype),
                                          sha256=hashlib.sha256(extra.data).hexdigest())
        x = torch.cat((x, torch.from_numpy(extra)), dim=1)
    return e, u, x, metadata


def augment_model(net, args):
    if args.augment != "none":
        from large_graph_opt.round4.enhancements import install

        install(net, args.augment)


def main():
    parser = argument_parser(__doc__)
    parser.add_argument("--basis", type=Path, help="Spectral e/u .npz, e/u .pt pair, or native graph.pt")
    parser.add_argument("--extra-features", type=Path, help="Node-aligned float32 feature matrix in .npy format")
    parser.add_argument("--k", type=int, default=3, help="Number of spectral orders")
    parser.add_argument("--num-freq", "--nf", type=int, default=8, help="Frequencies per order")
    parser.add_argument("--freq-no-decay", action="store_true", help="Exclude frequency deltas and biases from Adam weight decay")
    parser.add_argument("--ffn-width", type=int, help="Intermediate width of the shared FFN")
    parser.add_argument("--graph-depth", type=int, default=3, help="Number of shared graph block applications")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden graph state width")
    parser.add_argument("--ffn-activation", choices=("gelu", "silu"), default="gelu")
    parser.add_argument("--readout-dropout", type=float, help="Dropout before the classifier")
    parser.add_argument("--kv-dropout", type=float, help="Dropout on the attention K/V products")
    parser.add_argument("--lr", type=float, default=.005)
    parser.add_argument("--decay", type=float, default=.0005)
    parser.add_argument("--augment", choices=("none", "group4", "local_readout"), default="none")
    args = parser.parse_args()
    validate_protocol(parser, args)
    if args.k < 1 or args.num_freq < 1 or (args.ffn_width is not None and args.ffn_width < 1):
        parser.error("--k, --num-freq and --ffn-width must be positive")
    if args.graph_depth < 1 or args.hidden_dim < 2:
        parser.error("--graph-depth must be positive and --hidden-dim must be at least 2 for two attention heads")
    for name in ("readout_dropout", "kv_dropout"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.decay) or args.decay < 0:
        parser.error("Expected finite --lr > 0 and --decay >= 0")
    run(args, prepare_inputs=prepare_inputs, augment_model=augment_model)


if __name__ == "__main__":
    main()
