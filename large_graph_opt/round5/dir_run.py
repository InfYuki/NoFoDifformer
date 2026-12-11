"""Train or replay the arxiv citation-direction experiment."""

import json

import numpy as np

from large_graph_opt.round3.run import argument_parser, digest, run, save_json, validate_protocol
from large_graph_opt.round5.run import TrainingRecipe, load_data


def main():
    from large_graph_opt.round5.directed import DIRECTIONS, build_operator, install

    parser = argument_parser(__doc__)
    parser.add_argument("--direction", choices=DIRECTIONS, default="default")
    args = parser.parse_args()
    validate_protocol(parser, args)
    if (args.dataset, args.arm, args.preset) != ("ogbn-arxiv", "quadratic", "default"):
        parser.error("Direction comparisons require --dataset ogbn-arxiv --arm quadratic --preset default")

    operator = None
    # The common input hook also records the augmentation label in model config.
    args.augment = args.direction

    def prepare(args, e, u, x):
        nonlocal operator
        if args.edges is None:
            edges = np.loadtxt(args.root / "arxiv/raw/edge.csv.gz", delimiter=",", dtype=np.int64, ndmin=2)
        else:
            with np.load(args.edges, allow_pickle=False) as archive:
                edges = archive["edges"]
        operator, info = build_operator(edges, len(x), args.direction)
        return e, u, x, dict(direction=args.direction, direction_graph=info)

    def augment(net, args):
        nonlocal operator
        install(net, args.direction, operator)
        operator = None

    if args.test:
        required = dict(dataset=args.dataset, unit=args.unit, seed=args.seed, arm=args.arm, preset=args.preset,
                        recipe="default", direction=args.direction, checkpoint_sha256=digest(args.out / "checkpoint.pt"))
        entries = json.loads(args.lock.read_text(encoding="utf-8-sig"))["checkpoints"]
        if not any(all(entry.get(k) == v for k, v in required.items()) for entry in entries):
            raise ValueError("Requested checkpoint and direction are absent from the test lock")
    run(args, prepare_inputs=prepare, augment_model=augment, strategy=TrainingRecipe("default"), data_loader=load_data)
    if args.test:
        path = args.out / "official_test.json"
        result = json.loads(path.read_text())
        result.update(direction=args.direction, lock_sha256=digest(args.lock))
        save_json(path, result)


if __name__ == "__main__":
    main()
