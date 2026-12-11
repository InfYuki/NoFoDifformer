"""Train, validate or replay a final-round architecture on its locked backbone."""

import json
import math
from pathlib import Path

from large_graph_opt.round3.run import argument_parser, digest, run, save_json, validate_protocol
from large_graph_opt.round4.run import prepare_inputs
from large_graph_opt.round5.run import load_data


def prepare(args, eigenvalues, vectors, features):
    e, u, x, metadata = prepare_inputs(args, eigenvalues, vectors, features)
    metadata.update(variant=args.config_name, architecture_variant=args.variant)
    # The augmentation hook fills this dict after model construction. The
    # shared training loop then saves its effective values with the weights.
    metadata["effective_dropout"] = args.effective_dropout
    if args.cache_path is not None:
        metadata["full_spectrum_cache_sha256"] = digest(args.cache_path)
    return e, u, x, metadata


def main():
    from large_graph_opt.round6 import attention, kan_blocks

    full_variants = ("full_fixed", "full_learned")
    transformer_variants = ("swiglu", "residual_block")
    variants = sorted({"default", *attention.VARIANTS, *kan_blocks.VARIANTS, *full_variants, *transformer_variants})
    parser = argument_parser(__doc__)
    parser.add_argument("--variant", choices=variants, default="baseline")
    parser.add_argument("--config-name", help="Manifest label when tuning a backbone's training settings")
    parser.add_argument("--feature-root", type=Path, default=Path("features"), help="Full-spectrum cache directory")
    parser.add_argument("--extra-features", type=Path, help="Node-aligned float32 feature matrix")
    parser.add_argument("--graph-depth", type=int, help="Shared graph block applications, Roman 4 or arxiv 3 by default")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ffn-width", type=int)
    parser.add_argument("--lr", type=float, default=.005)
    parser.add_argument("--decay", type=float, default=.0005)
    parser.add_argument("--kv-dropout", type=float)
    parser.add_argument("--readout-dropout", type=float)
    parser.add_argument("--input-dropout", type=float, help="Dropout on node inputs before the encoder")
    parser.add_argument("--block-dropout", type=float, help="Dropout on attention and FFN block outputs")
    args = parser.parse_args()
    validate_protocol(parser, args)
    roman = args.dataset == "roman-empire"
    expected_arm = "baseline" if roman else "quadratic"
    if args.arm != expected_arm or args.preset != "default":
        parser.error(f"{args.dataset} requires --arm {expected_arm} --preset default")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.decay) or args.decay < 0:
        parser.error("Expected finite --lr > 0 and --decay >= 0")
    for name in ("kv_dropout", "readout_dropout", "input_dropout", "block_dropout"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.graph_depth is None:
        args.graph_depth = 4 if roman else 3
    if args.graph_depth < 1 or args.hidden_dim < 2 or (args.ffn_width is not None and args.ffn_width < 1):
        parser.error("Expected graph depth >= 1, hidden width >= 2 and FFN width >= 1")
    args.basis = None
    args.augment = args.variant
    args.config_name = args.config_name or args.variant
    args.effective_dropout = {}
    args.cache_path = None
    if args.variant in full_variants:
        from large_graph_opt.round6 import full_spectrum

        args.cache_path = full_spectrum.cache_path(args.dataset, root=args.feature_root)

    def augment(model, config):
        if config.input_dropout is not None:
            model.feat_dp1.p = config.input_dropout
        if config.block_dropout is not None:
            model.mha_dropout.p = model.ffn_dropout.p = config.block_dropout
        if config.cache_path is not None:
            full_spectrum.attach(model, config.variant, config.cache_path)
        elif config.variant in transformer_variants:
            from large_graph_opt.round6 import transformer

            transformer.attach(model, config.variant)
        elif config.variant not in ("default", "baseline"):
            module = attention if config.variant in attention.VARIANTS else kan_blocks
            module.attach(model, config.variant)
        config.effective_dropout.update(input=model.feat_dp1.p, readout=model.feat_dp2.p,
                                        attention_output=model.mha_dropout.p, ffn_output=model.ffn_dropout.p,
                                        kv=model.mha.att_dropout.p, propagation=model.prop_dropout.p)

    if args.test:
        record = args.out / "official_validation.json"
        identity = {k: getattr(args, k) for k in ("dataset", "unit", "seed", "arm", "preset")}
        identity["variant"] = args.config_name
        identity["checkpoint_sha256"] = digest(args.out / "checkpoint.pt")
        entries = json.loads(args.lock.read_text(encoding="utf-8"))["checkpoints"]
        matching = [entry for entry in entries if all(entry.get(k) == v for k, v in identity.items())]
        if len(matching) != 1:
            raise ValueError("Expected one locked checkpoint for this architecture and official unit")
        if "validation_sha256" in matching[0] and matching[0]["validation_sha256"] != digest(record):
            raise ValueError("Official validation report differs from its test lock")

    run(args, prepare_inputs=prepare, augment_model=augment, data_loader=load_data)

    if args.test:
        path = args.out / "official_test.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result.update(variant=args.config_name, architecture_variant=args.variant, lock_sha256=digest(args.lock))
        save_json(path, result)


if __name__ == "__main__":
    main()
