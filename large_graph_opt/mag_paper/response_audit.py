"""Audit a selected MAG checkpoint's learned spectral response on a label-free CPU grid."""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys

import torch

from large_graph_opt.mag import train as base
from large_graph_opt.mag_paper import attention_train, grouped_train, polynomial_train as poly, train as paper


POINTS = 2049


def require_digest(path, expected):
    if base.digest(path) != expected:
        raise ValueError(f"SHA-256 differs from training or validation lock: {path}")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def first_step(path, layers):
    # The frozen trainers logged one L2 norm for each entire parameter tensor.
    # Per-group alpha derivatives cannot be reconstructed from that norm.
    data = path.read_bytes()
    grads = json.loads(data)
    keys = ["alpha.weight", *[f"eig_encoder.{kind}.{i}" for i in range(layers)
                              for kind in ("freq_deltas_layers", "freq_bias_layers")]]
    norms = {k: float(grads[k]) for k in keys}
    if any(not math.isfinite(v) or v < 0 for v in norms.values()):
        raise ValueError(f"Invalid first-step gradient norms at {path}")
    return dict(file=path.name, observed_sha256=hashlib.sha256(data).hexdigest(), tensor_l2_norms=norms,
                source_note="Training log; this file's digest is recorded at audit time. The validation lock "
                            "covers the checkpoint. The alpha norm covers every group jointly.")


@torch.no_grad()
def metrics(net, cfg, grouped):
    dtype = net.alpha.weight.dtype
    lam = torch.linspace(0., 2., POINTS, dtype=dtype, device="cpu")
    argument = lam / 2 if cfg["half_lambda"] else lam
    exact = net.alpha(torch.cat(net.eig_encoder(argument), dim=1)).double()
    grid = poly.quadrature(cfg["order"], cfg["quadrature"], cfg["half_lambda"], lam)
    coeff = (grouped_train.coefficients(net, grid) if grouped else poly.coefficients(net, grid)[None, :]).double()
    theta = torch.acos(lam.double() - 1)
    basis = torch.cos(theta[:, None] * torch.arange(cfg["order"] + 1, dtype=torch.float64))
    approx = basis @ coeff.T
    if exact.shape != approx.shape or not torch.isfinite(exact).all() or not torch.isfinite(approx).all():
        raise ValueError("Nonfinite or incompatible learned and polynomial response arrays")
    groups = []
    for group, residual in enumerate((approx - exact).T):
        target = exact[:, group]
        err_norm, target_norm = residual.norm().item(), target.norm().item()
        location = int(residual.abs().argmax().item())
        max_err = abs(residual[location].item())
        peak = target.abs().max().item()
        groups.append(dict(group=group, response_l2=target_norm, error_l2=err_norm,
                           relative_l2=ratio(err_norm, target_norm), max_abs_error=max_err, max_abs_response=peak,
                           max_abs_error_over_max_abs_response=ratio(max_err, peak), lambda_at_max_error=lam[location].item(),
                           response_at_max_error=target[location].item(), approximation_at_max_error=approx[location, group].item(),
                           chebyshev_coefficients=coeff[group].tolist()))
    return groups


def audit(run):
    lock = paper.read(run / "lock.json")
    require_digest(run / "inputs.json", lock["inputs_sha256"])
    record = paper.read(run / "inputs.json")
    cfg = paper.read(run / "config.json")
    if "config_sha256" in lock:
        require_digest(run / "config.json", lock["config_sha256"])
    if "bank_metadata_sha256" not in record and "order" not in cfg:
        return dict(run=str(run), status="skipped", reason="No polynomial spectral operator")
    grouped = "spectral_groups" in cfg
    impl = grouped_train if grouped else poly
    require_digest(Path(impl.__file__), record["train_source_sha256"])
    require_digest(Path(paper.__file__), record["full_trainer_sha256"])
    if grouped:
        require_digest(Path(poly.__file__), record["polynomial_trainer_sha256"])
        require_digest(Path(attention_train.__file__), record["attention_trainer_sha256"])
    ckpt, lock = paper.load_locked(run)
    cfg = ckpt["config"]
    if ((cfg["order"], cfg["quadrature"], cfg["half_lambda"]) !=
            (record["order"], record["quadrature"], record["half_lambda"])):
        raise ValueError(f"Spectral configuration differs from frozen inputs at {run}")
    input_width = ckpt["state"]["linear_encoder.weight"].shape[1]
    net = (grouped_train.build if grouped else paper.build)(cfg, input_width, torch.device("cpu"))
    # Verify the actual archive files resolved by the active PYTHONPATH.
    encoder_module = type(net.eig_encoder).__module__
    source = record["module_sha256"]
    if encoder_module not in source:
        raise ValueError("Missing source fingerprint for the learned nonharmonic encoder")
    for name, digest in source.items():
        if name not in sys.modules:
            raise ValueError(f"Missing loaded training dependency {name}")
        require_digest(Path(inspect.getfile(sys.modules[name])), digest)
    net.load_state_dict(ckpt["state"], strict=True)
    net.eval()
    groups = metrics(net, cfg, grouped)
    return dict(run=str(run), status="audited", entrypoint=Path(impl.__file__).name, seed=cfg["seed"],
                epoch=ckpt["epoch"], checkpoint_sha256=lock["checkpoint_sha256"], lock_sha256=base.digest(run / "lock.json"),
                inputs_sha256=lock["inputs_sha256"], trainer_sha256=record["train_source_sha256"],
                encoder_module=encoder_module, encoder_sha256=source[encoder_module], spectral_groups=len(groups),
                order=cfg["order"], quadrature=cfg["quadrature"], half_lambda=cfg["half_lambda"],
                k=cfg["k"], num_freq=cfg["num_freq"], num_layers=cfg["num_layers"], omega=cfg["omega"],
                delta_min=cfg["delta_min"], attention=cfg.get("attention", "original"), groups=groups,
                first_step=first_step(run / "first_step_gradients.json", cfg["num_layers"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = [r.resolve(strict=True) for r in args.runs]
    if len(set(runs)) != len(runs):
        p.error("Duplicate input run")
    if args.out.resolve() in runs or any(r in args.out.resolve().parents for r in runs):
        p.error("Write the audit report outside the frozen run directories")
    report = dict(device="cpu", grid_points=POINTS, lambda_interval=[0, 2], spacing="uniform including endpoints",
                  approximation="Unweighted response error on the grid. DCT coefficients and direct responses "
                                "are recomputed on CPU in the checkpoint dtype. Chebyshev evaluation and error "
                                "reductions use float64. Relative ratios are null for a zero denominator.",
                  label_files_opened=[], audit_source_sha256=base.digest(Path(__file__)), runs=[audit(r) for r in runs])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write_json(args.out, report)
    print(f"Wrote {args.out} with {sum(r['status'] == 'audited' for r in report['runs'])} polynomial runs")


if __name__ == "__main__":
    main()
