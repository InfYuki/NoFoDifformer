"""Pre-register 24 complete candidates per model and graph using configuration sources only.

Run `python -B -m experiments_20261208.search_space pubmed nofo` for the JSON manifest.
Call build_space(dataset, family) to obtain the same manifest without any training imports.
"""
import argparse
import hashlib
import json
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
FAMILIES = ("grok", "nofo")
TRIALS = 24
GLOBAL_COUNT = 8
COMMON = {
    "k": (1, 2, 3, 4, 5),
    "nlayer": (1, 2, 3),
    # Both attention implementations require at least one channel per head.
    # Pubmed, the smallest class count among these datasets, has three.
    "nheads": (1, 2, 3),
    "hidden_dim": (64, 128),
    "lr": (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02),
    "weight_decay": (0.0, 0.00005, 0.0001, 0.00025, 0.0005, 0.001),
}
for key in ("feat_dropout", "tran_dropout", "prop_dropout"):
    COMMON[key] = tuple(i / 10 for i in range(9))
GROK = {"dim": (8, 16, 32, 64)}
NOFO = {
    "num_freq": (4, 6, 8, 12, 16, 24, 32), "num_layers": (1, 2, 3),
    "Omega": (16.0, 40.0, 45.0, 50.0, 100.0), "delta_min": (0.05, 0.25, 0.5),
    "t": (-0.5, -0.25, 0.0, 0.125, 0.25, 0.5),
}
FIXED = {"epoch": 2000, "patience": 200, "norm": "none"}
# These spectral defaults are used for abbreviated historical shell commands.
# Explicit num_freq controls the readout width, so NoFo's unused dim is omitted.
NOFO_DEFAULTS = dict(num_freq=8, num_layers=1, Omega=50.0, delta_min=0.25, t=0.0)
OFFICIAL_MODEL = "grokformer_reproduction/upstream/model.py"
OFFICIAL_HASH = "75603283b966eb08574549e034f0ea8a042780c20889823f23513204689fa74f"
RETUNED = ("cora", "pubmed", "actor")
EXTRA_GROK = ("cora", "citeseer")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def shell_rows(content, prefixes, dataset):
    """Return active commands in source order. Shell comments never rank candidates."""
    for number, line in enumerate(content.splitlines(), 1):
        tokens = shlex.split(line, comments=True)
        for prefix in prefixes:
            if tokens[:len(prefix)] == prefix:
                options = dict(zip(tokens[len(prefix)::2], tokens[len(prefix) + 1::2]))
                if options.get("--dataset") == dataset:
                    yield number, {key[2:]: value for key, value in options.items()}
                break


def stratified_rows(dataset, dimensions):
    """Permute eight evenly spaced ranks independently per field using SHA-256."""
    rows = [{} for _ in range(GLOBAL_COUNT)]
    for key, values in dimensions.items():
        order = sorted(range(GLOBAL_COUNT), key=lambda i: digest(f"20261208/{dataset}/{key}/{i}".encode()))
        for rank, index in enumerate(order):
            level = round(rank * (len(values) - 1) / (GLOBAL_COUNT - 1))
            rows[index][key] = values[level]
    return rows


def build_space(dataset, family, root=ROOT):
    """Return source byte hashes, candidate-construction rules, domains and ordered candidates."""
    if dataset not in DATASETS or family not in FAMILIES:
        raise ValueError(f"Unknown dataset/family: {dataset}/{family}")
    root = Path(root)
    nofo = family == "nofo"
    dimensions = dict(COMMON, **(NOFO if nofo else GROK))
    fixed = dict(FIXED)
    if nofo:
        fixed["weight_penalty"] = 1e-4
    hashes = {}
    candidates = []
    seen = {}

    def source(name):
        data = (root / name).read_bytes()
        hashes[name] = digest(data)
        return data.decode("utf-8-sig")

    def normalize(settings):
        defaults = dict(NOFO_DEFAULTS) if nofo else {}
        defaults.update(settings)
        config = dict(fixed)
        for key, levels in dimensions.items():
            config[key] = type(levels[0])(defaults[key])
            if config[key] not in levels:
                raise ValueError(f"{dataset}/{family}: {key}={config[key]} outside declared grid")
        return config

    def add(settings, origin):
        config = normalize(settings)
        identity = tuple(config.items())
        if identity in seen:
            seen[identity]["also_from"].append(origin)
            return False
        row = dict(id=len(candidates), origin=origin, also_from=[], config=config)
        candidates.append(row)
        seen[identity] = row
        return True

    def frozen(name, arm):
        record = json.loads(source(name))
        if record["arm"] != arm:
            raise ValueError(f"{name}: expected {arm}")
        return record["config"]

    source("experiments_20261208/search_space.py")
    source(OFFICIAL_MODEL)
    if hashes[OFFICIAL_MODEL] != OFFICIAL_HASH:
        raise ValueError("Archived official GrokFormer model differs from the pinned upstream source")
    commit = source("grokformer_reproduction/upstream_commit.txt").strip()
    joint_dir = f"output/nofo_joint_optuna/{dataset}/{'original' if nofo else 'grok'}"
    operator_dir = f"output/nofo_operators/{dataset}"
    if nofo:
        for name in ("models/nofo_multiscale.py", "models/model_DTGFKAN.py",
                     "models/nofo_output_filter.py", "scripts/train.py"):
            source(name)
        band = f"{operator_dir}/band_residual/frozen.json"
        latest = f"output/nofo_band_retune/{dataset}/band_residual/frozen.json" if dataset in RETUNED else band
        current = frozen(latest, "band_residual")
        head_source = "output/nofo_output_filter/frozen.json"
        head = json.loads(source(head_source))["datasets"][dataset]
        if head["nofo_frozen_sha256"] != hashes[latest]:
            raise ValueError(f"{dataset}: historical validation head and backbone do not match")
        add(dict(current, t=head["t"]), f"{latest} + {head_source}#datasets/{dataset}/t")
        add(current, latest)
        if latest != band:
            add(frozen(band, "band_residual"), band)
    else:
        if dataset in EXTRA_GROK:
            path = f"{operator_dir}/grok/frozen.json"
            add(frozen(path, "grok"), path)
    joint_path = f"{joint_dir}/frozen.json"
    add(frozen(joint_path, "original" if nofo else "grok"), joint_path)
    proto = f"{joint_dir}/protocol.json"
    add(json.loads(source(proto))["anchor_config"], f"{proto}#anchor_config")

    official = "grokformer_reproduction/upstream/run.sh"
    for number, args in shell_rows(source(official), [["python", "train.py"]], dataset):
        add(args, f"{official}:{number}")
    manual_path = "scripts/run.sh"
    programs = ["scripts.train", "scripts.train_AS"] if nofo else ["scripts.train_org"]
    prefixes = [["python", "-m", program] for program in programs]
    manual = []
    for number, args in shell_rows(source(manual_path), prefixes, dataset):
        add(args, f"{manual_path}:{number}")
        if "num_freq" in args or not nofo:
            manual.append(normalize(args))
    if nofo and dataset == "cora":
        path = "configs/cora_nlayer2_k2_nf32.json"
        add(json.loads(source(path))["config"], path)
    if len(candidates) >= TRIALS - GLOBAL_COUNT:
        raise ValueError("The registered anchors leave no room for local exploration")
    anchor_count = len(candidates)

    # Use one center from the latest frozen configuration and one from the first
    # fully specified manual setting. Cycle through both centers and axis order.
    centers = [candidates[0]["config"]]
    if manual and manual[0] != centers[0]:
        centers.append(manual[0])
    local_keys = ["k", "lr", "num_freq" if nofo else "dim", "nlayer", "weight_decay",
                  "nheads", "feat_dropout", "tran_dropout", "prop_dropout", "hidden_dim"]
    if nofo:
        local_keys.extend(["num_layers", "Omega", "delta_min", "t"])
    for step in range(2 * len(local_keys)):
        key = local_keys[step % len(local_keys)]
        for center_index, center in enumerate(centers):
            levels = dimensions[key]
            original = levels.index(center[key])
            direction = 1 if (step // len(local_keys) + center_index) % 2 == 0 else -1
            index = original + direction
            if not 0 <= index < len(levels):
                index = original - direction
            add(dict(center, **{key: levels[index]}), f"local:center={seen[tuple(center.items())]['id']}/{key}")
            if len(candidates) == TRIALS - GLOBAL_COUNT:
                break
        if len(candidates) == TRIALS - GLOBAL_COUNT:
            break
    if len(candidates) != TRIALS - GLOBAL_COUNT:
        raise ValueError("Too few distinct local configurations")
    for i, row in enumerate(stratified_rows(dataset, dimensions)):
        if not add(row, f"global:{i}"):
            raise ValueError("Pre-registered global candidate duplicates an earlier configuration")
    return dict(
        dataset=dataset, family=family, architecture="band_residual+SpectralLogitFilter" if nofo else "GrokFormer",
        upstream_commit=commit, source_sha256=hashes,
        search_space={key: list(values) for key, values in dimensions.items()}, fixed=fixed,
        selection_rule=[
            "Deduplicate exact effective configurations from predeclared validation freezes and active shell commands in file order.",
            "Fill through slot 16 with adjacent single-field changes cycling over the latest freeze and first complete manual command.",
            "Fill slots 17-24 with eight deterministic, independently permuted stratified levels per field; common fields are paired across models.",
            "Every configuration, including its output strength when applicable, consumes one validation candidate.",
        ],
        counts=dict(anchor=anchor_count, local=TRIALS-GLOBAL_COUNT-anchor_count, global_stratified=GLOBAL_COUNT),
        candidates=candidates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("family", choices=FAMILIES)
    options = parser.parse_args()
    print(json.dumps(build_space(options.dataset, options.family), indent=2))
