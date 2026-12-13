"""Create length-bounded SciBERT inputs, indexed by the selected Chebyshev node IDs."""
import argparse
import hashlib
import json
import re
from itertools import islice
from pathlib import Path

import numpy as np
from tokenizers import BertWordPieceTokenizer


BRACKETED_CATEGORY = re.compile(
    r"\[(?:cs|eess|math|stat|physics|q-bio|q-fin|econ|astro-ph|cond-mat|nlin)\.[a-z-]{2,12}\]",
    flags=re.IGNORECASE,
)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned(path, ids):
    with path.open(encoding="utf-8", errors="replace") as stream:
        line = next(stream, None)
        for node in ids:
            if line is not None:
                key, text = line.rstrip("\r\n").split("\t", 1)
                if int(key) < node:
                    raise ValueError(f"Unmatched or duplicate id {key} in {path}")
                if int(key) == node:
                    line = next(stream, None)
                    yield BRACKETED_CATEGORY.sub(" ", text).strip()
                    continue
            yield ""
        if line is not None:
            raise ValueError(f"Trailing text rows in {path}")


def tokenize(args):
    ids = np.load(args.ids, allow_pickle=False)
    if ids.shape != (1546782,) or ids.dtype != np.int64 or np.any(np.diff(ids) <= 0):
        raise ValueError("Unexpected official query IDs")
    sources = ["title", "abstract"] if args.abstract else ["title"]
    metadata = dict(id_sha256=checksum(args.ids), vocab_sha256=checksum(args.vocab),
                    length=args.length, rows=len(ids), sources={},
                    removed_category_pattern=BRACKETED_CATEGORY.pattern)
    for name in sources:
        stats = json.loads((args.root / (name + ".json")).read_text())
        if (stats["id_sha256"] != metadata["id_sha256"]
                or stats["sha256"] != checksum(args.root / (name + ".tsv"))):
            raise ValueError(f"Text provenance error for {name}")
        metadata["sources"][name] = stats
    tokenizer = BertWordPieceTokenizer(str(args.vocab), lowercase=True)
    if tokenizer.token_to_id("[PAD]") != 0 or tokenizer.get_vocab_size() > 65536:
        raise ValueError("Invalid vocabulary")
    tokenizer.enable_truncation(max_length=args.length)
    tokenizer.enable_padding(length=args.length)
    records = aligned(args.root / "title.tsv", ids)
    if args.abstract:
        records = zip(records, aligned(args.root / "abstract.tsv", ids))
    args.out.mkdir(parents=True, exist_ok=False)
    tmp = args.out / "tokens.partial"
    tokens = np.lib.format.open_memmap(tmp, dtype=np.uint16, mode="w+", shape=(len(ids), args.length))
    counts = 0
    for start in range(0, len(ids), 8192):
        batch = list(islice(records, 8192))
        encoded = tokenizer.encode_batch(batch, add_special_tokens=True)
        rows = np.asarray([e.ids for e in encoded], dtype=np.uint16)
        missing = np.asarray([not any(v) if isinstance(v, tuple) else not v for v in batch])
        rows[missing] = 0
        counts += int(missing.sum())
        tokens[start:start + len(rows)] = rows
        if start % (16 * 8192) == 0:
            print(f"Encoded {start + len(rows)} / {len(ids)}", flush=True)
    if next(records, None) is not None or start + len(rows) != len(ids):
        raise ValueError("Incomplete text alignment")
    tokens.flush()
    del tokens
    path = args.out / "tokens.npy"
    tmp.replace(path)
    metadata.update(missing=counts, tokens_sha256=checksum(path))
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ids", "vocab", "root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--abstract", action="store_true")
    tokenize(p.parse_args())
