"""Extract official training years and construct globally normalized recency weights."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

import numpy as np


def checked_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids):
        raise ValueError("Expected a nonempty 1-D integer training index")
    ids = np.asarray(ids, dtype='<i8')
    if ids.min() < 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("Negative or duplicate training node ID")
    return ids


class StoredMember:
    """Seek directly inside an outer ZIP_STORED member without scanning other graph arrays."""
    def __init__(self, fp, info):
        self.fp = fp
        fp.seek(info.header_offset)
        header = fp.read(30)
        if header[:4] != b'PK\x03\x04':
            raise ValueError("Invalid local ZIP header")
        name_len, extra_len = struct.unpack_from('<HH', header, 26)
        self.start = info.header_offset + 30 + name_len + extra_len
        self.size = info.file_size
        self.seek(0)

    def tell(self):
        return self.fp.tell() - self.start

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        pos = (0, self.tell(), self.size)[whence] + offset
        if pos < 0:
            raise OSError("Seek before ZIP member")
        self.fp.seek(self.start + pos)
        return pos

    def read(self, n=-1):
        remaining = max(0, self.size - self.tell())
        return self.fp.read(remaining if n < 0 else min(n, remaining))


@contextmanager
def year_member(source):
    with ZipFile(source) as outer:
        if 'node_year.npy' in outer.namelist():
            with outer.open('node_year.npy') as years:
                yield years
            return
        files = [info for info in outer.infolist()
                 if info.filename == 'raw/data.npz' or info.filename.endswith('/raw/data.npz')]
        if len(files) != 1:
            raise ValueError("Expected node_year.npy in data.npz or a unique raw/data.npz in the OGB zip")
        info = files[0]
        if info.compress_type == ZIP_STORED:
            with open(source, 'rb') as fp, ZipFile(StoredMember(fp, info)) as raw, raw.open('node_year.npy') as years:
                yield years
        else:
            # May decompress the outer member to seek; no second graph archive is written.
            with outer.open(info) as nested, ZipFile(nested) as raw, raw.open('node_year.npy') as years:
                yield years


def extract(source, ids):
    order = np.argsort(ids)
    sorted_ids = ids[order]
    out = np.zeros(len(ids), dtype=np.int16)
    with year_member(source) as f:
        version = np.lib.format.read_magic(f)
        if version not in ((1, 0), (2, 0)):
            raise ValueError(f"Unsupported NPY version {version}")
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, _, dtype = read_header(f)
        if len(shape) not in (1, 2) or shape[1:] not in ((), (1,)) or dtype.kind not in 'iuf':
            raise ValueError(f"Unexpected node_year array {shape}, {dtype}")
        if sorted_ids[-1] >= shape[0]:
            raise ValueError("Train ID out of bounds")
        for lo in range(0, shape[0], 1 << 20):
            hi = min(shape[0], lo + (1 << 20))
            raw = f.read((hi - lo) * dtype.itemsize)
            block = np.frombuffer(raw, dtype=dtype, count=hi - lo)
            left, right = np.searchsorted(sorted_ids, (lo, hi))
            vals = block[sorted_ids[left:right] - lo]
            known = (vals > 0) & np.isfinite(vals)
            if np.any((vals[known] > 2017) | (vals[known] != np.floor(vals[known]))):
                raise ValueError("Training year exceeds official 2017 cutoff or is fractional")
            out[order[left:right]] = np.where(known, vals, 0).astype(np.int16)
        if f.read(1):
            raise ValueError("Unexpected trailing bytes in node_year.npy")
    return out


def fingerprint(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype='<i8').tobytes()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def rank_train_weights(year_cache, train_ids, rank, world, half_life=12.0, floor=0.5):
    """Return float32 weights in Tables.split's rank-local, node-ID-sorted order."""
    year_cache = Path(year_cache)
    ids_path = train_ids if isinstance(train_ids, (str, Path)) else getattr(train_ids, 'filename', None)
    if isinstance(train_ids, (str, Path)):
        train_ids = np.load(ids_path, mmap_mode='r', allow_pickle=False)
    ids = checked_ids(train_ids)
    if not 0 <= rank < world <= len(ids) or not math.isfinite(half_life) or half_life <= 0 or not 0 < floor <= 1:
        raise ValueError("Invalid rank, world size, half-life or recency floor")
    if year_cache.suffix == '.npy':
        meta = json.loads(year_cache.with_name('metadata.json').read_text(encoding='utf8'))
        if ids_path is None:
            raise ValueError("Pass the path to train.npy or its full memmap to verify the .npy file hash")
        if (meta['source'] != 'papers100M-bin/raw/data.npz!node_year.npy'
                or meta['alignment'] != 'same row order as papers100m_cheb2/train.npy'
                or meta['train_ids_sha256'] != file_digest(ids_path)
                or meta['year_sha256'] != file_digest(year_cache)
                or not np.array_equal(ids, np.load(ids_path, mmap_mode='r', allow_pickle=False))):
            raise ValueError("Year cache provenance, checksum or training row order mismatch")
        year = np.load(year_cache, allow_pickle=False, mmap_mode='r')
        if (meta['n'] != len(ids) or str(year.dtype) != meta['dtype']
                or int(year.min()) != meta['min'] or int(year.max()) != meta['max']):
            raise ValueError("Year cache statistics mismatch")
    else:
        with np.load(year_cache, allow_pickle=False) as cache:
            if cache['train_sha256'].item() != fingerprint(ids):
                raise ValueError("Training IDs/order differ from the extraction split")
            year = cache['train_year']
    if year.shape != ids.shape or year.dtype.kind not in 'iu' or np.any(year > 2017):
        raise ValueError("Invalid training year cache")
    known = year > 0
    weights = np.ones(len(ids), dtype=np.float64)
    if np.any(known):
        raw = np.maximum(floor, np.exp2((year[known].astype(np.float64) - 2017) / half_life))
        weights[known] = raw / raw.mean(dtype=np.float64)
    lo, hi = len(ids) * rank // world, len(ids) * (rank + 1) // world
    return weights[lo:hi][np.argsort(ids[lo:hi])].astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'train-ids', 'out'):
        p.add_argument('--' + flag, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output already exists")
    ids = checked_ids(np.load(args.train_ids, allow_pickle=False))
    years = extract(args.source, ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open('wb') as f:
            np.savez_compressed(f, train_year=years, train_sha256=fingerprint(ids))
        os.link(tmp, args.out)  # Atomic publication without overwriting an existing cache.
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(dict(train_nodes=len(ids), missing=int((years == 0).sum()), out=str(args.out))))


if __name__ == '__main__':
    main()
