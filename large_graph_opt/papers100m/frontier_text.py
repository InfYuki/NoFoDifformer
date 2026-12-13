"""Stream the Stanford OGB paperinfo.zip title/abstract entries by raw node ID.

Example:
    python frontier_text.py --root paper_text --ids query_ids.npy

query_ids.npy is the sorted union of the three official ogbn-papers100M split
arrays. There are no class labels in the inputs. Output TSV files have no
header. Each row contains an OGB node index and its UTF-8 text. A missing
document produces no row, so consumers must join on index, never row number.

Re-run with the same directory to continue. Add --entries title to fetch
only titles. Use --verify-only with --ids to recheck existing results offline.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import random
import re
import threading
import time
import zlib

import numpy as np
import requests

URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_papers100M/paperinfo.zip"
ZIP_SIZE = 36_366_182_617
PART = 4 * 1024**2
LOCAL = threading.local()
LOG_LOCK = threading.Lock()


@dataclass(frozen=True)
class Entry:
    name: str
    start: int
    nbytes: int
    raw_size: int
    crc: int

    def parts(self, root):
        for offset in range(0, self.nbytes, PART):
            a = self.start + offset
            b = min(a + PART, self.start + self.nbytes)
            yield root / self.name / f"{a}-{b}.part", a, b


# ZIP64 central directory, offsets exclude each local header. Both are raw DEFLATE.
ENTRIES = {
    "title": Entry("title", 31592039101, 4774143106, 9971316516, 0x21CF846C),
    "abstract": Entry("abstract", 167, 31592038833, 88408236733, 0xF6F5F550),
}


def log(*args):
    with LOG_LOCK:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def fetch(part):
    path, start, end = part
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
    tmp = path.with_suffix(".tmp")
    for attempt in range(14):
        try:
            # Keep even a partially received chunk. Avoid repeating megabytes
            # on slow links that time out near the end of a response.
            offset = start + (tmp.stat().st_size if tmp.exists() else 0)
            if offset > end:
                raise ValueError(f"unexpected partial file size {tmp}")
            if offset < end:
                expected = f"bytes {offset}-{end-1}/{ZIP_SIZE}"
                with LOCAL.http.get(URL, headers={"Range": f"bytes={offset}-{end-1}",
                                     "Accept-Encoding": "identity"},
                                    stream=True, timeout=(24, 45)) as r:
                    if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                        raise IOError(f"{r.status_code} range {r.headers.get('Content-Range')}")
                    with tmp.open("ab") as out:
                        for block in r.iter_content(chunk_size=64*1024):
                            out.write(block)
            if tmp.stat().st_size != end - start:
                raise IOError(f"short read {tmp.stat().st_size}")
            os.replace(tmp, path)
            return end - start, attempt
        except (requests.RequestException, OSError) as exc:
            if attempt in (0, 3, 8, 13):
                log("retry", path.name, attempt + 1, str(exc)[:180])
            if attempt == 13:
                raise
            time.sleep(min(20, 1.6**attempt) + random.random())


def download(root, entry, workers):
    (root / entry.name).mkdir(parents=True, exist_ok=True)
    todo = [(p, a, b) for p, a, b in entry.parts(root)
            if not p.is_file() or p.stat().st_size != b - a]
    need = sum(b - a for _, a, b in todo)
    log(entry.name, "remaining parts", len(todo), "bytes", need)
    start = last = time.monotonic()
    done = retried = count = 0
    target = min(workers, 24)
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        tasks = iter(todo)
        while True:
            while len(pending) < target:
                part = next(tasks, None)
                if part is None:
                    break
                pending.add(pool.submit(fetch, part))
            if not pending:
                break
            finished, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for task in finished:
                n, retries = task.result()
                done += n
                retried += int(retries > 0)
                count += 1
            now = time.monotonic()
            if now - last >= 15 or done == need or (last == start and count):
                speed = done / max(0.001, now - start)
                log(entry.name, f"{(entry.nbytes-need+done)/entry.nbytes:.2%}",
                    f"{speed/2**20:.2f} MiB/s", "workers", target, "retries", retried,
                    f"ETA {(need-done)/speed:.0f}s")
                if count > 8:
                    target = min(workers, max(16, target + (-4 if retried > count/8 else 4)))
                count = retried = 0
                last = now
    log(entry.name, "download complete")


NODES = 111_059_956
QUERIES = 1_546_782
SUSPECT = re.compile(
    rb"(?:^|\s)(?:categories|primary[- _]category|arxiv[- _]category|subjects)\s*:"
    rb"|\[(?:cs|eess|math|stat|physics|q-bio|q-fin|econ|astro-ph|cond-mat|nlin)\.[a-z-]{2,12}\]",
    re.I,
)


def read_ids(path):
    ids = np.load(path, allow_pickle=False)
    if (ids.dtype != np.int64 or ids.shape != (QUERIES,) or
            not np.all(ids[1:] > ids[:-1]) or ids[0] < 0 or ids[-1] >= NODES):
        raise ValueError("expected sorted distinct int64 OGB query IDs")
    return ids


def compressed_parts(root, entry, wait):
    for path, start, end in entry.parts(root):
        deadline = time.monotonic() + wait
        while not path.exists() or path.stat().st_size != end - start:
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"missing or truncated part {path}")
            time.sleep(1)
        yield path.read_bytes()


def tsv_lines(parts, entry, stats):
    """Verify both exact DEFLATE consumption and ZIP64 length and checksum."""
    decompressor = zlib.decompressobj(-15)
    carry = b""
    crc = size = total = 0
    digest = hashlib.sha256()
    last = time.monotonic()
    for part in parts:
        digest.update(part)
        total += len(part)
        data = decompressor.decompress(part)
        crc = zlib.crc32(data, crc)
        size += len(data)
        if size > entry.raw_size or decompressor.unused_data:
            raise ValueError(f"unexpected DEFLATE length at {total}")
        lines = (carry + data).split(b"\n")
        carry = lines.pop()
        yield from lines
        if time.monotonic() - last >= 30:
            log("extracting", entry.name, f"{total / entry.nbytes:.2%}", stats["matched"])
            last = time.monotonic()
    if carry:
        yield carry
    if (not decompressor.eof or decompressor.flush() or total != entry.nbytes or
            size != entry.raw_size or crc != entry.crc):
        raise IOError(f"{entry.name} integrity failure {size=} {crc=:08x} {total=}")
    stats.update(compressed_sha256=digest.hexdigest(), raw_crc32=f"{crc:08x}",
                 compressed_bytes=total, raw_bytes=size)


def extract(root, entry, ids_path, wait):
    """Stream a TSV with arbitrary row order. Only selected text goes to disk."""
    ids = read_ids(ids_path)
    wanted = bytearray(NODES)
    np.frombuffer(wanted, dtype=np.uint8)[ids] = 1
    stats = dict(name=entry.name, source=URL, id_sha256=hashlib.sha256(ids_path.read_bytes()).hexdigest(),
                 requested=len(ids), matched=0, rows=0, invalid_rows=0, duplicates=0,
                 extra_tabs=0, empty=0, category_marker_count=0, category_marker_in_first_20=0)
    log("extracting", entry.name, stats["id_sha256"])
    parts = compressed_parts(root, entry, wait)
    # Store only offsets for reordering, not all 1.5M abstracts in RAM.
    rows = {}
    spool = root / f"{entry.name}.spool"
    target = root / f"{entry.name}.tsv"
    stage = root / f"{entry.name}.tsv.tmp"
    with spool.open("wb", buffering=2**20) as out:
        for line in tsv_lines(parts, entry, stats):
            stats["rows"] += 1
            raw_id, sep, text = line.partition(b"\t")
            if not sep or not raw_id.isdigit() or len(raw_id) > 9 or (idx := int(raw_id)) >= NODES:
                stats["invalid_rows"] += 1
                continue
            if not wanted[idx]:
                continue
            if idx in rows:
                stats["duplicates"] += 1
                continue
            if b"\t" in text:
                stats["extra_tabs"] += 1
            text = b" ".join(text.split())
            if not text:
                stats["empty"] += 1
                continue
            text.decode("utf-8")
            if SUSPECT.search(text):
                stats["category_marker_count"] += 1
                stats["category_marker_in_first_20"] += int(len(rows) < 20)
            row = str(idx).encode("ascii") + b"\t" + text + b"\n"
            rows[idx] = (out.tell(), len(row))
            out.write(row)
            stats["matched"] += 1
    if not rows:
        raise ValueError(f"no {entry.name} for requested IDs")
    digest = hashlib.sha256()
    with spool.open("rb") as inp, mmap.mmap(inp.fileno(), 0, access=mmap.ACCESS_READ) as src, \
            stage.open("wb", buffering=2**20) as out:
        for idx in ids:
            offset = rows.get(int(idx))
            if offset is None:
                continue
            start, length = offset
            row = src[start:start+length]
            out.write(row)
            digest.update(row)
    stats.update(sha256=digest.hexdigest(), output_bytes=stage.stat().st_size,
                 coverage=len(rows)/len(ids), missing=len(ids)-len(rows))
    os.replace(stage, target)
    report = root / f"{entry.name}.json"
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    spool.unlink()
    log(entry.name, "verified", json.dumps(stats))


def verify(root, entry, ids_path):
    """Re-read a delivered TSV, verifying its digest, order and query set."""
    ids = read_ids(ids_path)
    wanted = bytearray(NODES)
    np.frombuffer(wanted, dtype=np.uint8)[ids] = 1
    stats = json.loads((root / f"{entry.name}.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    previous = -1
    rows = 0
    path = root / f"{entry.name}.tsv"
    with path.open("rb") as inp:
        for rows, line in enumerate(inp, 1):
            digest.update(line)
            idx_bytes, _, text = line.partition(b"\t")
            idx = int(idx_bytes)
            if not (previous < idx < NODES and wanted[idx]):
                raise ValueError(f"unexpected node id at row {rows}")
            if (not text.endswith(b"\n") or len(text) <= 1 or
                    b"\t" in text or b"\r" in text or b"\x00" in text):
                raise ValueError(f"invalid text at row {rows}")
            text.decode("utf-8")
            previous = idx
    expected = dict(name=entry.name, source=URL, requested=len(ids),
                    id_sha256=hashlib.sha256(ids_path.read_bytes()).hexdigest(),
                    matched=rows, missing=len(ids)-rows, coverage=rows/len(ids),
                    compressed_bytes=entry.nbytes, raw_bytes=entry.raw_size,
                    raw_crc32=f"{entry.crc:08x}", sha256=digest.hexdigest(),
                    output_bytes=path.stat().st_size)
    for key, value in expected.items():
        if stats[key] != value:
            raise ValueError(f"{path} mismatch: {key}")
    log(entry.name, "readback OK", rows, digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=32)
    parser.add_argument("--entries", nargs="+", choices=ENTRIES, default=list(ENTRIES))
    parser.add_argument("--ids", type=Path, help="sorted official query IDs, .npy int64")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract-only", action="store_true", help="use previously downloaded parts")
    mode.add_argument("--verify-only", action="store_true", help="verify final TSV files offline")
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait per missing part")
    args = parser.parse_args()
    if (args.extract_only or args.verify_only) and args.ids is None:
        parser.error("--extract-only and --verify-only require --ids")
    for name in args.entries:
        if args.verify_only:
            verify(args.root, ENTRIES[name], args.ids)
            continue
        if not args.extract_only:
            download(args.root, ENTRIES[name], args.workers)
        if args.ids is not None:
            extract(args.root, ENTRIES[name], args.ids, args.wait)


if __name__ == "__main__":
    main()
