"""Exercise full-size synthetic papers100M cache shards using torchrun and HCCL.

Launch 16 processes per host on two hosts. Rank zero prints one JSON report.
The probe measures cache residency, sampled reads and communication. It does
not load the graph, build the cache, or train a model.
"""

from datetime import timedelta
import json
import os
import socket

import torch
import torch.distributed as dist


NODES = 111_059_956
WORLD_SIZE = 32
FILL_ROWS = 65_536
SAMPLE_ROWS = 256


def shard_bounds(rank, world_size, nodes=NODES):
    rows, extra = divmod(nodes, world_size)
    start = rank * rows + min(rank, extra)
    return start, start + rows + int(rank < extra)


def full_shard(rows, shape, dtype, value, device):
    table = torch.empty((rows, *shape), dtype=dtype, device=device)
    # Keep each fill kernel below the 32-bit element indexing limit.
    for block in table.split(FILL_ROWS):
        block.fill_(value)
    return table


def sampled_read(table, value):
    rows = table.size(0)
    size = min(rows, SAMPLE_ROWS)
    starts = (0, (rows - size) // 2, rows - size)
    # Only materialize the sampled batches. Compare every sampled element.
    batch = torch.cat([table.narrow(0, start, size) for start in starts])
    return torch.eq(batch, value).all()


def measure(rank, local_rank, device):
    start, stop = shard_bounds(rank, WORLD_SIZE)
    rows = stop - start
    torch.npu.reset_peak_memory_stats(device)
    tables = []
    for shape, dtype, offset in [
        ((128,), torch.float32, 1),
        ((13, 129), torch.float16, 2),
        ((320,), torch.float32, 3),
    ]:
        tables.append(full_shard(rows, shape, dtype, rank + offset, device))
    torch.npu.synchronize()
    live_bytes = sum(table.numel() * table.element_size() for table in tables)
    allocated = int(torch.npu.memory_allocated(device))

    checks = [sampled_read(table, rank + i) for i, table in enumerate(tables, 1)]
    # An independent known sum exercises inter-host HCCL with the caches live.
    reduced = torch.full((128, 128), float(rank + 1), device=device)
    dist.all_reduce(reduced)
    checks.append(reduced.eq(WORLD_SIZE * (WORLD_SIZE + 1) // 2).all())
    good = int(torch.stack(checks).all().item())
    torch.npu.synchronize()
    peak_alloc = int(torch.npu.max_memory_allocated(device))
    peak_res = int(torch.npu.max_memory_reserved(device))
    x, cheb, h = tables
    values = [rank, local_rank, start, stop, *x.shape, *cheb.shape, *h.shape,
              live_bytes, allocated, peak_alloc, peak_res, good]
    record = torch.tensor(values, dtype=torch.int64, device=device)
    records = [torch.empty_like(record) for _ in range(WORLD_SIZE)]
    dist.all_gather(records, record)
    return [tensor.cpu().tolist() for tensor in records]


def report(records):
    ranks = []
    for record in records:
        rank, local_rank, start, stop, xr, xf, cr, ck, cf, hr, hf, live, alloc, peak, reserved, ok = record
        rows = stop - start
        shapes = [[xr, xf], [cr, ck, cf], [hr, hf]]
        expected_shapes = [[rows, 128], [rows, 13, 129], [rows, 320]]
        ranks.append(dict(rank=rank, local_rank=local_rank, start=start, stop=stop,
                          x_shape=shapes[0], cheb_shape=shapes[1], h_shape=shapes[2],
                          tensor_bytes=live, allocated_after_fill_bytes=alloc,
                          peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                          passed=bool(ok and shapes == expected_shapes
                                      and live == rows * (128*4 + 13*129*2 + 320*4)
                                      and reserved >= peak >= alloc >= live
                                      and (start, stop) == shard_bounds(rank, WORLD_SIZE))))
    rows = sum(r['stop'] - r['start'] for r in ranks)
    return dict(probe='synthetic_full_size_cache_residency_and_reads', world_size=len(ranks),
                rows=rows, passed=all(r['passed'] for r in ranks) and rows == NODES
                and [r['rank'] for r in ranks] == list(range(WORLD_SIZE)),
                dtypes=dict(x='float32', cheb='float16', h='float32'),
                read_check='256 contiguous rows at beginning, middle and end per tensor per rank',
                peak_allocated_bytes_max=max(r['peak_allocated_bytes'] for r in ranks),
                peak_reserved_bytes_max=max(r['peak_reserved_bytes'] for r in ranks),
                ranks=ranks)


def main():
    import torch_npu  # noqa: F401  -- register the NPU backend

    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != WORLD_SIZE:
        raise ValueError('Launch 32 processes with torchrun across two hosts.')
    device = torch.device(f'npu:{local_rank}')
    torch.npu.set_device(device)
    dist.init_process_group('hccl', timeout=timedelta(minutes=10))
    try:
        print(f'capacity_probe rank={rank} host={socket.gethostname()} device={device}', flush=True)
        result = report(measure(rank, local_rank, device))
        if rank == 0:
            print(json.dumps(result, separators=(',', ':')), flush=True)
        if not result['passed']:
            raise RuntimeError('Capacity probe validation failed')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
