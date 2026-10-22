"""Pretty printers used by the labs and the book (plain text, no dependencies)."""

from typing import Dict, Iterable, List

from .block_pool import BlockPool
from .kv_cache_manager import KVCacheManager
from .scheduler import SchedulerOutput


def format_free_queue(block_pool: BlockPool, limit: int = 12) -> str:
    """'free(5): [3*, 7, 8, ...]' -- '*' marks free blocks that are still cached."""
    blocks = block_pool.free_block_queue.get_all_free_blocks()
    shown = [f"{b.block_id}{'*' if b.block_hash else ''}" for b in blocks[:limit]]
    more = ", ..." if len(blocks) > limit else ""
    return f"free({len(blocks)}): [{', '.join(shown)}{more}]"


def format_block_table(kv_cache_manager: KVCacheManager, request_ids: Iterable[str]) -> str:
    lines = []
    for rid in request_ids:
        blocks = kv_cache_manager.req_to_blocks.get(rid, [])
        cells = [f"{b.block_id}(rc={b.ref_cnt})" for b in blocks]
        lines.append(f"  {rid:>4} -> [{', '.join(cells)}]")
    return "\n".join(lines)


def format_slot_mapping(positions: List[int], slot_mapping: List[int], block_size: int) -> str:
    rows = ["  pos -> slot (block, offset)"]
    for p, s in zip(positions, slot_mapping):
        rows.append(f"  {p:>3} -> {s:>4} ({s // block_size}, {s % block_size})")
    return "\n".join(rows)


def format_scheduler_output(so: SchedulerOutput, step: int = None) -> str:
    head = f"step {step}: " if step is not None else ""
    items = ", ".join(f"{rid}:{n}" for rid, n in so.num_scheduled_tokens.items())
    s = f"{head}tokens={so.total_num_scheduled_tokens:>2} {{{items}}}"
    if so.scheduled_new_reqs:
        s += f" new={[r.request_id for r in so.scheduled_new_reqs]}"
    if so.preempted_req_ids:
        s += f" PREEMPTED={sorted(so.preempted_req_ids)}"
    return s


def format_metadata(md) -> str:
    return (
        f"  query_start_loc = {md.query_start_loc.tolist()}\n"
        f"  seq_lens        = {md.seq_lens.tolist()}\n"
        f"  block_table     = {md.block_table.tolist()}\n"
        f"  slot_mapping    = {md.slot_mapping.tolist()}"
    )


def banner(title: str) -> None:
    print("=" * 64)
    print(title)
    print("=" * 64)
