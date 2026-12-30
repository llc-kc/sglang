"""Stage ownership for DeepSeek V4.1 text models.

By default a pipeline edge keeps each KV and top-k producer with its consumers.
Explicit boundaries may split a C2 group if the serving backend supports a
stage-local mirror. C1 candidate lists and all physical page numbers stay local.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config


def _balance(cuts: list[int], stages: int) -> tuple[int, ...]:
    """Minimize the largest contiguous full-row stage, then its squared load."""
    # Optimize the peak separately. A later stage can dominate two different
    # prefix peaks, making the cheaper (but less balanced) prefix preferable.
    peaks = {0: 0}
    for _ in range(stages):
        prev, peaks = peaks, {}
        for end in cuts:
            best = min(
                (max(peak, end - start) for start, peak in prev.items() if start < end),
                default=None,
            )
            if best is not None:
                peaks[end] = best
    if not cuts or cuts[-1] not in peaks:
        raise ValueError(
            f"V4.1 cannot place {stages} full-row stages at legal boundaries {cuts}"
        )
    limit = peaks[cuts[-1]]
    plans = {0: (0, ())}
    for _ in range(stages):
        prior, plans = plans, {}
        for end in cuts:
            choice = min(
                (
                    (cost + (end - start) ** 2, path + (end,))
                    for start, (cost, path) in prior.items()
                    if 0 < end - start <= limit
                ),
                default=None,
            )
            if choice is not None:
                plans[end] = choice
    return plans[cuts[-1]][1]


def c2_relay_source(config, boundary: int) -> int | None:
    """Return the C2 producer shared by the layers on both sides, if any."""
    ratios = getattr(config, "compress_ratios", ())
    if (
        not 0 < boundary < config.num_hidden_layers
        or len(ratios) < config.num_hidden_layers
        or ratios[boundary] != 2
        or boundary in config.kv_source_layer_ids
        or boundary in config.index_source_layer_ids
        or boundary >= max(config.kv_source_layer_ids)
    ):
        return None
    keys = [i for i in config.kv_source_layer_ids if i < boundary]
    indices = [i for i in config.index_source_layer_ids if i < boundary]
    if not keys or not indices or max(keys) != max(indices):
        return None
    source = max(keys)
    if any(ratios[i] != 2 for i in range(source, boundary)):
        return None
    return source


def v41_partition(
    config: DeepSeekV4Config, pp_size: int, *, front: bool = False
) -> tuple[int, ...]:
    """Return global offsets, including 0 and the exclusive final layer."""
    n = config.num_hidden_layers
    if pp_size < 1:
        raise ValueError("PP size must be positive")
    if pp_size == 1:
        return (0, max(config.kv_source_layer_ids) if front else n)
    kv = sorted(set(config.kv_source_layer_ids))
    if not kv or kv[-1] >= n or kv[0] < 0 or not config.hc_pre_from_prev_sublayer:
        raise ValueError("V4.1 PP needs valid KV sources and cross-layer mHC pre-mix")
    cuts = sorted(set(kv).intersection(config.index_source_layer_ids) - {0})
    candidate = config.candidate_source_layer_id
    if not cuts or cuts[-1] != kv[-1] or candidate not in (-1, kv[-1]):
        raise ValueError(
            "V4.1 PP requires the last KV, index and candidate sources together"
        )
    from sglang.srt.distributed.utils import get_pp_indices, get_pp_layer_partition

    raw = get_pp_layer_partition(pp_size)
    # Only change the interval to partition. The complete model config (including
    # global producer IDs and SWA semantics) remains visible to the KV allocator.
    if front:
        n = kv[-1]
    if front or raw is not None:
        spans = [get_pp_indices(n, i, pp_size) for i in range(pp_size)]
        if any(
            a >= b or (a and a not in cuts and c2_relay_source(config, a) is None)
            for a, b in spans
        ):
            raise ValueError(
                f"Unsafe SGLANG_PP_LAYER_PARTITION={raw!r}. V4.1 requires nonempty "
                f"stages cut at source boundaries {cuts} or inside a shared C2 group."
            )
        return (0, *(b for _, b in spans))
    # The last KV source visits all tokens once, then bounded replay executes
    # the remaining layers on each request's tail. Keep that group together.
    return (0, *_balance(cuts, pp_size - 1), n)


def stage_range(
    config: DeepSeekV4Config, rank: int, size: int, *, front: bool = False
) -> tuple[int, int] | None:
    if size == 1 or config.model_type != "deepseek_v41":
        return None
    offsets = v41_partition(config, size, front=front)
    return offsets[rank], offsets[rank + 1]


def _c2_pages(backend, layer, rows):
    import torch
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    pools = backend.token_to_kv_pool
    pool = pools.kv_pools[2]
    core = backend.forward_metadata.core_metadata
    if (
        pool.kv_layout
        not in (
            KVLayout.V4,
            KVLayout.V41,
            KVLayout.V41_FP4,
            KVLayout.V41_NEW,
            KVLayout.V41_FP4_NEW,
        )
        or pool.page_size * 2 != core.page_size
        or core.c2_out_loc is None
        or core.c2_sparse_page_indices is None
        or len(core.c2_out_loc) != rows
        or len(core.c2_sparse_page_indices) != rows
        or len(core.page_table) != rows
    ):
        raise RuntimeError(
            f"C2 PP layer {layer} needs V4/V4.1 metadata for {rows} local rows, "
            f"got {core.page_table.shape} pages, layout {pool.kv_layout}"
        )
    return (
        core,
        pools.get_extra_key_buffer(layer).view(torch.uint8),
        pool.page_size,
        pool.kv_layout,
    )


def export_c2(backend, layer, rows, source):
    """A latent is sent only when its pair completes. Never send page ids."""
    if not rows:
        return {}
    from sglang.kernels.ops.attention.dsv4.pp_c2 import relocate, translate

    core, cache, page, kv_layout = _c2_pages(backend, layer, rows)
    raw = core.c2_sparse_raw_indices
    if raw is None:
        raw = translate(
            core.c2_sparse_page_indices,
            core.page_table,
            core.seq_lens_casual,
            page,
            cache.size(0),
            to_local=False,
        )
    return {
        f"c2_indices_{source}": raw.contiguous(),
        f"c2_rows_{source}": relocate(
            cache, core.c2_out_loc, page, kv_layout=kv_layout
        ),
    }


def import_c2(backend, layer, rows, source, tensors):
    """Use this stage's slots, including when the sender reused a cached prefix."""
    if not rows:
        return
    from sglang.kernels.ops.attention.dsv4.pp_c2 import relocate, translate

    core, cache, page, kv_layout = _c2_pages(backend, layer, rows)
    raw = tensors[f"c2_indices_{source}"]
    payload = tensors[f"c2_rows_{source}"]
    translate(
        raw,
        core.page_table,
        core.seq_lens_casual,
        page,
        cache.size(0),
        to_local=True,
        out=core.c2_sparse_page_indices,
    )
    if core.c2_sparse_raw_indices is not None:
        core.c2_sparse_raw_indices.copy_(raw)
    relocate(cache, core.c2_out_loc, page, payload, kv_layout=kv_layout)
