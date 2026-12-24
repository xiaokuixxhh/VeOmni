# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek-V4 Lightning Indexer with MLU FlashMLA."""

from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import Tensor

from ......distributed.parallel_state import get_parallel_state, is_parallel_state_initialized


def _query_span(seq_len: int) -> tuple[int, int]:
    """Return the first query row and global length for contiguous CP shards."""
    state = get_parallel_state() if is_parallel_state_initialized() else None
    if state is None or not state.cp_enabled or state.ulysses_enabled:
        raise ValueError(
            "The flashmla_mlu indexer requires complete queries or standalone context parallelism. "
            "For Ulysses query shards, set dsa_indexer_implementation='eager'."
        )
    return state.cp_rank * seq_len, state.cp_size * seq_len


@torch.no_grad()
def wrapper(
    index_q: Tensor,
    index_k: Tensor,
    weights: Tensor,
    compress_ratio: int,
    topk: int,
    topk_indices: Tensor | None = None,
    cu_seqlen_ks: Tensor | None = None,
    cu_seqlen_ke: Tensor | None = None,
    packed_sequence_slices: tuple[tuple[int, int], ...] | None = None,
    position_ids: Tensor | None = None,
    require_score_grad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Select compressed keys for complete prefill or contiguous context-parallel queries."""
    if require_score_grad:
        raise NotImplementedError("flashmla_mlu does not support dsa_indexer_loss.")
    if topk_indices is not None:
        raise NotImplementedError("flashmla_mlu selects its own top-k indices.")
    if (cu_seqlen_ks is None) != (cu_seqlen_ke is None):
        raise ValueError("cu_seqlen_ks and cu_seqlen_ke must be provided together.")
    if cu_seqlen_ks is None and packed_sequence_slices and len(packed_sequence_slices) > 1:
        raise ValueError("Packed flashmla_mlu inputs require compressed causal ranges.")
    seq_len, batch, heads, dim = index_q.shape
    if cu_seqlen_ks is not None and (cu_seqlen_ks.shape != (seq_len,) or cu_seqlen_ke.shape != (seq_len,)):
        raise ValueError("flashmla_mlu requires one compressed key range per query.")
    slices = packed_sequence_slices
    start, total = 0, seq_len
    if cu_seqlen_ks is not None and (not slices or slices[-1][1] > seq_len):
        start, total = _query_span(seq_len)
    if batch != 1 or heads not in (32, 64) or dim != 128:
        raise ValueError("flashmla_mlu requires B=1, H=32 or 64 and D=128.")
    if index_q.dtype != torch.bfloat16 or index_k.dtype != index_q.dtype:
        raise ValueError("flashmla_mlu requires BF16 indexer queries and keys.")
    width = min(topk, index_k.shape[0])
    if not width:
        shape = (batch, seq_len, 0)
        return index_q.new_empty(shape, dtype=torch.float32), index_q.new_empty(shape, dtype=torch.int32)
    if not 1 <= width <= 2048:
        raise ValueError("flashmla_mlu requires top-k in [1, 2048].")

    from flash_mla import indexer_forward_wrapper, indexer_top_k_wrapper

    q, k = index_q.transpose(0, 1).contiguous(), index_k.transpose(0, 1).contiguous()
    # Undo the model's FP32 scaling before restoring BF16 to preserve top-k selection.
    scale = heads**-0.5 * dim**-0.5
    w = (weights.transpose(0, 1).float() / scale).to(q.dtype).contiguous()
    pos = torch.arange(seq_len, device=q.device, dtype=torch.int32)
    if cu_seqlen_ks is None:
        if k.shape[1] != seq_len // compress_ratio or (
            position_ids is not None and not torch.equal(position_ids, pos[None])
        ):
            raise ValueError("flashmla_mlu requires full prefill with canonical positions.")
        lengths = (pos + 1) // compress_ratio
        logits = indexer_forward_wrapper(q, k.unsqueeze(2), w, ratio=compress_ratio, sm_scale=scale).scores[0]
    elif not slices and seq_len % compress_ratio == 0:
        # A window-aligned CP shard ends exactly at the end of this K prefix.
        lengths = (pos + start + 1) // compress_ratio
        if k.shape[1] != total // compress_ratio or not bool(((cu_seqlen_ks == 0) & (cu_seqlen_ke == lengths)).all()):
            raise ValueError("flashmla_mlu requires causal ranges matching the CP shard.")
        prefix = k[:, : (start + seq_len) // compress_ratio]
        logits = indexer_forward_wrapper(q, prefix.unsqueeze(2), w, ratio=compress_ratio, sm_scale=scale).scores[0]
    else:
        slices = slices or ((0, total),)
        if slices[-1][1] != total or any(
            a != (slices[i - 1][1] if i else 0) or a >= b for i, (a, b) in enumerate(slices)
        ):
            raise ValueError("flashmla_mlu requires contiguous packed prefill slices covering all queries.")
        if sum((b - a) // compress_ratio for a, b in slices) != k.shape[1]:
            raise ValueError("Inconsistent packed compressed lengths.")
        # Intersect Q with each sample, retaining its visible K prefix and its global K base.
        stop = start + seq_len
        base = sum((b - a) // compress_ratio for a, b in slices if b <= start)
        spans = [(a, max(a, start), min(b, stop)) for a, b in slices if a < stop and b > start]
        sizes = [hi - lo for _, lo, hi in spans]
        keys = [(hi - a) // compress_ratio for a, _, hi in spans]
        cu_q = pos.new_tensor([0] + [hi - start for _, _, hi in spans])
        cu_k = pos.new_tensor(list(accumulate(keys, initial=0)))
        offsets = pos.new_tensor([lo - a for a, lo, _ in spans]) if spans[0][0] < start else None
        segment = torch.bucketize(pos, cu_q[1:], right=True)
        relative = pos - cu_q[segment]
        if offsets is not None:
            relative = relative + offsets[segment]
        lengths = (relative + 1) // compress_ratio
        if not bool(((cu_seqlen_ks == base + cu_k[segment]) & (cu_seqlen_ke == cu_seqlen_ks + lengths)).all()):
            raise ValueError("flashmla_mlu requires causal ranges matching the packed samples.")
        if not max(keys):
            shape = (batch, seq_len, width)
            return q.new_full(shape, -torch.inf, dtype=torch.float32), pos.new_full(shape, -1)
        logits = indexer_forward_wrapper(
            q[0],
            k[0, base : base + sum(keys), None],
            w[0],
            ratio=compress_ratio,
            sm_scale=scale,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max(sizes),
            max_seqlen_k=max(keys),
            q_causal_offsets=offsets,
        ).scores

    size = min(width, logits.shape[1])
    selected = indexer_top_k_wrapper(logits, lengths.int(), size)
    ids = selected.indices
    if cu_seqlen_ks is not None:
        ids = torch.where(ids >= 0, ids + cu_seqlen_ks[:, None].int(), -1)
    values = selected["values"].masked_fill(ids < 0, -torch.inf)
    if size < width:
        ids = F.pad(ids, (0, width - size), value=-1)
        values = F.pad(values, (0, width - size), value=-torch.inf)
    return values[None], ids[None]
