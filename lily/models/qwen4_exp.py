"""Qwen4-Exp text model (Qwen4ExpForConditionalGeneration / Qwen4ExpForCausalLM).

Qwen4-Exp layers the Qwen3.5 hybrid backbone (gated delta-rule linear attention
interleaved with full attention) with four extra blocks:

* multi-hyper-connections: the residual is carried as `hc_count` parallel
  streams; each attention/FFN block collapses them to one input (low-rank,
  silu-gated mixing) and injects its output back into every stream with a
  learned gain (`Qwen4ExpTextGatedResidual`). Streams are mixed at the end.
* PLE (per-layer embedding): at one layer, hashed token n-grams are looked up
  in a ~20 GB FP8 table and injected into the streams. The table is never
  copied to the GPU; rows are memory-mapped from the checkpoint on the host.
* a sparse MoE FFN with softmax routing and a sigmoid-gated shared expert.
* a query-sparse-attention indexer. For context <= `indexer_budget` tokens the
  indexer selects every visible token, i.e. attention is dense; only longer
  contexts need its top-k mask, which this port does not implement yet.
"""

from __future__ import annotations

import json
import mmap
import os
import re
import struct
from typing import Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lily.distributed import get_tp_info, tensor_model_parallel_all_reduce
from lily.layers.linear import ReplicatedLinear, default_weight_loader
from lily.layers.quantization import cuda_ops
from lily.layers.quantization.base import QuantizationConfig
from lily.layers.vocab_embedding import VocabParallelEmbedding
from lily.model_executor.forward_batch_info import ForwardBatch
from lily.models.llama import LlamaForCausalLMBase
from lily.models.model_config import ModelConfig
from lily.layers.moe import NVFP4Experts, clamped_swiglu, sort_by_expert
from lily.models.qwen3_5 import GatedDeltaNet, Qwen3_5Attention
from lily.models.registry import ModelRegistry


class GroupedRMSNorm(nn.Module):
    """Qwen4ExpTextRMSNorm: zero-centred RMSNorm, optionally per group.

    With `groups > 1` the last dim is split into `groups` independent vectors
    (each normalised only over its own `dim // groups` entries), matching the
    hyper-connection norms over the stacked `hc_count` streams.
    """

    def __init__(self, dim: int, groups: int = 1, eps: float = 1e-6):
        super().__init__()
        assert dim % groups == 0, (dim, groups)
        self.dim, self.groups, self.eps = dim, groups, eps
        self.weight = nn.Parameter(torch.zeros(dim), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.groups == 1:
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        else:
            xf = x.float().reshape(*x.shape[:-1], self.groups, self.dim // self.groups)
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            xf = xf.flatten(-2)
        return (xf * (1.0 + self.weight.float())).to(dtype)


class GatedResidual(nn.Module):
    """`Qwen4ExpTextGatedResidual` (multi-hyper-connection)."""

    def __init__(self, config: ModelConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = GroupedRMSNorm(hc_hidden, groups=self.hc_count, eps=config.rms_norm_eps)
        self.input_mix_weight_down = ReplicatedLinear(hc_hidden, config.hc_lowrank)
        self.input_mix_weight_up = ReplicatedLinear(config.hc_lowrank, hc_hidden)
        self.block_inject_weight = ReplicatedLinear(hc_hidden, self.hc_count) if use_combine else None

    def forward(self, hyper_input: torch.Tensor):
        hc, h = self.hc_count, self.hidden_size
        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) / hc)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mixed = (mix.reshape(-1, hc, h) * normed.reshape(-1, hc, h)).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2.0 * torch.sigmoid(self.block_inject_weight(normed) / hc)
        return mixed, hyper_input, inject


class Qwen4MLP(nn.Module):
    """Unquantized SwiGLU with the checkpoint's separate projection names."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = ReplicatedLinear(hidden_size, intermediate_size)
        self.up_proj = ReplicatedLinear(hidden_size, intermediate_size)
        self.down_proj = ReplicatedLinear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4Router(nn.Module):
    """Softmax top-k router (`Qwen4ExpTextTopKRouter`); no routing bias."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int, norm_topk_prob: bool):
        super().__init__()
        self.num_experts, self.top_k, self.norm_topk_prob = num_experts, top_k, norm_topk_prob
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size), requires_grad=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x, self.weight)
        probs = torch.softmax(logits.float(), dim=-1)
        values, ids = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            values = values / (values.sum(dim=-1, keepdim=True) + 1e-20)
        return values.to(logits.dtype), ids


class Qwen4MoE(nn.Module):
    """Sparse MoE: NVFP4 routed experts + a sigmoid-gated shared expert."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        tp_size, _ = get_tp_info()
        h, i = config.hidden_size, config.hf_text_config["moe_intermediate_size"]
        assert i % tp_size == 0, (i, tp_size)
        self.hidden_size = h
        self.intermediate_size = i // tp_size
        self.num_experts = int(config.hf_text_config["num_experts"])
        self.top_k = int(config.hf_text_config["num_experts_per_tok"])
        self.hc_scale = 1.0 / tp_size              # shared expert is replicated
        self.gate = Qwen4Router(h, self.num_experts, self.top_k,
                                bool(config.hf_text_config.get("norm_topk_prob", True)))
        self.experts = NVFP4Experts(self.num_experts, h, self.intermediate_size)
        self.shared_expert = Qwen4MLP(
            h, int(config.hf_text_config.get("shared_expert_intermediate_size") or i))
        self.shared_expert_gate = ReplicatedLinear(h, 1)
        self._rows_cache: dict = {}

    def _rows(self, n: int, device) -> torch.Tensor:
        rows = self._rows_cache.get(n)
        if rows is None:
            rows = self._rows_cache[n] = torch.arange(n, dtype=torch.int32, device=device)
        return rows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T, k = x.shape[0], self.top_k
        R = T * k
        weights, ids = self.gate(x)                                 # softmax top-k, no bias
        active, offsets, tokens, order = sort_by_expert(ids, self.num_experts)
        ex = self.experts
        if cuda_ops.available() and cuda_ops.nvfp4_moe_supported(x.shape[1]):
            gate_up = cuda_ops.nvfp4_moe_gemm(
                x, ex.gate_up_packed, ex.gate_up_scale.view(torch.uint8), ex.gate_up_gscale,
                active, offsets, tokens, R)                          # [R, 2I]
            act = clamped_swiglu(gate_up[:, :self.intermediate_size],
                                 gate_up[:, self.intermediate_size:], None)
            down = cuda_ops.nvfp4_moe_gemm(
                act.contiguous(), ex.down_packed, ex.down_scale.view(torch.uint8), ex.down_gscale,
                active, offsets, self._rows(R, x.device), R)          # [R, H]
        else:
            down = self._eager(x, ids, order)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(R, device=x.device)
        routed = (down[inv].view(T, k, self.hidden_size) * weights.to(down.dtype).unsqueeze(-1)).sum(dim=1)
        shared = self.shared_expert(x) * torch.sigmoid(self.shared_expert_gate(x).float()).to(x.dtype)
        return tensor_model_parallel_all_reduce(routed + shared * self.hc_scale)

    def _eager(self, x, ids, order):
        T, k = ids.shape
        R = T * k
        flat = ids.reshape(-1)[order]
        tok = order // k
        down = torch.zeros(R, self.hidden_size, dtype=x.dtype, device=x.device)
        for e in flat.unique().tolist():
            sel = (flat == e).nonzero(as_tuple=True)[0]
            gu, dn = self.experts.dequantize(e)
            h = F.linear(x[tok[sel]], gu)
            a = clamped_swiglu(h[:, :self.intermediate_size], h[:, self.intermediate_size:], None)
            down[sel] = F.linear(a, dn)
        return down


# ---------------------------------------------------------------------------
# PLE: host memory-mapped n-gram embedding table


class _HostTable:
    """Read-only view of the FP8 n-gram table saved as `shard_N.weight` tensors.

    The table is ~20 GB, so the checkpoint files are mmapped and only the
    looked-up rows are copied. Shards are consecutive equal-size row blocks.
    """

    def __init__(self, model_dir: str):
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
        self.arrays: dict = {}
        self.file_dtype: dict = {}
        self._mms: List[mmap.mmap] = []
        shard_files = {}
        for name, fname in weight_map.items():
            m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if m:
                shard_files[int(m.group(1))] = (fname, name)
        for fname in sorted({f for f, _ in shard_files.values()}):
            path = os.path.join(model_dir, fname)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
                data_start = 8 + n
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mms.append(mm)
            for name, info in header.items():
                m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
                if not m:
                    continue
                begin, end = info["data_offsets"]
                shape = tuple(info["shape"])
                self.file_dtype[name] = info["dtype"]
                itemsize = 1 if info["dtype"].startswith("F8") else 2
                self.arrays[int(m.group(1))] = np.frombuffer(
                    mm, dtype=np.uint8, count=end - begin, offset=data_start + begin).reshape(
                    shape[0], shape[1] * itemsize)
        n0 = next(iter(self.arrays.values()))
        self.rows_per_shard, self.row_bytes = n0.shape
        self.is_fp8 = next(iter(self.file_dtype.values())).startswith("F8")

    def gather(self, flat_ids: np.ndarray) -> torch.Tensor:
        shard = flat_ids // self.rows_per_shard
        row = flat_ids % self.rows_per_shard
        out = np.empty((flat_ids.size, self.row_bytes), dtype=np.uint8)
        for s in np.unique(shard):
            idx = np.flatnonzero(shard == s)
            out[idx] = self.arrays[int(s)][row[idx]]
        t = torch.from_numpy(out)
        if self.is_fp8:
            return t.view(torch.float8_e4m3fn).float()
        return t.view(torch.bfloat16).float()


def _shift_right_ignore_eos(tokens: torch.Tensor, shift: int, eos: int) -> torch.Tensor:
    """HF `_shift_right_ignore_eos`: token[t-shift] unless an EOS truncates the segment."""
    if shift == 0:
        return tokens
    bsz, seq = tokens.shape
    pos = torch.arange(seq, device=tokens.device, dtype=torch.long)
    eos_pos = torch.where(tokens == eos, pos, torch.full_like(pos, -1))
    prev_incl = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([torch.full((bsz, 1), -1, dtype=torch.long, device=tokens.device),
                          prev_incl[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    in_seg = pos - seg_start
    src = pos - shift
    gathered = tokens.gather(1, src.clamp_min(0).expand(bsz, -1))
    valid = (in_seg >= shift) & (src >= 0)
    return torch.where(valid, gathered, torch.full_like(tokens, eos))


class Qwen4NGramEmbedding(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, ple_layer_index: int, model_dir: str):
        super().__init__()
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = int(config.hf_text_config["heads_per_ngram"])
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos = int(config.hf_text_config.get("eos_token_id") or 0)
        self.head_dim = config.ple_embed_dim // self.ngram_heads
        self.layer_multipliers = nn.Parameter(torch.zeros(self.ngram_size, dtype=torch.int64), requires_grad=False)
        self.ngram_heads_vocab_sizes = nn.Parameter(torch.zeros(self.ngram_heads, dtype=torch.int64), requires_grad=False)
        self.ngram_heads_offsets = nn.Parameter(torch.zeros(self.ngram_heads, dtype=torch.int64), requires_grad=False)
        # Name-space holder so `...ple_embedding.ngram_embedding.weight_scale` matches the
        # checkpoint (the table itself is host-mapped, not a parameter).
        self.ngram_embedding = nn.Module()
        self.ngram_embedding.weight_scale = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
        self.model_dir = model_dir
        self._table: Optional[_HostTable] = None
        self._cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def _cpu_buffers(self):
        """Constant hash tables, copied off the GPU once (hashing runs on the host)."""
        if self._cpu is None:
            self._cpu = (self.layer_multipliers.detach().cpu().clone(),
                         self.ngram_heads_vocab_sizes.detach().cpu().clone(),
                         self.ngram_heads_offsets.detach().cpu().clone())
        return self._cpu

    def ngram_ids(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, L] (CPU int64) -> hashed head ids [B, L, ngram_heads] (CPU int64)."""
        multipliers, sizes_all, offs_all = self._cpu_buffers()
        shifted = [_shift_right_ignore_eos(tokens, s, self.eos) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            stop = start + self.heads_per_ngram
            mixed = shifted[0] * multipliers[0]
            for p in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, shifted[p] * multipliers[p])
            sizes = sizes_all[start:stop]
            offs = offs_all[start:stop]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offs)
        return torch.cat(blocks, dim=-1)

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """[N, ngram_heads] global row ids (CPU int64) -> [N, ple_embed_dim] bf16 on the GPU."""
        if self._table is None:
            self._table = _HostTable(self.model_dir)
        rows = self._table.gather(ids.reshape(-1).numpy())          # [N*heads, head_dim] fp32
        n = ids.shape[0]
        scale = self.ngram_embedding.weight_scale
        emb = rows.to(scale.device, non_blocking=True)
        emb = (emb.view(n, -1) * scale.float()).to(torch.bfloat16)
        return emb


class _PLEConv1d(nn.Module):
    """Weight holder for the PLE dilated depthwise conv (checkpoint `conv1d.weight`)."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, 1, kernel_size, dtype=torch.bfloat16),
                                   requires_grad=False)


class Qwen4PLELayer(nn.Module):
    """`Qwen4ExpTextPLELayer` with per-request conv / n-gram history state."""

    def __init__(self, config: ModelConfig, layer_idx: int, ple_layer_index: int, model_dir: str):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.ple_dim = config.ple_embed_dim
        self.conv_kernel = config.ple_conv_kernel_size
        self.dilation = config.ngram_size
        self.state_len = (self.conv_kernel - 1) * self.dilation
        self.ple_layer_index = ple_layer_index
        hc_hidden = self.hc_count * self.hidden_size
        self.ple_embedding = Qwen4NGramEmbedding(config, layer_idx, ple_layer_index, model_dir)
        self.key_proj = ReplicatedLinear(self.ple_dim, hc_hidden)
        self.value_proj = ReplicatedLinear(self.ple_dim, self.hidden_size)
        self.norm_key = GroupedRMSNorm(hc_hidden, groups=self.hc_count, eps=config.rms_norm_eps)
        self.norm_query = GroupedRMSNorm(hc_hidden, groups=self.hc_count, eps=config.rms_norm_eps)
        self.norm_conv = GroupedRMSNorm(hc_hidden, groups=self.hc_count, eps=config.rms_norm_eps)
        self.conv1d = _PLEConv1d(hc_hidden, self.conv_kernel)

    def _windows(self, input_ids: torch.Tensor, forward_batch: ForwardBatch,
                 history: torch.Tensor):
        """Per request: (slot, new ids, history+new ids window). Covers decode, extend and mixed:
        the scheduler fills `extend_seq_lens_cpu` for all of them (one row per decode request)."""
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = [1] * forward_batch.batch_size
        slots = forward_batch.req_pool_indices.tolist()
        windows, cursor = [], 0
        for r, length in enumerate(lens):
            slot = slots[r]
            ids = input_ids[cursor:cursor + length].to(torch.int64).cpu()
            windows.append((slot, ids, torch.cat([history[slot].cpu(), ids])))
            cursor += length
        return lens, windows

    def compute_embeddings(self, input_ids: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        """Host-side n-gram hashing + table gather for this batch's new tokens.

        Also advances the per-request n-gram history, so it must be called exactly once
        per batch (the model runner calls it before the forward / CUDA-graph replay)."""
        history = forward_batch.token_to_kv_pool.mamba_pool.ple_history[self.ple_layer_index]
        lens, windows = self._windows(input_ids, forward_batch, history)
        # hash each request's full window, keep only the new-token rows, one host gather for all
        ids = torch.cat([self.ple_embedding.ngram_ids(window.unsqueeze(0))[0][-new.numel():]
                         for _, new, window in windows], dim=0)
        embeddings = self.ple_embedding.lookup(ids)                 # [T, ple_dim] bf16
        for (slot, _, window) in windows:
            history[slot] = window[-history.shape[1]:].to(history.dtype)
        return embeddings

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor,
                forward_batch: ForwardBatch) -> torch.Tensor:
        pool = forward_batch.token_to_kv_pool.mamba_pool
        conv_all = pool.ple_conv_states[self.ple_layer_index]
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = [1] * forward_batch.batch_size

        if forward_batch.ple_embeds is not None:
            embeddings = forward_batch.ple_embeds                 # gathered by the model runner
        else:
            embeddings = self.compute_embeddings(input_ids, forward_batch)

        hc, h = self.hc_count, self.hidden_size
        key = self.norm_key(self.key_proj(embeddings))
        value = self.value_proj(embeddings)
        query = self.norm_query(hidden_states)
        gate = (key.view(-1, hc, h) * query.view(-1, hc, h)).sum(dim=-1, keepdim=True) / (h ** 0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)          # [T, hc, h]
        flat = gated.flatten(-2)                                    # [T, hc*h]
        normed = self.norm_conv(flat)
        k = self.conv_kernel

        if all(length == 1 for length in lens):
            # Decode step: one token per request, vectorised and entirely on-device
            # (the CUDA-graph path). `F.conv1d` and per-request Python indices are
            # not capturable, so the 4 dilated taps are summed explicitly.
            slots = forward_batch.req_pool_indices.long()
            x = torch.cat([conv_all.index_select(0, slots), normed.unsqueeze(-1)], dim=2)
            w = self.conv1d.weight[:, 0].float()                    # [C, k]
            acc = x[:, :, 0:1].float() * w[None, :, 0:1]
            for tap in range(1, k):
                d = tap * self.dilation
                acc = acc.addcmul(x[:, :, d:d + 1].float(), w[None, :, tap:tap + 1])
            out = F.silu(acc).squeeze(-1).to(hidden_states.dtype)   # [T, C]
            conv_all.index_copy_(0, slots, x[:, :, -self.state_len:].contiguous())
            return flat + out

        # Prefill / chunked extend: one dilated causal conv per request over
        # [previous state | this chunk].
        slots_cpu = forward_batch.req_pool_indices.tolist()
        outputs = []
        cursor = 0
        for slot, length in zip(slots_cpu, lens):
            x = torch.cat([conv_all[slot], normed[cursor:cursor + length].t()], dim=1)
            y = F.silu(F.conv1d(x.unsqueeze(0), self.conv1d.weight, dilation=self.dilation,
                                groups=hc * h))[0]
            outputs.append(y[:, -length:].t())
            conv_all[slot] = x[:, -self.state_len:]
            cursor += length
        return flat + torch.cat(outputs, dim=0)


class Qwen4GatedDeltaNet(GatedDeltaNet):
    """Qwen3.5 GDN with Qwen4's sigmoid output gate (`gate_mode` in the fused kernel)."""

    gate_activation = "sigmoid"


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_id: int,
                 quant_config: Optional[QuantizationConfig] = None, prefix: str = ""):
        super().__init__()
        self.layer_id = layer_id
        self.block_type = config.layer_types[layer_id]
        prefix = f"{prefix}.layers.{layer_id}"
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config, layer_id, quant_config=quant_config,
                                                   prefix=f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen3_5Attention(config, layer_id, quant_config=quant_config,
                                              prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4MoE(config)
        self.ple = None
        if layer_id + 1 in config.ple_layer_ids:
            self.ple = Qwen4PLELayer(config, layer_id, config.ple_layer_ids.index(layer_id + 1),
                                     config.model_path)
        self.attn_hyper_connection = GatedResidual(config)
        self.mlp_hyper_connection = GatedResidual(config)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor,
                forward_batch: ForwardBatch, input_ids: torch.Tensor) -> torch.Tensor:
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, input_ids, forward_batch)

        h, hyper_input, inject = self.attn_hyper_connection(hidden_states)
        attn = self.linear_attn if self.block_type == "linear_attention" else self.self_attn
        out = attn(positions, h, forward_batch)
        hidden_states = hyper_input + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)

        h, hyper_input, inject = self.mlp_hyper_connection(hidden_states)
        out = self.mlp(h)
        return hyper_input + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class Qwen4Model(nn.Module):
    # Decode steps are captured into CUDA graphs: the PLE n-gram lookup happens on the
    # host before the forward (`prepare_forward_inputs`), so the graph itself is pure
    # device work (the table is 20 GB, far too large to keep on the GPU).
    supports_cuda_graph = True

    def __init__(self, config: ModelConfig, attn_cls=None,
                 quant_config: Optional[QuantizationConfig] = None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size,
                                                   prefix=f"{prefix}.embed_tokens")
        self.layers = nn.ModuleList([
            Qwen4DecoderLayer(config, i, quant_config=quant_config, prefix=prefix)
            for i in range(config.num_hidden_layers)
        ])
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False)
        budget = config.hf_text_config.get("indexer_budget")
        self._dense_limit = int(budget) + int(config.hf_text_config.get("indexer_compress_ratio", 1)) - 1 \
            if budget else None
        # The runner hoists the host-side PLE lookup out of the graph; that needs a single
        # PLE layer (the checkpoint has exactly one). More than one -> decode eagerly.
        ple_layers = [layer.ple for layer in self.layers if layer.ple is not None]
        self._ple_layer = ple_layers[0] if len(ple_layers) == 1 else None
        self.graph_extra_input_dim = config.ple_embed_dim if self._ple_layer is not None else 0
        if len(ple_layers) > 1:
            self.supports_cuda_graph = False

    def prepare_forward_inputs(self, forward_batch: ForwardBatch) -> None:
        """Gather this batch's PLE n-gram embeddings on the host (outside any CUDA graph)."""
        if self._ple_layer is not None:
            forward_batch.ple_embeds = self._ple_layer.compute_embeddings(
                forward_batch.input_ids, forward_batch)

    def can_run_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        if forward_batch.ple_embeds is None or self._ple_layer is None:
            return False
        lens = forward_batch.seq_lens_cpu
        if self._dense_limit is not None and lens and max(lens) > self._dense_limit:
            return False    # the dense-fallback limit check lives in the (uncaptured) forward
        return True

    def _prepare_forward(self, input_ids, positions, forward_batch, input_embeds) -> None:
        # Zero the recurrent / PLE states of requests that start from no cache. (The fused
        # GDN kernel also handles `fresh` itself, but the eager fallback reads state as-is.)
        pool = forward_batch.token_to_kv_pool.mamba_pool
        if pool is None or forward_batch.forward_mode.is_decode() \
                or forward_batch.extend_prefix_lens_cpu is None:
            return
        fresh = [i for i, p in enumerate(forward_batch.extend_prefix_lens_cpu) if p == 0]
        if fresh:
            idx = torch.tensor(fresh, dtype=torch.int64, device=positions.device)
            pool.zero_slots(forward_batch.req_pool_indices[idx])

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
                forward_batch: ForwardBatch, input_embeds: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self._dense_limit is not None:
            lens = forward_batch.seq_lens_cpu
            longest = max(lens) if lens else int(forward_batch.seq_lens.max())
            if longest > self._dense_limit:
                raise NotImplementedError(
                    f"Qwen4-Exp QSA indexer top-k is not implemented; dense context limit is "
                    f"{self._dense_limit} tokens (got {longest})")
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        hidden = hidden.repeat(1, self.config.hc_count)
        self._prepare_forward(input_ids, positions, forward_batch, input_embeds)
        for layer in self.layers:
            hidden = layer(positions, hidden, forward_batch, input_ids)
        return self.hyper_connection_mixer(hidden)


_EXPERT_RE = re.compile(
    r"^(?P<owner>model\.layers\.\d+)\.mlp\.experts\.(?P<e>\d+)\."
    r"(?P<proj>gate|up|down)_proj\."
    r"(?P<kind>weight_packed|weight_scale|weight_global_scale)$")


@ModelRegistry.register("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                        "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")
class Qwen4ExpForCausalLM(LlamaForCausalLMBase):
    model_cls = Qwen4Model
    # The shared expert keeps the checkpoint's separate gate/up/down names; only
    # the fused q/k/v attention projection is merged. Routed experts load through
    # `_EXPERT_RE`, not through this table.
    stacked_params_mapping = [
        ("qkv_proj", "q_proj", "q"),
        ("qkv_proj", "k_proj", "k"),
        ("qkv_proj", "v_proj", "v"),
    ]

    @staticmethod
    def skip_weight_name(name: str) -> bool:
        return ".ngram_embedding.shard_" in name

    def __init__(self, config: ModelConfig, quant_config: Optional[QuantizationConfig] = None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.mtp = None
        # CUDA-graph decode needs a per-token host-gathered buffer (Qwen4 PLE embeddings).
        self.graph_extra_input_dim = getattr(self.model, "graph_extra_input_dim", 0)

    def prepare_forward_inputs(self, forward_batch: ForwardBatch) -> None:
        self.model.prepare_forward_inputs(forward_batch)

    def can_run_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        return self.model.can_run_cuda_graph(forward_batch)

    def load_weights(self, weights: Iterable[tuple]) -> Tuple[Set[str], Set[str]]:
        params = dict(self.named_parameters())
        params.update(dict(self.named_buffers()))
        loaded: Set[str] = set()
        unexpected: Set[str] = set()
        for name, w in weights:
            if ".ngram_embedding.shard_" in name:
                continue
            if name.endswith(".input_scale"):          # W4A4 scales: lily runs W4A16
                continue
            if name.startswith("model.visual.") or name.startswith("mtp.") \
                    or ".self_attn.indexer." in name:  # QSA indexer: dense fallback only
                unexpected.add(name)
                continue
            if name.startswith("lm_head.") and self.config.tie_word_embeddings:
                continue
            name = name.replace("model.language_model.", "model.", 1)

            if name.endswith(".weight_scale_2"):
                # ModelOpt: W = e2m1 * scale * scale_2; lily divides by its global scale.
                name = name[:-len("weight_scale_2")] + "weight_global_scale"
                w = (1.0 / w.float()).reshape(1)
            elif name.endswith(".weight") and w.dtype == torch.uint8:
                name = name[:-len("weight")] + "weight_packed"

            m = _EXPERT_RE.match(name)
            if m:
                owner, e, proj, kind = m.group("owner"), int(m.group("e")), m.group("proj"), m.group("kind")
                layer = self.model.layers[int(owner.rsplit(".", 1)[1])]
                layer.mlp.experts.load_expert(e, proj, kind, w)
                tag = "down" if proj == "down" else "gate_up"
                loaded.add(f"{owner}.mlp.experts.{tag}_"
                           f"{ {'weight_packed': 'packed', 'weight_scale': 'scale', 'weight_global_scale': 'gscale'}[kind] }")
                continue

            # checkpoint `in_proj_{qkv,z,b,a}` -> merged GDN `in_proj`
            in_proj_part = None
            if ".linear_attn.in_proj_" in name:
                in_proj_part = name.split(".linear_attn.in_proj_", 1)[1].split(".", 1)[0]
                name = name.replace(f".in_proj_{in_proj_part}.", ".in_proj.", 1)

            shard_id = None
            for mapped, weight_name, sid in self.stacked_params_mapping:
                if weight_name in name:
                    name = name.replace(weight_name, mapped)
                    shard_id = sid
                    break

            if name not in params:
                unexpected.add(name)
                continue
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            try:
                if in_proj_part == "qkv":
                    tp_size, tp_rank = get_tp_info()
                    from lily.models.qwen3_5 import _rank_segments
                    if w.numel() == 1:
                        segs = [w] * 3
                    else:
                        segs = _rank_segments(
                            w, self.config.linear_num_key_heads, self.config.linear_num_value_heads,
                            self.config.linear_key_head_dim, self.config.linear_value_head_dim,
                            tp_rank, tp_size)
                    for sid, part in enumerate(segs):
                        loader(param, part, sid)
                elif in_proj_part is not None:
                    loader(param, w, GatedDeltaNet.IN_PROJ_SHARDS[in_proj_part])
                elif shard_id is not None:
                    loader(param, w, shard_id)
                else:
                    loader(param, w)
            except (AssertionError, RuntimeError) as e:
                raise RuntimeError(
                    f"failed loading checkpoint tensor {name!r} shape={tuple(w.shape)} "
                    f"dtype={w.dtype} into param shape={tuple(param.shape)} shard={shard_id!r}: {e}") from e
            loaded.add(name)
        return loaded, unexpected


