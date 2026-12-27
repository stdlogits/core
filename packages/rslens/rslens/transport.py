"""R-lens and S-lens Jacobian transport estimators built directly on ``relp.layers``.

Supports:
- Standard pre-norm, sandwich, outputs-only, parallel residual, gated/bTGA softmax attention,
  Gated DeltaNet / bGDN, sparse MoE, and Block Attention Residual (BAR) stacks (including
  attention-only BAR stacks with ``mlp=None``).
- Both ``rules="relp"`` and ``rules="standard"`` derivatives.
- Position-weighted (``doc_weighting="positions"``) and equal-document-weighted
  (``doc_weighting="equal"``) split-half accumulation.
- Single-pass fused ``cov + R + S`` estimation via :func:`joint_doc` and ``relp.linearize(..., cov_callback=...)``.
- Targeted covector pullback via :func:`input_reads_doc`.
- Layer-major contracted-MLP tiling, split Attention/DeltaNet compiled steps, optional CUDA
  SR-FP8 caching, adaptive OOM / MPS async zero-row retry, exact rectangular subspace ``basis``,
  and approximate Hutchinson probing (``n_probes``, marking ``RSLenses.is_probed = True``).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, cast

import torch
import torch.nn as nn
from relp._device import promote_work_dtype
from relp.adapters import from_module
from relp.kernels import cuda as cuda_kernels
from relp.layers import (
    DeltaNet,
    DenseMLP,
    Layer,
    MLPChunk,
    MoE,
    RouterMap,
    contract_chunk_fp8,
    jvp,
    linearize,
    mix_jvp,
    mix_vjp,
    mlp_bmm_jvp,
    mlp_bmm_vjp,
    mlp_chunk_jvp,
    mlp_chunk_vjp,
    moe_jvp_layer,
    moe_vjp_layer,
    offload,
    prefetch,
    quantize_mix_fp8,
    resident,
    router_jvp,
    rows,
    slice_mlp,
    vjp,
)
from relp.layers.compose import _fp8_scale
from relp.layers.norms import MLP_CHUNK, _dtype
from relp.rules import Rules
from relp.spec import DeltaNetSpec, DenseMLPSpec, NormSpec, StackSpec

from rslens.metric import RSLenses, Sums

log = logging.getLogger(__name__)

SKIP_FIRST: int = 16
TARGETS: dict[str, tuple[str, ...]] = {"R": ("out", "mid"), "S": ("mid", "out")}
BAR_TARGETS: dict[str, tuple[str, ...]] = {"R": ("out", "mid", "in", "attn"), "S": ("mid", "out")}
DIM_BATCH: int = 256

DocWeighting = Literal["positions", "equal"]
CompileSteps = bool | Literal["auto"]

_FP8_SEEDS: dict[torch.device, torch.Tensor] = {}


class AsyncZeroRowsError(RuntimeError):
    """Raised when an accelerator returns an all-zero staged block (async command-queue exhaustion)."""


class Accumulator:
    """Split-half accumulator of per-document Jacobian estimates ``[layer, d_out, d_in]`` per target.

    Supports ``doc_weighting="positions"`` (each document weighted by its valid position count)
    and ``doc_weighting="equal"`` (each document weighted equally regardless of length).
    """

    def __init__(
        self,
        layers: Mapping[str, int],
        d: int,
        device: torch.device | str = "cpu",
        *,
        d_in: int | None = None,
        d_out: int | None = None,
        doc_weighting: DocWeighting = "positions",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if doc_weighting not in ("positions", "equal"):
            raise ValueError(f"doc_weighting must be 'positions' or 'equal', got {doc_weighting!r}")
        dev = torch.device(device)
        if dtype == torch.float64 and dev.type == "mps":
            dtype = torch.float32
        out_dim = d if d_out is None else int(d_out)
        in_dim = d if d_in is None else int(d_in)
        self.sums: dict[tuple[str, int], torch.Tensor] = {
            (t, h): torch.zeros(int(n), out_dim, in_dim, device=dev, dtype=dtype)
            for t, n in layers.items()
            for h in (0, 1)
        }
        self.n_docs: list[int] = [0, 0]
        self.weights: list[float] = [0.0, 0.0]
        self.doc_weighting: DocWeighting = doc_weighting

    def mean(self, target: str, half: int | None = None) -> torch.Tensor:
        """Weighted mean ``[n_layers, d_out, d_in]`` across both halves (or one ``half``)."""
        halves = (0, 1) if half is None else (half,)
        w = sum(self.weights[h] for h in halves)
        if w <= 0.0:
            return torch.full_like(self.sums[(target, 0)], float("nan"))
        total = self.sums[(target, halves[0])].clone()
        for h in halves[1:]:
            total.add_(self.sums[(target, h)])
        return total / w

    def split_half(self, target: str) -> list[float]:
        """Per layer, ``||mean_even - mean_odd||_F / ||mean||_F`` (``nan`` if a half is empty)."""
        a = self.sums[(target, 0)]
        b = self.sums[(target, 1)]
        w0, w1 = self.weights
        n_l = int(a.shape[0])
        if not (w0 > 0.0 and w1 > 0.0):
            return [float("nan")] * n_l
        out: list[float] = []
        for l in range(n_l):
            m0 = a[l] / w0
            m1 = b[l] / w1
            mm = (a[l] + b[l]) / (w0 + w1)
            denom = float(mm.norm().item())
            out.append(float((m0 - m1).norm().item()) / max(denom, 1e-12))
        return out

    def merge(self, other: Accumulator) -> Accumulator:
        """Merge ``other`` into ``self`` in place and return ``self``."""
        if self.doc_weighting != other.doc_weighting:
            raise ValueError(
                f"Cannot merge Accumulators with different doc_weighting: "
                f"{self.doc_weighting!r} vs {other.doc_weighting!r}"
            )
        for key, tensor in other.sums.items():
            dst = self.sums[key]
            dst.add_(tensor.to(device=dst.device, dtype=dst.dtype))
        self.n_docs = [a + b for a, b in zip(self.n_docs, other.n_docs, strict=True)]
        self.weights = [a + b for a, b in zip(self.weights, other.weights, strict=True)]
        return self

    def state(self) -> dict[str, Any]:
        """Return a plain dict snapshot of this accumulator."""
        return {
            "sums": {k: v.clone() for k, v in self.sums.items()},
            "n_docs": list(self.n_docs),
            "weights": list(self.weights),
            "doc_weighting": self.doc_weighting,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any], device: torch.device | str | None = None) -> Accumulator:
        """Restore an :class:`Accumulator` from :meth:`state`."""
        acc = cls.__new__(cls)
        dev = None if device is None else torch.device(device)
        raw_sums: Mapping[tuple[str, int], torch.Tensor] = state["sums"]
        acc.sums = {}
        for k, v in raw_sums.items():
            if dev is None:
                acc.sums[k] = v.clone()
            elif dev.type == "mps" and v.dtype == torch.float64:
                acc.sums[k] = v.float().to(dev)
            else:
                acc.sums[k] = v.to(dev)
        acc.n_docs = [int(x) for x in state["n_docs"]]
        acc.weights = [float(w) for w in state["weights"]]
        acc.doc_weighting = state.get("doc_weighting", "positions")
        return acc


class _BARRouterWeightAcc:
    """Internal weighted accumulator for BAR mean routing weights across documents."""

    def __init__(self, n_layers: int, doc_weighting: DocWeighting, dtype: torch.dtype) -> None:
        self.n_layers = n_layers
        self.doc_weighting = doc_weighting
        self.dtype = dtype
        self.attn_sums: list[torch.Tensor | None] = [None] * n_layers
        self.mlp_sums: list[torch.Tensor | None] = [None] * n_layers
        self.readout_sum: torch.Tensor | None = None
        self.total_w: float = 0.0

    def record(self, maps: Sequence[Layer]) -> None:
        if not maps:
            return
        n_rows = int(maps[0].n_rows)
        if n_rows <= 0:
            return
        w_doc = 1.0 if self.doc_weighting == "equal" else float(n_rows)
        for l_idx, m in enumerate(maps):
            if m.r_attn is not None:
                wm = m.r_attn.w.detach().to(device="cpu", dtype=self.dtype).mean(dim=0) * w_doc
                prev = self.attn_sums[l_idx]
                self.attn_sums[l_idx] = wm if prev is None else (prev + wm)
            if m.r_mlp is not None:
                wm = m.r_mlp.w.detach().to(device="cpu", dtype=self.dtype).mean(dim=0) * w_doc
                prev = self.mlp_sums[l_idx]
                self.mlp_sums[l_idx] = wm if prev is None else (prev + wm)
        last_ro = maps[-1].r_readout
        if last_ro is not None:
            wm = last_ro.w.detach().to(device="cpu", dtype=self.dtype).mean(dim=0) * w_doc
            self.readout_sum = wm if self.readout_sum is None else (self.readout_sum + wm)
        self.total_w += w_doc

    def finish(
        self,
        device: torch.device,
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor | None]:
        if self.total_w <= 0.0:
            return [None] * self.n_layers, [None] * self.n_layers, None

        def _norm(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            out = t / self.total_w
            if device.type == "mps" and out.dtype == torch.float64:
                return out.float().to(device)
            return out.to(device)

        return (
            [_norm(t) for t in self.attn_sums],
            [_norm(t) for t in self.mlp_sums],
            _norm(self.readout_sum),
        )


def target_layers(lens: str, target: str, n: int, *, bar: bool = False) -> int:
    """Number of layers held by ``(lens, target)`` for an ``n``-layer stack."""
    return n - 1 if ((lens, target) == ("R", "out") and not bar) else n


def _is_bar_maps(maps: Sequence[Layer | None]) -> bool:
    """Detect BAR stacks even when ``mlp=None`` (``r_mlp is None`` on all layers)."""
    return any(
        m is not None and (m.r_attn is not None or m.r_mlp is not None or m.r_readout is not None)
        for m in maps
    )


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, AsyncZeroRowsError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(tok in msg for tok in ("out of memory", "command buffer", "mps backend"))
    return False


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _stage_doc_out(acc: Accumulator, kinds: set[str], half: int) -> dict[str, torch.Tensor]:
    """Allocate per-doc staging buffers on CPU (zero extra GPU VRAM, clean rollback on OOM)."""
    return {
        t: torch.zeros(acc.sums[(t, half)].shape, device="cpu", dtype=acc.sums[(t, half)].dtype)
        for t in kinds
    }


def _commit_doc_out(acc: Accumulator, doc_out: Mapping[str, torch.Tensor], half: int, w_doc: float) -> None:
    for t, val in doc_out.items():
        dst = acc.sums[(t, half)]
        dst.add_(val if dst.device.type == "cpu" else val.to(device=dst.device))
    acc.n_docs[half] += 1
    acc.weights[half] += w_doc


def _check_doc_mps_zeros(
    doc_out: Mapping[str, torch.Tensor],
    device: torch.device,
    *,
    dim_batch: int,
    expect_nonzero: bool,
    skip_zero_layers: Mapping[str, set[int]] | None = None,
) -> None:
    """Check once per document (on CPU-staged output, zero GPU sync) for MPS async zero-layer collapse.

    When ``dim_batch <= 1``, genuine zero layers (e.g. ablated/zeroed weights or nullspace bases)
    are accepted cleanly without raising.
    """
    if device.type != "mps" or not expect_nonzero or dim_batch <= 1:
        return
    for t, val in doc_out.items():
        if val.numel() == 0:
            continue
        skip_set = None if skip_zero_layers is None else skip_zero_layers.get(t)
        layer_max = val.abs().amax(dim=(-2, -1))
        for l_idx in range(int(layer_max.shape[0])):
            if skip_set is not None and l_idx in skip_set:
                continue
            if float(layer_max[l_idx].item()) == 0.0:
                raise AsyncZeroRowsError(
                    f"MPS transport pass returned an all-zero layer Jacobian for target {t!r} "
                    f"layer {l_idx} at dim_batch={dim_batch}"
                )


def _row_weights(
    N: int,
    mask: torch.Tensor | None,
    doc_weighting: DocWeighting,
    device: torch.device,
    work: torch.dtype,
) -> tuple[torch.Tensor, float]:
    """Build per-row sum weights ``[N]`` and document weight scalar."""
    base = (
        torch.ones(N, device=device, dtype=work)
        if mask is None
        else mask.detach().to(device=device, dtype=work).reshape(N)
    )
    count = float(base.sum().item())
    if doc_weighting == "equal":
        if count <= 0.0:
            return base, 0.0
        return base / count, 1.0
    return base, count


def _tangent_dtype(maps: Sequence[Layer]) -> torch.dtype:
    dt = _dtype(maps[0])
    if dt == torch.float64:
        return torch.float64
    if dt == torch.bfloat16:
        return torch.bfloat16
    return torch.float32


def _blocks(k: int, dim_batch: int, N: int = 128) -> list[tuple[int, int]]:
    shift = (max(0, N - 1) // 128).bit_length()
    b_eff = max(1, min(dim_batch, max(32, dim_batch >> shift)))
    return [(s, min(b_eff, k - s)) for s in range(0, k, b_eff)]


def _contracts(maps: Sequence[Layer], tangents: int, d: int) -> bool:
    """Whether to use the layer-major contracted-MLP sweep."""
    return (
        tangents == d
        and all(isinstance(m.mlp, (DenseMLP, MoE)) for m in maps)
        and all(m.mix is not None for m in maps)
    )


def _fp8_rmax(w: torch.Tensor) -> torch.Tensor:
    """Cached per-neuron row maxima ``[F]`` fp32 keyed on ``(w.device, w._version)``."""
    key = (w.device, int(w._version))
    cached: tuple[tuple[torch.device, int], torch.Tensor] | None = getattr(w, "_fp8_rmax_cache", None)
    if cached is None or cached[0] != key:
        r = w.abs().amax(dim=1).float()
        setattr(w, "_fp8_rmax_cache", (key, r))
        return r
    return cached[1]


def _mlp_chunk(d: int, fp8: bool, dev: torch.device) -> int:
    base = 2 * MLP_CHUNK if fp8 else MLP_CHUNK
    if dev.type != "cuda":
        return base
    try:
        _, total_b = torch.cuda.mem_get_info(dev)
    except Exception:
        return base
    if d <= 2048 and total_b >= (40 << 30):
        return 128 if fp8 else 64
    if d <= 4096 and total_b >= (70 << 30):
        return 64 if fp8 else 32
    return base


def _can_cache_m(dev: torch.device, need_bytes: int) -> bool:
    if dev.type != "cuda":
        return False
    free_b, total_b = torch.cuda.mem_get_info(dev)
    avail_b = free_b + (torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
    return avail_b - need_bytes > max(8 << 30, int(total_b * 0.25))


def _dequant_fp8(m8: torch.Tensor, s: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return (m8.float() * s).to(dt)


def _seed(b: int, N: int, d: int, start: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.zeros(b, N, d, device=device, dtype=dtype)
    i = torch.arange(b, device=device)
    x[i, :, start + i] = 1.0
    return x


def _fp8_seed(holder: Any, device: torch.device) -> torch.Tensor:
    if holder is not None and not isinstance(holder, StackSpec):
        s: torch.Tensor | None = getattr(holder, "_fp8_seed", None)
        if s is None or s.device != device:
            s = torch.tensor(1, dtype=torch.int32, device=device)
            setattr(holder, "_fp8_seed", s)
    else:
        s = _FP8_SEEDS.get(device)
        if s is None:
            s = torch.tensor(1, dtype=torch.int32, device=device)
            _FP8_SEEDS[device] = s
    s.add_(1000003)
    return s


@functools.cache
def _compiled(step: Callable[..., Any]) -> Callable[..., Any]:
    if torch._dynamo.config.cache_size_limit < 64:
        torch._dynamo.config.cache_size_limit = 64
    return torch.compile(step, dynamic=False)


def _should_compile(compile_steps: CompileSteps, device: torch.device, d: int) -> bool:
    """Resolve ``compile_steps``: ``"auto"`` compiles on CUDA and on MPS when ``d >= 256``."""
    if compile_steps == "auto":
        if device.type == "cuda":
            return True
        if device.type == "mps":
            return d >= 256
        return False
    return bool(compile_steps) and device.type in ("cuda", "mps")


def _maybe_compile(step: Callable[..., Any], device: torch.device, enable: bool) -> Callable[..., Any]:
    return _compiled(step) if (enable and device.type in ("cuda", "mps")) else step


def _res_resident(model_or_spec: StackSpec | nn.Module, layer: int) -> None:
    if isinstance(model_or_spec, nn.Module):
        resident(model_or_spec, layer)


def _res_prefetch(model_or_spec: StackSpec | nn.Module, layer: int) -> None:
    if isinstance(model_or_spec, nn.Module):
        prefetch(model_or_spec, layer)


def _has_offload(model_or_spec: StackSpec | nn.Module) -> bool:
    return isinstance(model_or_spec, nn.Module) and getattr(model_or_spec, "_offload", None) is not None


def _resolve_target(model_or_spec: StackSpec | nn.Module) -> StackSpec | nn.Module:
    """Resolve a non-offloaded ``nn.Module`` to :class:`relp.StackSpec` once (filling Sprout embeds if needed)."""
    if not isinstance(model_or_spec, nn.Module) or _has_offload(model_or_spec):
        return model_or_spec
    spec = from_module(model_or_spec)
    emb_w = spec.embed_weight
    pos_w = spec.embed_pos_weight
    changed = False
    if emb_w is None:
        emb_mod = getattr(model_or_spec, "embed", None)
        if isinstance(emb_mod, nn.Embedding):
            emb_w = emb_mod.weight
            changed = True
    if pos_w is None:
        pos_mod = getattr(model_or_spec, "pos_embed", None)
        if isinstance(pos_mod, nn.Embedding):
            pos_w = pos_mod.weight
            changed = True
    return replace(spec, embed_weight=emb_w, embed_pos_weight=pos_w) if changed else spec


# ---------------------------------------------------------------------------
# Layer-major step kernels (preserve work dtype: FP64 when model is FP64, else FP32)
# ---------------------------------------------------------------------------

def _s_full_step(m: Layer, X: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    X_out, mid = jvp(m, X)
    w3 = rw[None, :, None]
    return X_out, (mid * w3).sum(dim=1), (X_out * w3).sum(dim=1)


def _s_mix_step(
    m: Layer,
    X: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = X.dtype
    work = promote_work_dtype(dt)
    xf = X.to(work)
    a = mix_jvp(m, xf, fp8_w, seed)
    if m.attn_gain != 1.0:
        a = a * m.attn_gain
    mid = xf + a
    return mid.to(dt), (mid * rw[None, :, None]).sum(dim=1)


def _s_dn_step(
    m: Layer,
    X: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _s_mix_step(m, X, rw, fp8_w, seed)


def _s_mix_par_step(
    m: Layer,
    X: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    dt = X.dtype
    work = promote_work_dtype(dt)
    a = mix_jvp(m, X.to(work), fp8_w, seed)
    if m.attn_gain != 1.0:
        a = a * m.attn_gain
    return a.to(dt)


def _s_dn_par_step(
    m: Layer,
    X: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_mix_par_step(m, X, fp8_w, seed)


def _s_mlp_step(c: MLPChunk, Xc: torch.Tensor, rw: torch.Tensor, mlp_gain: float) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = mlp_chunk_jvp(c, Xc)
    if mlp_gain != 1.0:
        z = z * mlp_gain
    out = Xc.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_par_step(
    c: MLPChunk,
    Xc: torch.Tensor,
    Ac: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = mlp_chunk_jvp(c, Xc)
    if mlp_gain != 1.0:
        z = z * mlp_gain
    out = Xc.to(work) + Ac.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = mlp_bmm_jvp(c, M, Xc)
    if mlp_gain != 1.0:
        z = z * mlp_gain
    out = Xc.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_mlp_bmm_par_step(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    Ac: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xc.dtype
    work = promote_work_dtype(dt)
    z = mlp_bmm_jvp(c, M, Xc)
    if mlp_gain != 1.0:
        z = z * mlp_gain
    out = Xc.to(work) + Ac.to(work) + z
    if c.s is not None:
        out = out * c.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _r_mlp_step(c: MLPChunk, Gc: torch.Tensor, rw: torch.Tensor, mlp_gain: float) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    gf = Gc.to(work) * c.s if c.s is not None else Gc.to(work)
    g_in = gf * mlp_gain if mlp_gain != 1.0 else gf
    G = gf + mlp_chunk_vjp(c, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_mlp_par_step(c: MLPChunk, Gc: torch.Tensor, mlp_gain: float) -> torch.Tensor:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    g_in = Gc.to(work) * mlp_gain if mlp_gain != 1.0 else Gc.to(work)
    return mlp_chunk_vjp(c, g_in).to(dt)


def _r_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Gc: torch.Tensor,
    rw: torch.Tensor,
    mlp_gain: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    gf = Gc.to(work) * c.s if c.s is not None else Gc.to(work)
    g_in = gf * mlp_gain if mlp_gain != 1.0 else gf
    G = gf + mlp_bmm_vjp(c, M, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_mlp_bmm_par_step(c: MLPChunk, M: torch.Tensor, Gc: torch.Tensor, mlp_gain: float) -> torch.Tensor:
    dt = Gc.dtype
    work = promote_work_dtype(dt)
    g_in = Gc.to(work) * mlp_gain if mlp_gain != 1.0 else Gc.to(work)
    return mlp_bmm_vjp(c, M, g_in).to(dt)


def _r_mix_step(
    m: Layer,
    G: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = G.dtype
    work = promote_work_dtype(dt)
    gf = G.to(work)
    g_in = gf * m.attn_gain if m.attn_gain != 1.0 else gf
    G2 = gf + mix_vjp(m, g_in, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(dim=1)


def _r_dn_step(
    m: Layer,
    G: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_mix_step(m, G, rw, fp8_w, seed)


def _r_mix_par_step(
    m: Layer,
    G: torch.Tensor,
    Gm: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = G.dtype
    work = promote_work_dtype(dt)
    gf = G.to(work)
    g_in = gf * m.attn_gain if m.attn_gain != 1.0 else gf
    G2 = gf + Gm.to(work) + mix_vjp(m, g_in, fp8_w, seed)
    return G2.to(dt), (G2 * rw[None, :, None]).sum(dim=1)


def _r_dn_par_step(
    m: Layer,
    G: torch.Tensor,
    Gm: torch.Tensor,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_mix_par_step(m, G, Gm, rw, fp8_w, seed)


def _s_moe_step(m: Layer, Xb: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xb.dtype
    work = promote_work_dtype(dt)
    xf = Xb.to(work)
    z = moe_jvp_layer(m, xf)
    if m.mlp_gain != 1.0:
        z = z * m.mlp_gain
    out = xf + z
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _s_moe_par_step(m: Layer, Xb: torch.Tensor, Ab: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Xb.dtype
    work = promote_work_dtype(dt)
    xf = Xb.to(work)
    z = moe_jvp_layer(m, xf)
    if m.mlp_gain != 1.0:
        z = z * m.mlp_gain
    out = xf + Ab.to(work) + z
    if m.s is not None:
        out = out * m.s
    return out.to(dt), (out * rw[None, :, None]).sum(dim=1)


def _r_moe_step(m: Layer, Gb: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dt = Gb.dtype
    work = promote_work_dtype(dt)
    gf = Gb.to(work) * m.s if m.s is not None else Gb.to(work)
    g_in = gf * m.mlp_gain if m.mlp_gain != 1.0 else gf
    G = gf + moe_vjp_layer(m, g_in)
    return G.to(dt), (G * rw[None, :, None]).sum(dim=1)


def _r_moe_par_step(m: Layer, Gb: torch.Tensor) -> torch.Tensor:
    dt = Gb.dtype
    work = promote_work_dtype(dt)
    g_in = Gb.to(work) * m.mlp_gain if m.mlp_gain != 1.0 else Gb.to(work)
    return moe_vjp_layer(m, g_in).to(dt)


# ---------------------------------------------------------------------------
# Compiled BAR router & sublayer step kernels
# ---------------------------------------------------------------------------

def _bar_router_jvp_step(rmap: RouterMap, *srcs: torch.Tensor) -> torch.Tensor:
    return router_jvp(rmap, list(srcs)).to(srcs[0].dtype)


def _bar_router_jvp_sum_step(
    rmap: RouterMap,
    rw: torch.Tensor,
    *srcs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = router_jvp(rmap, list(srcs))
    return out.to(srcs[0].dtype), (out * rw[None, :, None]).sum(dim=1)


def _bar_reduce_rows(x: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    return (x.to(work) * rw[None, :, None]).sum(dim=1)


def _bar_router_vjp_step(rmap: RouterMap, g: torch.Tensor, *dsts: torch.Tensor) -> None:
    """In-place reverse derivative through a BAR router into slots ``1 .. n_total - 1`` (slot 0 is ``e_tok``)."""
    if not dsts:
        return
    work = promote_work_dtype(g.dtype)
    gf = g.to(work)
    w = rmap.w.to(work)
    vals = rmap.vals.to(work)
    u = rmap.u.to(work)
    n_total = len(dsts) + 1
    gws = [(gf * vals[:, s][None]).sum(dim=-1) for s in range(n_total)]
    wgw = w[:, 0][None] * gws[0]
    for s in range(1, n_total):
        wgw = wgw + w[:, s][None] * gws[s]
    for s in range(1, n_total):
        coeff = w[:, s][None] * (gws[s] - wgw)
        delta = w[:, s][None, :, None] * gf + coeff.unsqueeze(-1) * u[:, s][None]
        d_s = dsts[s - 1]
        d_s.copy_((d_s.to(work) + delta).to(d_s.dtype))


def _bar_passthru_vjp(g: torch.Tensor, dsts: list[torch.Tensor], sl: slice) -> None:
    """Reverse derivative for ``router is None`` (primal returned ``srcs[-1]``)."""
    if not dsts:
        return
    work = promote_work_dtype(g.dtype)
    d_last = dsts[-1][sl]
    d_last.copy_((d_last.to(work) + g.to(work)).to(d_last.dtype))


def _s_bar_mix_open(
    m: Layer,
    x: torch.Tensor,
    gain: float,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    a = mix_jvp(m, x.to(work), fp8_w, seed)
    if gain != 1.0:
        a = a * gain
    return a.to(x.dtype)


def _s_bar_mix_add(
    m: Layer,
    x: torch.Tensor,
    partial: torch.Tensor,
    gain: float,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    work = promote_work_dtype(x.dtype)
    a = mix_jvp(m, x.to(work), fp8_w, seed)
    if gain != 1.0:
        a = a * gain
    return (partial.to(work) + a).to(x.dtype)


def _s_bar_dn_open(
    m: Layer,
    x: torch.Tensor,
    gain: float,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_bar_mix_open(m, x, gain, fp8_w, seed)


def _s_bar_dn_add(
    m: Layer,
    x: torch.Tensor,
    partial: torch.Tensor,
    gain: float,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> torch.Tensor:
    return _s_bar_mix_add(m, x, partial, gain, fp8_w, seed)


def _s_bar_mlp_add(c: MLPChunk, Xc: torch.Tensor, partial_c: torch.Tensor, gain: float) -> torch.Tensor:
    work = promote_work_dtype(Xc.dtype)
    dz = mlp_chunk_jvp(c, Xc)
    if gain != 1.0:
        dz = dz * gain
    return (partial_c.to(work) + dz).to(Xc.dtype)


def _s_bar_mlp_bmm_add(
    c: MLPChunk,
    M: torch.Tensor,
    Xc: torch.Tensor,
    partial_c: torch.Tensor,
    gain: float,
) -> torch.Tensor:
    work = promote_work_dtype(Xc.dtype)
    dz = mlp_bmm_jvp(c, M, Xc)
    if gain != 1.0:
        dz = dz * gain
    return (partial_c.to(work) + dz).to(Xc.dtype)


def _s_bar_moe_add(m: Layer, Xb: torch.Tensor, partial_b: torch.Tensor, gain: float) -> torch.Tensor:
    work = promote_work_dtype(Xb.dtype)
    dz = moe_jvp_layer(m, Xb.to(work))
    if gain != 1.0:
        dz = dz * gain
    return (partial_b.to(work) + dz).to(Xb.dtype)


def _r_bar_mlp_step(
    c: MLPChunk,
    Gc: torch.Tensor,
    gain: float,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(Gc.dtype)
    g_in = Gc.to(work) * gain if gain != 1.0 else Gc.to(work)
    gm = mlp_chunk_vjp(c, g_in)
    return gm.to(Gc.dtype), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_mlp_bmm_step(
    c: MLPChunk,
    M: torch.Tensor,
    Gc: torch.Tensor,
    gain: float,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(Gc.dtype)
    g_in = Gc.to(work) * gain if gain != 1.0 else Gc.to(work)
    gm = mlp_bmm_vjp(c, M, g_in)
    return gm.to(Gc.dtype), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_moe_step(
    m: Layer,
    Gb: torch.Tensor,
    gain: float,
    rw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(Gb.dtype)
    g_in = Gb.to(work) * gain if gain != 1.0 else Gb.to(work)
    gm = moe_vjp_layer(m, g_in)
    return gm.to(Gb.dtype), (gm * rw[None, :, None]).sum(dim=1)


def _r_bar_mix_step(
    m: Layer,
    G: torch.Tensor,
    gain: float,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    work = promote_work_dtype(G.dtype)
    g_in = G.to(work) * gain if gain != 1.0 else G.to(work)
    ga = mix_vjp(m, g_in, fp8_w, seed)
    return ga.to(G.dtype), (ga * rw[None, :, None]).sum(dim=1)


def _r_bar_dn_step(
    m: Layer,
    G: torch.Tensor,
    gain: float,
    rw: torch.Tensor,
    fp8_w: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    seed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _r_bar_mix_step(m, G, gain, rw, fp8_w, seed)


def _s_lens_bar(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    source_rows: torch.Tensor | None,
    target_rows: torch.Tensor | None,
    source: int,
    consume: bool,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
) -> None:
    """BAR S-lens sweep carrying the cell bank through ``attn_router``, mixer, ``mlp_router``, MLP, and ``readout_router``."""
    if source != 0:
        raise ValueError("BAR S-lens requires source=0")
    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    L = len(maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    rw, w_doc = _row_weights(N, target_rows, acc.doc_weighting, dev, work)
    src = None if source_rows is None else source_rows.detach().to(device=dev, dtype=work)[None, :, None]
    blocks = _blocks(k, dim_batch, N)

    X0 = (
        _seed(k, N, d, 0, dev, tdt)
        if basis is None
        else basis.detach().to(device=dev, dtype=tdt)[:, None].expand(k, N, d).contiguous()
    )
    if src is not None:
        X0.mul_(src.to(tdt))

    bank: list[torch.Tensor] = [X0]
    partial: torch.Tensor | None = None
    buf = torch.empty(k, N, d, device=dev, dtype=tdt)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None
    r_jvp = _maybe_compile(_bar_router_jvp_step, dev, compile_steps)
    r_jvp_sum = _maybe_compile(_bar_router_jvp_sum_step, dev, compile_steps)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    mix_at_open = _maybe_compile(_s_bar_mix_open, dev, compile_steps)
    mix_at_add = _maybe_compile(_s_bar_mix_add, dev, compile_steps)
    mix_dn_open = _maybe_compile(_s_bar_dn_open, dev, compile_steps)
    mix_dn_add = _maybe_compile(_s_bar_dn_add, dev, compile_steps)
    mlp_add = _maybe_compile(_s_bar_mlp_bmm_add if fp8 else _s_bar_mlp_add, dev, compile_steps)
    moe_add = _maybe_compile(_s_bar_moe_add, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None
    doc_out = _stage_doc_out(acc, kinds, half)

    for layer in range(L):
        m = maps[layer]
        assert m is not None
        _res_resident(model_or_spec, layer)
        if layer + 1 < L:
            _res_prefetch(model_or_spec, layer + 1)
        if layer == 0:
            x_attn = bank[0]
        else:
            attn_srcs = bank if (m.opens or partial is None) else [*bank, partial]
            want_out = "out" in kinds
            est = torch.empty(k, d, device=dev, dtype=work) if want_out else None
            if m.r_attn is None:
                top_src = attn_srcs[-1]
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    buf[sl] = top_src[sl]
                    if est is not None:
                        est[sl] = r_red(top_src[sl], rw)
            else:
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    if est is not None:
                        buf[sl], est[sl] = r_jvp_sum(m.r_attn, rw, *(t[sl] for t in attn_srcs))
                    else:
                        buf[sl] = r_jvp(m.r_attn, *(t[sl] for t in attn_srcs))
            if est is not None:
                doc_out["out"][layer - 1].add_(est.mT.to(device="cpu", dtype=doc_out["out"].dtype))
            x_attn = buf

        if m.mix is not None:
            mix8 = quantize_mix_fp8(m, seed, vjp=False) if (fp8 and seed is not None) else None
            is_dn = isinstance(m.mix, DeltaNet)
            if m.opens or partial is None:
                partial = torch.empty(k, N, d, device=dev, dtype=tdt)
                mix_fn = mix_dn_open if is_dn else mix_at_open
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    partial[sl] = (
                        mix_fn(m, x_attn[sl], m.attn_gain, mix8, seed)
                        if fp8
                        else mix_fn(m, x_attn[sl], m.attn_gain)
                    )
            else:
                mix_fn = mix_dn_add if is_dn else mix_at_add
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    partial[sl] = (
                        mix_fn(m, x_attn[sl], partial[sl], m.attn_gain, mix8, seed)
                        if fp8
                        else mix_fn(m, x_attn[sl], partial[sl], m.attn_gain)
                    )
        elif m.opens or partial is None:
            partial = torch.zeros(k, N, d, device=dev, dtype=tdt)

        mlp_srcs = [*bank, partial]
        want_mid = "mid" in kinds
        est_mid = torch.empty(k, d, device=dev, dtype=work) if want_mid else None
        if m.r_mlp is None:
            top_mlp = mlp_srcs[-1]
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                buf[sl] = top_mlp[sl]
                if est_mid is not None:
                    est_mid[sl] = r_red(top_mlp[sl], rw)
        else:
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                if est_mid is not None:
                    buf[sl], est_mid[sl] = r_jvp_sum(m.r_mlp, rw, *(t[sl] for t in mlp_srcs))
                else:
                    buf[sl] = r_jvp(m.r_mlp, *(t[sl] for t in mlp_srcs))
        if est_mid is not None:
            doc_out["mid"][layer].add_(est_mid.mT.to(device="cpu", dtype=doc_out["mid"].dtype))

        if isinstance(m.mlp, DenseMLP):
            cached_m = None if m_cache is None else m_cache.pop(layer, None)
            chunk = _mlp_chunk(d, fp8, dev)
            if fp8 and cached_m is None and seed is not None:
                wd8: tuple[torch.Tensor, torch.Tensor] | None = cuda_kernels.sr_fp8(
                    m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd)
                )
                w_max: tuple[torch.Tensor, torch.Tensor | None] | None = (
                    _fp8_rmax(m.mlp.wg),
                    None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu),
                )
            else:
                wd8 = None
                w_max = None
            for ci, r0 in enumerate(range(0, N, chunk)):
                if cancel_check is not None:
                    cancel_check()
                r1 = min(r0 + chunk, N)
                sub = slice_mlp(m, r0, r1)
                if fp8 and seed is not None:
                    if cached_m is not None:
                        assert dequant is not None
                        M8, sM = cached_m[ci]
                        M = dequant(M8, sM, m.mlp.wd.dtype)
                    else:
                        assert wd8 is not None
                        M = contract_chunk_fp8(sub, seed, wd8, w_max)
                    partial[:, r0:r1, :] = mlp_add(sub, M, buf[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain)
                else:
                    partial[:, r0:r1, :] = mlp_add(sub, buf[:, r0:r1, :], partial[:, r0:r1, :], m.mlp_gain)
        elif isinstance(m.mlp, MoE):
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                partial[sl] = moe_add(m, buf[sl], partial[sl], m.mlp_gain)

        if m.closes:
            bank.append(partial)
            partial = None
        if consume and layer < L - 1:
            maps[layer] = None

    if "out" in kinds:
        last_m = maps[-1]
        assert last_m is not None
        final_srcs = bank if partial is None else [*bank, partial]
        est_f = torch.empty(k, d, device=dev, dtype=work)
        if last_m.r_readout is None:
            top_f = final_srcs[-1]
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                est_f[sl] = r_red(top_f[sl], rw)
        else:
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                _, est_f[sl] = r_jvp_sum(last_m.r_readout, rw, *(t[sl] for t in final_srcs))
        doc_out["out"][L - 1].add_(est_f.mT.to(device="cpu", dtype=doc_out["out"].dtype))

    if consume:
        maps[-1] = None
    del bank, partial, buf, X0
    _check_doc_mps_zeros(
        doc_out,
        dev,
        dim_batch=dim_batch,
        expect_nonzero=(w_doc > 0.0 and source_rows is None),
    )
    _commit_doc_out(acc, doc_out, half, w_doc)


def _r_lens_bar(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    seed_rows: torch.Tensor | None,
    read_rows: torch.Tensor | None,
    consume: bool,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
) -> None:
    """BAR R-lens sweep recording ``out``, ``mid``, ``attn``, and ``in``."""
    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    L = len(maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    rw, w_doc = _row_weights(N, read_rows, acc.doc_weighting, dev, work)
    seeds = None if seed_rows is None else seed_rows.detach().to(device=dev, dtype=work)[None, :, None]
    blocks = _blocks(k, dim_batch, N)

    G_top = (
        _seed(k, N, d, 0, dev, tdt)
        if basis is None
        else basis.detach().to(device=dev, dtype=tdt)[:, None].expand(k, N, d).contiguous()
    )
    if seeds is not None:
        G_top.mul_(seeds.to(tdt))

    last_m = maps[-1]
    assert last_m is not None
    r_ro = last_m.r_readout
    if r_ro is not None:
        n_final = int(r_ro.w.shape[1])
    else:
        n_closed = sum(1 for m in maps if m is not None and m.closes)
        n_final = (1 + n_closed) if last_m.closes else (2 + n_closed)

    d_final = [torch.zeros(k, N, d, device=dev, dtype=tdt) for _ in range(max(0, n_final - 1))]
    r_vjp = _maybe_compile(_bar_router_vjp_step, dev, compile_steps)
    r_red = _maybe_compile(_bar_reduce_rows, dev, compile_steps)
    if r_ro is None:
        if d_final:
            d_final[-1].copy_(G_top)
    else:
        for start, b in blocks:
            if cancel_check is not None:
                cancel_check()
            sl = slice(start, start + b)
            r_vjp(r_ro, G_top[sl], *(t[sl] for t in d_final))
    del G_top

    if last_m.closes:
        d_bank: list[torch.Tensor] = d_final
        d_partial: torch.Tensor | None = None
    else:
        d_bank = d_final[:-1]
        d_partial = d_final[-1] if d_final else None

    seed = _fp8_seed(model_or_spec, dev) if fp8 else None
    mlp_step = _maybe_compile(_r_bar_mlp_bmm_step if fp8 else _r_bar_mlp_step, dev, compile_steps)
    moe_step = _maybe_compile(_r_bar_moe_step, dev, compile_steps)
    mix_at = _maybe_compile(_r_bar_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_r_bar_dn_step, dev, compile_steps)
    buf = torch.empty(k, N, d, device=dev, dtype=tdt)
    doc_out = _stage_doc_out(acc, kinds, half)
    skip_zero_mid: set[int] = set()
    skip_zero_in: set[int] = set()

    for layer in range(L - 1, -1, -1):
        m = maps[layer]
        assert m is not None
        _res_resident(model_or_spec, layer)
        if layer > 0:
            _res_prefetch(model_or_spec, layer - 1)
        if m.closes:
            d_partial = d_bank.pop()
        assert d_partial is not None

        if "out" in kinds and layer < int(doc_out["out"].shape[0]):
            est_o = torch.empty(k, d, device=dev, dtype=work)
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                est_o[sl] = r_red(d_partial[sl], rw)
            doc_out["out"][layer].add_(est_o.to(device="cpu", dtype=doc_out["out"].dtype))

        m_chunks: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        mid_acc = torch.zeros(k, d, device=dev, dtype=work) if "mid" in kinds else None
        if isinstance(m.mlp, DenseMLP):
            cache_this = (m_cache is not None) and fp8 and _can_cache_m(dev, N * d * d)
            if cache_this:
                m_chunks = []
            chunk = _mlp_chunk(d, fp8, dev)
            wd8 = (
                cuda_kernels.sr_fp8(m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd))
                if (fp8 and seed is not None)
                else None
            )
            w_max = (
                (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
                if fp8
                else None
            )
            for r0 in range(0, N, chunk):
                if cancel_check is not None:
                    cancel_check()
                r1 = min(r0 + chunk, N)
                sub = slice_mlp(m, r0, r1)
                if fp8 and seed is not None and wd8 is not None:
                    M = contract_chunk_fp8(sub, seed, wd8, w_max)
                    if m_chunks is not None:
                        m_chunks.append(cuda_kernels.sr_fp8(M, seed))
                    gm, est = mlp_step(sub, M, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                else:
                    gm, est = mlp_step(sub, d_partial[:, r0:r1, :], m.mlp_gain, rw[r0:r1])
                buf[:, r0:r1, :] = gm
                if mid_acc is not None:
                    mid_acc.add_(est)
        elif isinstance(m.mlp, MoE):
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                gm, est = moe_step(m, d_partial[sl], m.mlp_gain, rw)
                buf[sl] = gm
                if mid_acc is not None:
                    mid_acc[sl] = est
        else:
            skip_zero_mid.add(layer)

        if mid_acc is not None:
            doc_out["mid"][layer].add_(mid_acc.to(device="cpu", dtype=doc_out["mid"].dtype))

        if m.mlp is not None:
            mlp_dst = [*d_bank, d_partial]
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                if m.r_mlp is None:
                    _bar_passthru_vjp(buf[sl], mlp_dst, sl)
                else:
                    r_vjp(m.r_mlp, buf[sl], *(t[sl] for t in mlp_dst))

        if "attn" in kinds:
            est_a = torch.empty(k, d, device=dev, dtype=work)
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                est_a[sl] = r_red(d_partial[sl], rw)
            doc_out["attn"][layer].add_(est_a.to(device="cpu", dtype=doc_out["attn"].dtype))

        need_mix = ("in" in kinds) or (layer > 0)
        if need_mix and m.mix is not None:
            mix8 = quantize_mix_fp8(m, seed, vjp=True) if (fp8 and seed is not None) else None
            mix_fn = mix_dn if isinstance(m.mix, DeltaNet) else mix_at
            in_acc = torch.empty(k, d, device=dev, dtype=work) if "in" in kinds else None
            attn_dst = d_bank if m.opens else [*d_bank, d_partial]
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                ga, est_in = (
                    mix_fn(m, d_partial[sl], m.attn_gain, rw, mix8, seed)
                    if fp8
                    else mix_fn(m, d_partial[sl], m.attn_gain, rw)
                )
                if in_acc is not None:
                    in_acc[sl] = est_in
                if layer > 0 and attn_dst:
                    if m.r_attn is None:
                        _bar_passthru_vjp(ga, attn_dst, sl)
                    else:
                        r_vjp(m.r_attn, ga, *(t[sl] for t in attn_dst))
            if in_acc is not None:
                doc_out["in"][layer].add_(in_acc.to(device="cpu", dtype=doc_out["in"].dtype))
        elif m.mix is None and "in" in kinds:
            skip_zero_in.add(layer)

        if m.opens:
            d_partial = None
        if m_chunks is not None and m_cache is not None:
            m_cache[layer] = m_chunks
        if consume:
            maps[layer] = None

    del d_bank, d_partial, buf
    skip_zero_map: dict[str, set[int]] = {}
    if skip_zero_mid:
        skip_zero_map["mid"] = skip_zero_mid
    if skip_zero_in:
        skip_zero_map["in"] = skip_zero_in
    _check_doc_mps_zeros(
        doc_out,
        dev,
        dim_batch=dim_batch,
        expect_nonzero=(w_doc > 0.0 and seed_rows is None),
        skip_zero_layers=skip_zero_map or None,
    )
    _commit_doc_out(acc, doc_out, half, w_doc)


# ---------------------------------------------------------------------------
# Document-level S-lens, R-lens, input_reads_doc, and fused joint_doc sweeps
# ---------------------------------------------------------------------------

def _s_lens_sweep(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    source_rows: torch.Tensor | None,
    target_rows: torch.Tensor | None,
    source: int,
    consume: bool,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
) -> None:
    if _is_bar_maps(maps):
        _s_lens_bar(
            model_or_spec,
            maps,
            acc,
            half,
            dim_batch=dim_batch,
            basis=basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            consume=consume,
            m_cache=m_cache,
            fp8=fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
        )
        return

    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    rw, w_doc = _row_weights(N, target_rows, acc.doc_weighting, dev, work)
    src = None if source_rows is None else source_rows.detach().to(device=dev, dtype=work)[None, :, None]
    blocks = _blocks(k, dim_batch, N)
    doc_out = _stage_doc_out(acc, kinds, half)

    if not _contracts(active_maps, k, d):
        if _has_offload(model_or_spec):
            raise ValueError("An offloaded stack requires the layer-major sweep (all d directions)")
        step = _maybe_compile(_s_full_step, dev, compile_steps)
        for start, b in blocks:
            if cancel_check is not None:
                cancel_check()
            x = (
                _seed(b, N, d, start, dev, work)
                if basis is None
                else basis[start : start + b].detach().to(device=dev, dtype=work)[:, None].expand(b, N, d).contiguous()
            )
            if src is not None:
                x = x * src
            for layer, m in enumerate(maps):
                if layer < source:
                    continue
                assert m is not None
                x, est_mid, est_out = step(m, x, rw)
                for kind, est in (("mid", est_mid), ("out", est_out)):
                    if kind in kinds:
                        s_dst = doc_out[kind]
                        s_dst[layer, :, start : start + b].add_(est.mT.to(device="cpu", dtype=s_dst.dtype))
        if consume:
            for i in range(len(maps)):
                maps[i] = None
        _check_doc_mps_zeros(
            doc_out,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and source_rows is None),
        )
        _commit_doc_out(acc, doc_out, half, w_doc)
        return

    X = (
        _seed(d, N, d, 0, dev, tdt)
        if basis is None
        else basis.detach().to(device=dev, dtype=tdt)[:, None].expand(d, N, d).contiguous()
    )
    if src is not None:
        X.mul_(src.to(tdt))
    par = torch.empty_like(X) if any(m is not None and m.parallel for m in maps) else None
    mix_at = _maybe_compile(_s_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_s_dn_step, dev, compile_steps)
    mix_at_par = _maybe_compile(_s_mix_par_step, dev, compile_steps)
    mix_dn_par = _maybe_compile(_s_dn_par_step, dev, compile_steps)
    mlp_step_fn = _maybe_compile(_s_mlp_bmm_step if fp8 else _s_mlp_step, dev, compile_steps)
    mlp_par_fn = _maybe_compile(_s_mlp_bmm_par_step if fp8 else _s_mlp_par_step, dev, compile_steps)
    dequant = _maybe_compile(_dequant_fp8, dev, compile_steps) if fp8 else None
    moe_step_fn = _maybe_compile(_s_moe_step, dev, compile_steps)
    moe_par_fn = _maybe_compile(_s_moe_par_step, dev, compile_steps)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None

    for layer in range(len(maps)):
        if layer < source:
            continue
        m = maps[layer]
        assert m is not None
        _res_resident(model_or_spec, layer)
        if layer + 1 < len(maps):
            _res_prefetch(model_or_spec, layer + 1)
        is_moe = isinstance(m.mlp, MoE)
        cached_m = None if m_cache is None else m_cache.pop(layer, None)
        if not is_moe:
            assert isinstance(m.mlp, DenseMLP)
            chunk = _mlp_chunk(d, fp8, dev)
            if fp8 and cached_m is None and seed is not None:
                wd8: tuple[torch.Tensor, torch.Tensor] | None = cuda_kernels.sr_fp8(
                    m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd)
                )
                w_max: tuple[torch.Tensor, torch.Tensor | None] | None = (
                    _fp8_rmax(m.mlp.wg),
                    None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu),
                )
            else:
                wd8 = None
                w_max = None
        else:
            chunk = 0
            wd8 = None
            w_max = None

        mix8 = quantize_mix_fp8(m, seed, vjp=False) if (fp8 and seed is not None) else None
        is_dn = isinstance(m.mix, DeltaNet)
        mix_step_fn = mix_dn if is_dn else mix_at
        mix_par_fn = mix_dn_par if is_dn else mix_at_par

        if m.parallel:
            assert par is not None
            if "mid" in kinds:
                mid_acc = torch.empty(d, d, device=dev, dtype=work)
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    mid_acc[sl] = (X[sl].to(work) * rw[None, :, None]).sum(dim=1)
                doc_out["mid"][layer].add_(mid_acc.mT.to(device="cpu", dtype=doc_out["mid"].dtype))
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                par[sl] = mix_par_fn(m, X[sl], mix8, seed) if fp8 else mix_par_fn(m, X[sl])
            out_acc = torch.zeros(d, d, device=dev, dtype=work) if "out" in kinds else None
            if is_moe:
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    X[sl], est = moe_par_fn(m, X[sl], par[sl], rw)
                    if out_acc is not None:
                        out_acc[sl] = est
            else:
                assert isinstance(m.mlp, DenseMLP)
                for ci, r0 in enumerate(range(0, N, chunk)):
                    if cancel_check is not None:
                        cancel_check()
                    r1 = min(r0 + chunk, N)
                    sub = slice_mlp(m, r0, r1)
                    if fp8 and seed is not None:
                        if cached_m is not None:
                            assert dequant is not None
                            M8, sM = cached_m[ci]
                            M = dequant(M8, sM, m.mlp.wd.dtype)
                        else:
                            assert wd8 is not None
                            M = contract_chunk_fp8(sub, seed, wd8, w_max)
                        out_c, est = mlp_par_fn(sub, M, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    else:
                        out_c, est = mlp_par_fn(sub, X[:, r0:r1, :], par[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    X[:, r0:r1, :] = out_c
                    if out_acc is not None:
                        out_acc.add_(est)
            if out_acc is not None:
                doc_out["out"][layer].add_(out_acc.mT.to(device="cpu", dtype=doc_out["out"].dtype))
        else:
            mid_acc = torch.empty(d, d, device=dev, dtype=work) if "mid" in kinds else None
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                X[sl], est_mid = mix_step_fn(m, X[sl], rw, mix8, seed) if fp8 else mix_step_fn(m, X[sl], rw)
                if mid_acc is not None:
                    mid_acc[sl] = est_mid
            if mid_acc is not None:
                doc_out["mid"][layer].add_(mid_acc.mT.to(device="cpu", dtype=doc_out["mid"].dtype))
            out_acc = torch.zeros(d, d, device=dev, dtype=work) if "out" in kinds else None
            if is_moe:
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    X[sl], est = moe_step_fn(m, X[sl], rw)
                    if out_acc is not None:
                        out_acc[sl] = est
            else:
                assert isinstance(m.mlp, DenseMLP)
                for ci, r0 in enumerate(range(0, N, chunk)):
                    if cancel_check is not None:
                        cancel_check()
                    r1 = min(r0 + chunk, N)
                    sub = slice_mlp(m, r0, r1)
                    if fp8 and seed is not None:
                        if cached_m is not None:
                            assert dequant is not None
                            M8, sM = cached_m[ci]
                            M = dequant(M8, sM, m.mlp.wd.dtype)
                        else:
                            assert wd8 is not None
                            M = contract_chunk_fp8(sub, seed, wd8, w_max)
                        out_c, est = mlp_step_fn(sub, M, X[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    else:
                        out_c, est = mlp_step_fn(sub, X[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    X[:, r0:r1, :] = out_c
                    if out_acc is not None:
                        out_acc.add_(est)
            if out_acc is not None:
                doc_out["out"][layer].add_(out_acc.mT.to(device="cpu", dtype=doc_out["out"].dtype))
        if consume:
            maps[layer] = None

    del X, par
    _check_doc_mps_zeros(
        doc_out,
        dev,
        dim_batch=dim_batch,
        expect_nonzero=(w_doc > 0.0 and source_rows is None),
    )
    _commit_doc_out(acc, doc_out, half, w_doc)


def _r_lens_sweep(
    model_or_spec: StackSpec | nn.Module,
    maps: list[Layer | None],
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int,
    basis: torch.Tensor | None,
    seed_rows: torch.Tensor | None,
    read_rows: torch.Tensor | None,
    consume: bool,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None,
    fp8: bool,
    compile_steps: bool,
    cancel_check: Callable[[], None] | None,
) -> None:
    if _is_bar_maps(maps):
        _r_lens_bar(
            model_or_spec,
            maps,
            acc,
            half,
            dim_batch=dim_batch,
            basis=basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            consume=consume,
            m_cache=m_cache,
            fp8=fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
        )
        return

    active_maps = [m for m in maps if m is not None]
    N, d, dev = rows(active_maps)
    kinds = {t for t, _ in acc.sums}
    k = d if basis is None else int(basis.shape[0])
    last = 0 if ("mid" in kinds or "in" in kinds) else 1
    tdt = _tangent_dtype(active_maps)
    work = promote_work_dtype(tdt)
    rw, w_doc = _row_weights(N, read_rows, acc.doc_weighting, dev, work)
    seeds = None if seed_rows is None else seed_rows.detach().to(device=dev, dtype=work)[None, :, None]
    blocks = _blocks(k, dim_batch, N)
    order = list(range(len(maps) - 1, last - 1, -1))
    doc_out = _stage_doc_out(acc, kinds, half)

    if not _contracts(active_maps, k, d):
        if _has_offload(model_or_spec):
            raise ValueError("An offloaded stack requires the layer-major sweep (all d directions)")
        vjp_fn = _maybe_compile(vjp, dev, compile_steps)
        for start, b in blocks:
            if cancel_check is not None:
                cancel_check()
            g = (
                _seed(b, N, d, start, dev, work)
                if basis is None
                else basis[start : start + b].detach().to(device=dev, dtype=work)[:, None].expand(b, N, d).contiguous()
            )
            if seeds is not None:
                g = g * seeds
            for layer in order:
                m = maps[layer]
                assert m is not None
                g, mid, est = vjp_fn(m, g, None, rw)
                if "mid" in kinds:
                    s_dst = doc_out["mid"]
                    s_dst[layer, start : start + b].add_(mid.to(device="cpu", dtype=s_dst.dtype))
                if "in" in kinds:
                    s_dst = doc_out["in"]
                    s_dst[layer, start : start + b].add_(est.to(device="cpu", dtype=s_dst.dtype))
                if layer > 0 and "out" in kinds:
                    s_dst = doc_out["out"]
                    s_dst[layer - 1, start : start + b].add_(est.to(device="cpu", dtype=s_dst.dtype))
        if consume:
            for layer in order:
                maps[layer] = None
        _check_doc_mps_zeros(
            doc_out,
            dev,
            dim_batch=dim_batch,
            expect_nonzero=(w_doc > 0.0 and seed_rows is None),
        )
        _commit_doc_out(acc, doc_out, half, w_doc)
        return

    G = (
        _seed(d, N, d, 0, dev, tdt)
        if basis is None
        else basis.detach().to(device=dev, dtype=tdt)[:, None].expand(d, N, d).contiguous()
    )
    if seeds is not None:
        G.mul_(seeds.to(tdt))
    par = torch.empty_like(G) if any(m is not None and m.parallel for m in maps) else None
    mlp_step_fn = _maybe_compile(_r_mlp_bmm_step if fp8 else _r_mlp_step, dev, compile_steps)
    mlp_par_fn = _maybe_compile(_r_mlp_bmm_par_step if fp8 else _r_mlp_par_step, dev, compile_steps)
    moe_step_fn = _maybe_compile(_r_moe_step, dev, compile_steps)
    moe_par_fn = _maybe_compile(_r_moe_par_step, dev, compile_steps)
    mix_at = _maybe_compile(_r_mix_step, dev, compile_steps)
    mix_dn = _maybe_compile(_r_dn_step, dev, compile_steps)
    mix_at_par = _maybe_compile(_r_mix_par_step, dev, compile_steps)
    mix_dn_par = _maybe_compile(_r_dn_par_step, dev, compile_steps)
    seed = _fp8_seed(model_or_spec, dev) if fp8 else None

    for idx, layer in enumerate(order):
        _res_resident(model_or_spec, layer)
        if idx + 1 < len(order):
            _res_prefetch(model_or_spec, order[idx + 1])
        m = maps[layer]
        assert m is not None
        is_moe = isinstance(m.mlp, MoE)
        cache_this = (m_cache is not None) and fp8 and (not is_moe) and _can_cache_m(dev, N * d * d)
        m_chunks: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if cache_this else None
        if not is_moe:
            assert isinstance(m.mlp, DenseMLP)
            chunk = _mlp_chunk(d, fp8, dev)
            wd8 = (
                cuda_kernels.sr_fp8(m.mlp.wd, seed, scale=_fp8_scale(m.mlp.wd))
                if (fp8 and seed is not None)
                else None
            )
            w_max = (
                (_fp8_rmax(m.mlp.wg), None if m.mlp.wu is None else _fp8_rmax(m.mlp.wu))
                if fp8
                else None
            )
        else:
            chunk = 0
            wd8 = None
            w_max = None

        need_mix = m.parallel or layer > 0 or ("in" in kinds)
        mix8 = quantize_mix_fp8(m, seed, vjp=True) if (fp8 and seed is not None and need_mix) else None
        is_dn = isinstance(m.mix, DeltaNet)
        mix_step_fn = mix_dn if is_dn else mix_at
        mix_par_fn = mix_dn_par if is_dn else mix_at_par

        if m.parallel:
            assert par is not None
            if m.s is not None:
                G = (G.to(work) * m.s).to(tdt)
            if is_moe:
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    par[sl] = moe_par_fn(m, G[sl])
            else:
                for r0 in range(0, N, chunk):
                    if cancel_check is not None:
                        cancel_check()
                    r1 = min(r0 + chunk, N)
                    sub = slice_mlp(m, r0, r1)
                    if fp8 and seed is not None and wd8 is not None:
                        M = contract_chunk_fp8(sub, seed, wd8, w_max)
                        if m_chunks is not None:
                            m_chunks.append(cuda_kernels.sr_fp8(M, seed))
                        par[:, r0:r1, :] = mlp_par_fn(sub, M, G[:, r0:r1, :], m.mlp_gain)
                    else:
                        par[:, r0:r1, :] = mlp_par_fn(sub, G[:, r0:r1, :], m.mlp_gain)
            need_est = ("mid" in kinds) or ("in" in kinds) or (layer > 0 and "out" in kinds)
            est_acc = torch.empty(d, d, device=dev, dtype=work) if need_est else None
            for start, b in blocks:
                if cancel_check is not None:
                    cancel_check()
                sl = slice(start, start + b)
                G[sl], est = (
                    mix_par_fn(m, G[sl], par[sl], rw, mix8, seed)
                    if fp8
                    else mix_par_fn(m, G[sl], par[sl], rw)
                )
                if est_acc is not None:
                    est_acc[sl] = est
            if est_acc is not None:
                est_cpu = est_acc.to(device="cpu")
                if "mid" in kinds:
                    doc_out["mid"][layer].add_(est_cpu.to(dtype=doc_out["mid"].dtype))
                if "in" in kinds:
                    doc_out["in"][layer].add_(est_cpu.to(dtype=doc_out["in"].dtype))
                if layer > 0 and "out" in kinds:
                    doc_out["out"][layer - 1].add_(est_cpu.to(dtype=doc_out["out"].dtype))
        else:
            mid_acc = torch.zeros(d, d, device=dev, dtype=work) if "mid" in kinds else None
            if is_moe:
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    G[sl], est = moe_step_fn(m, G[sl], rw)
                    if mid_acc is not None:
                        mid_acc[sl] = est
            else:
                for r0 in range(0, N, chunk):
                    if cancel_check is not None:
                        cancel_check()
                    r1 = min(r0 + chunk, N)
                    sub = slice_mlp(m, r0, r1)
                    if fp8 and seed is not None and wd8 is not None:
                        M = contract_chunk_fp8(sub, seed, wd8, w_max)
                        if m_chunks is not None:
                            m_chunks.append(cuda_kernels.sr_fp8(M, seed))
                        g_c, est = mlp_step_fn(sub, M, G[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    else:
                        g_c, est = mlp_step_fn(sub, G[:, r0:r1, :], rw[r0:r1], m.mlp_gain)
                    G[:, r0:r1, :] = g_c
                    if mid_acc is not None:
                        mid_acc.add_(est)
            if mid_acc is not None:
                doc_out["mid"][layer].add_(mid_acc.to(device="cpu", dtype=doc_out["mid"].dtype))

            if layer > 0 or ("in" in kinds):
                need_in_est = ("in" in kinds) or (layer > 0 and "out" in kinds)
                out_acc = torch.empty(d, d, device=dev, dtype=work) if need_in_est else None
                for start, b in blocks:
                    if cancel_check is not None:
                        cancel_check()
                    sl = slice(start, start + b)
                    G[sl], est = mix_step_fn(m, G[sl], rw, mix8, seed) if fp8 else mix_step_fn(m, G[sl], rw)
                    if out_acc is not None:
                        out_acc[sl] = est
                if out_acc is not None:
                    out_cpu = out_acc.to(device="cpu")
                    if "in" in kinds:
                        doc_out["in"][layer].add_(out_cpu.to(dtype=doc_out["in"].dtype))
                    if layer > 0 and "out" in kinds:
                        doc_out["out"][layer - 1].add_(out_cpu.to(dtype=doc_out["out"].dtype))

        if m_chunks is not None and m_cache is not None:
            m_cache[layer] = m_chunks
        if consume:
            maps[layer] = None

    del G, par
    _check_doc_mps_zeros(
        doc_out,
        dev,
        dim_batch=dim_batch,
        expect_nonzero=(w_doc > 0.0 and seed_rows is None),
    )
    _commit_doc_out(acc, doc_out, half, w_doc)


def _run_with_retry(
    fn: Callable[[int, bool], None],
    dim_batch: int,
    compile_steps: bool,
    device: torch.device,
    *,
    on_retry: Callable[[], None] | None = None,
) -> None:
    """Run a sweep function with adaptive ``dim_batch`` halving on OOM / MPS zero-rows and eager fallback."""
    batch = max(1, int(dim_batch))
    compiled = bool(compile_steps)
    while True:
        try:
            fn(batch, compiled)
            return
        except RuntimeError as exc:
            if on_retry is not None:
                on_retry()
            if compiled and not _is_oom(exc):
                log.warning("rslens: compiled transport step failed (%s); retrying eagerly", exc)
                compiled = False
                continue
            if not _is_oom(exc) or batch <= 1:
                raise
            batch = max(1, batch // 2)
            _empty_device_cache(device)
            log.warning("rslens: OOM/zero-row retry at dim_batch=%d", batch)


@torch.no_grad()
def s_lens_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int = DIM_BATCH,
    basis: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    target_rows: torch.Tensor | None = None,
    source: int = 0,
    maps: list[Layer] | None = None,
    consume: bool = True,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Add one document's S-lens estimate into ``acc`` (targets ``mid`` and/or ``out``)."""
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)

    def _build_maps() -> list[Layer | None]:
        return cast(
            list[Layer | None],
            linearize(
                target,
                inputs,
                embeds=embeds,
                block=block,
                skip_first=eff_skip,
                drop_last=drop_last,
                rules=rules,
                inject_resid=inject_resid,
                fp8=use_fp8,
            ),
        )

    cur_maps: list[Layer | None] = (
        _build_maps()
        if maps is None
        else (cast(list[Layer | None], maps) if consume else list(maps))
    )
    active0 = [m for m in cur_maps if m is not None]
    _, d, dev = rows(active0)
    del active0
    init_compile = _should_compile(compile_steps, dev, d)

    def _on_retry() -> None:
        nonlocal cur_maps
        if m_cache is not None:
            m_cache.clear()
        if any(m is None for m in cur_maps):
            cur_maps = _build_maps()

    def _call(b: int, comp: bool) -> None:
        _s_lens_sweep(
            target,
            cur_maps,
            acc,
            half,
            dim_batch=b,
            basis=basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            consume=consume,
            m_cache=m_cache,
            fp8=use_fp8,
            compile_steps=comp,
            cancel_check=cancel_check,
        )
        if consume and maps is not None:
            maps.clear()

    _run_with_retry(_call, dim_batch, init_compile, dev, on_retry=_on_retry)


@torch.no_grad()
def r_lens_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    acc: Accumulator,
    half: int,
    *,
    dim_batch: int = DIM_BATCH,
    basis: torch.Tensor | None = None,
    seed_rows: torch.Tensor | None = None,
    read_rows: torch.Tensor | None = None,
    maps: list[Layer] | None = None,
    consume: bool = True,
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Add one document's R-lens estimate into ``acc`` (targets ``out``, ``mid``, ``in``, and BAR ``attn``)."""
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    n_maps_expected = None if maps is None else len(maps)
    retry_max_layer = (
        None if (n_maps_expected is None or n_maps_expected <= 0) else n_maps_expected - 1
    )

    def _build_maps() -> list[Layer | None]:
        return cast(
            list[Layer | None],
            linearize(
                target,
                inputs,
                embeds=embeds,
                block=block,
                skip_first=eff_skip,
                drop_last=drop_last,
                rules=rules,
                inject_resid=inject_resid,
                fp8=use_fp8,
                max_layer=retry_max_layer,
            ),
        )

    cur_maps: list[Layer | None] = (
        _build_maps()
        if maps is None
        else (cast(list[Layer | None], maps) if consume else list(maps))
    )
    active0 = [m for m in cur_maps if m is not None]
    _, d, dev = rows(active0)
    del active0
    init_compile = _should_compile(compile_steps, dev, d)

    def _on_retry() -> None:
        nonlocal cur_maps
        if m_cache is not None:
            m_cache.clear()
        if any(m is None for m in cur_maps):
            cur_maps = _build_maps()

    def _call(b: int, comp: bool) -> None:
        _r_lens_sweep(
            target,
            cur_maps,
            acc,
            half,
            dim_batch=b,
            basis=basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            consume=consume,
            m_cache=m_cache,
            fp8=use_fp8,
            compile_steps=comp,
            cancel_check=cancel_check,
        )
        if consume and maps is not None:
            maps.clear()

    _run_with_retry(_call, dim_batch, init_compile, dev, on_retry=_on_retry)


@torch.no_grad()
def input_reads_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    covectors: torch.Tensor,
    layers: Sequence[int],
    *,
    seed_rows: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
) -> torch.Tensor:
    """One document's S-lens reads of chosen covectors without fitting a full S-lens.

    Row ``i`` is ``c_i @ K_{L_i}`` (``[b, d]``, matching the S-lens ``mid`` target), for covector
    ``covectors[i]`` on the MLP input of layer ``layers[i]``. Pulls each covector down to the
    embeddings via the R-lens transpose in a single top-down pass.
    """
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    maps = linearize(
        target,
        inputs,
        embeds=embeds,
        block=block,
        skip_first=eff_skip,
        drop_last=drop_last,
        rules=rules,
        inject_resid=inject_resid,
        fp8=use_fp8,
    )
    if _is_bar_maps(maps):
        raise NotImplementedError("input_reads_doc does not support BAR models")
    N, d, dev = rows(maps)
    tdt = _tangent_dtype(maps)
    work = promote_work_dtype(tdt)
    c = covectors.detach().to(device=dev, dtype=work)
    if c.ndim != 2 or int(c.shape[1]) != d:
        raise ValueError(f"covectors must have shape [b, {d}], got {tuple(c.shape)}")
    layer_list = [int(l) for l in layers]
    if len(layer_list) != int(c.shape[0]):
        raise ValueError(f"layers length {len(layer_list)} != covectors rows {int(c.shape[0])}")
    if len(layer_list) == 0:
        return torch.empty(0, d, device=dev, dtype=work)
    max_layer = max(layer_list)
    if max_layer >= len(maps) or min(layer_list) < 0:
        raise ValueError(f"layer indices must lie in [0, {len(maps) - 1}], got {layer_list}")

    at = torch.as_tensor(layer_list, device=dev, dtype=torch.long)
    row_w = (
        torch.ones(N, device=dev, dtype=work)
        if seed_rows is None
        else seed_rows.detach().to(device=dev, dtype=work).reshape(N)
    )
    w_sum = row_w.sum()
    if float(w_sum.item()) <= 0.0:
        return torch.zeros(len(layer_list), d, device=dev, dtype=work)
    row_norm = row_w / w_sum

    vjp_fn = _maybe_compile(vjp, dev, _should_compile(compile_steps, dev, d))
    G = torch.zeros(len(layer_list), N, d, device=dev, dtype=work)
    for layer in range(max_layer, -1, -1):
        if cancel_check is not None:
            cancel_check()
        _res_resident(target, layer)
        seed_t = (c * (at == layer).to(work)[:, None])[:, None] * row_norm[None, :, None]
        G, _, _ = vjp_fn(maps[layer], G, seed_t)
    if source_rows is None:
        return G.sum(dim=1)
    src_m = source_rows.detach().to(device=dev, dtype=torch.bool).reshape(N)
    return G[:, src_m].sum(dim=1)


@torch.no_grad()
def joint_doc(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor,
    half: int,
    *,
    acc_r: Accumulator | None = None,
    acc_s: Accumulator | None = None,
    acc_cov: Sums | None = None,
    r_layers: int | None = None,
    dim_batch: int = DIM_BATCH,
    source: int = 0,
    s_basis: torch.Tensor | None = None,
    r_basis: torch.Tensor | None = None,
    source_rows: torch.Tensor | None = None,
    target_rows: torch.Tensor | None = None,
    seed_rows: torch.Tensor | None = None,
    read_rows: torch.Tensor | None = None,
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    rules: Rules = "relp",
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    embeds: torch.Tensor | None = None,
    block: torch.Tensor | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
    _rw_acc: _BARRouterWeightAcc | None = None,
) -> None:
    """Single-pass fused ``cov + R + S`` document sweep sharing one ``relp.linearize`` primal."""
    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)
    target = _resolve_target(model_or_spec)
    cb = None if acc_cov is None else acc_cov.cov_callback(half)
    maps = linearize(
        target,
        inputs,
        embeds=embeds,
        block=block,
        skip_first=eff_skip,
        drop_last=drop_last,
        rules=rules,
        inject_resid=inject_resid,
        cov_callback=cb,
        fp8=use_fp8,
    )
    if _rw_acc is not None:
        _rw_acc.record(maps)
    is_bar = _is_bar_maps(maps)
    m_cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] | None = (
        {} if (acc_r is not None and acc_s is not None and use_fp8) else None
    )
    if acc_r is not None:
        r_n = len(maps) if r_layers is None else int(r_layers)
        if is_bar and r_n != len(maps):
            raise ValueError(f"BAR R-lens requires full stack (r_layers={r_n} != {len(maps)})")
        if acc_s is None:
            del maps[r_n:]
            r_maps: list[Layer] = maps
        else:
            r_maps = list(maps[:r_n])
        r_lens_doc(
            target,
            inputs,
            acc_r,
            half,
            dim_batch=dim_batch,
            basis=r_basis,
            seed_rows=seed_rows,
            read_rows=read_rows,
            maps=r_maps,
            consume=(acc_s is None),
            m_cache=m_cache,
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            embeds=embeds,
            block=block,
            fp8=use_fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
        )
        del r_maps
    if acc_s is not None:
        if m_cache is not None and source > 0:
            for l in range(source):
                m_cache.pop(l, None)
        s_lens_doc(
            target,
            inputs,
            acc_s,
            half,
            dim_batch=dim_batch,
            basis=s_basis,
            source_rows=source_rows,
            target_rows=target_rows,
            source=source,
            maps=maps,
            consume=True,
            m_cache=m_cache,
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=inject_resid,
            embeds=embeds,
            block=block,
            fp8=use_fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
        )


# ---------------------------------------------------------------------------
# High-level fit_rs_lenses
# ---------------------------------------------------------------------------

def _haar_probes(k: int, d: int, seed: int, dtype: torch.dtype) -> torch.Tensor:
    """Haar-distributed orthonormal probe matrix ``P`` ``[k, d]`` (``P @ P.T == I_k``)."""
    g = torch.Generator().manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    signs = torch.where(torch.diagonal(r) >= 0.0, 1.0, -1.0)
    return (q * signs.unsqueeze(0)).T.to(dtype).contiguous()


def _extract_norm_gammas(
    spec: StackSpec,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
    """Extract ``(gamma_in [L+1, d], gamma_mid [L, d], final_norm_weight, final_norm_centred)``."""
    d = spec.d_model

    def _w(norm: NormSpec | None) -> torch.Tensor:
        if norm is None or norm.weight is None:
            return torch.ones(d, device=device, dtype=dtype)
        return norm.weight.detach().to(device=device, dtype=dtype)

    g_in = torch.stack([*(_w(b.n1) for b in spec.blocks), _w(spec.final_norm)], dim=0)
    g_mid = torch.stack([_w(b.n2) for b in spec.blocks], dim=0)
    fnw = None if (spec.final_norm is None or spec.final_norm.weight is None) else _w(spec.final_norm)
    fn_centred = bool(spec.final_norm is not None and spec.final_norm.centred)
    return g_in, g_mid, fnw, fn_centred


def _split_docs(
    inputs: torch.Tensor | Sequence[torch.Tensor],
    embeds: torch.Tensor | Sequence[torch.Tensor] | None,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None,
) -> list[tuple[torch.Tensor, torch.Tensor | None, Mapping[tuple[int, str], torch.Tensor] | None]]:
    """Normalize ``inputs`` (1D/2D/3D tensor or sequence of tensors) into per-document tuples."""
    if isinstance(inputs, torch.Tensor):
        if inputs.is_floating_point():
            if inputs.ndim == 2:
                return [(inputs, embeds if isinstance(embeds, torch.Tensor) else None, inject_resid)]
            if inputs.ndim == 3:
                B = int(inputs.shape[0])
                docs = []
                for b in range(B):
                    eb = (
                        embeds[b : b + 1]
                        if (isinstance(embeds, torch.Tensor) and embeds.ndim == 3 and embeds.shape[0] == B)
                        else (embeds if isinstance(embeds, torch.Tensor) else None)
                    )
                    inj_b = (
                        {
                            k: (v[b : b + 1] if (v.ndim == 3 and v.shape[0] == B) else v)
                            for k, v in inject_resid.items()
                        }
                        if inject_resid is not None
                        else None
                    )
                    docs.append((inputs[b : b + 1], eb, inj_b))
                return docs
            raise ValueError(f"Floating inputs must be 2D [T, d] or 3D [B, T, d], got shape {tuple(inputs.shape)}")
        if inputs.ndim == 1:
            return [(inputs, embeds if isinstance(embeds, torch.Tensor) else None, inject_resid)]
        if inputs.ndim == 2:
            B = int(inputs.shape[0])
            docs = []
            for b in range(B):
                eb = (
                    embeds[b : b + 1]
                    if (isinstance(embeds, torch.Tensor) and embeds.ndim == 3 and embeds.shape[0] == B)
                    else (embeds if isinstance(embeds, torch.Tensor) else None)
                )
                inj_b = (
                    {
                        k: (v[b : b + 1] if (v.ndim == 3 and v.shape[0] == B) else v)
                        for k, v in inject_resid.items()
                    }
                    if inject_resid is not None
                    else None
                )
                docs.append((inputs[b : b + 1], eb, inj_b))
            return docs
        raise ValueError(f"Token-ID inputs must be 1D [T] or 2D [B, T], got shape {tuple(inputs.shape)}")

    docs_seq: list[tuple[torch.Tensor, torch.Tensor | None, Mapping[tuple[int, str], torch.Tensor] | None]] = []
    for idx, doc in enumerate(inputs):
        eb_i = None if embeds is None else (embeds[idx] if isinstance(embeds, Sequence) else embeds)
        docs_seq.append((doc, eb_i, inject_resid))
    return docs_seq


def _doc_mask_at(
    masks: torch.Tensor | Sequence[torch.Tensor | None] | None,
    idx: int,
    n_docs: int,
) -> torch.Tensor | None:
    if masks is None:
        return None
    if isinstance(masks, torch.Tensor):
        if masks.ndim == 2 and int(masks.shape[0]) == n_docs:
            return masks[idx]
        return masks
    return masks[idx]


@torch.no_grad()
def fit_rs_lenses(
    model_or_spec: StackSpec | nn.Module,
    inputs: torch.Tensor | Sequence[torch.Tensor],
    *,
    rules: Rules = "relp",
    skip_first: int = SKIP_FIRST,
    first: int | None = None,
    drop_last: bool = True,
    penultimate_r: bool = True,
    inject_resid: Mapping[tuple[int, str], torch.Tensor] | None = None,
    basis: torch.Tensor | None = None,
    n_probes: int | None = None,
    probe_seed: int = 0,
    doc_weighting: DocWeighting = "positions",
    dim_batch: int = DIM_BATCH,
    source_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    target_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    seed_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    read_rows: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    fp8: bool = False,
    compile_steps: CompileSteps = "auto",
    cancel_check: Callable[[], None] | None = None,
    embeds: torch.Tensor | Sequence[torch.Tensor] | None = None,
    acc_device: torch.device | str = "cpu",
) -> RSLenses:
    """Fit full dual S/R lenses and residual covariances on an ``nn.Module`` or :class:`relp.StackSpec`.

    Distinguishes:
    - Exact rectangular subspace ``basis`` ``[k, d]`` (``is_probed=False``, S-lens has shape ``[L, d, k]``),
    - Approximate Haar-orthogonal Hutchinson probing ``n_probes < d`` (``is_probed=True``, reconstructs
      unbiased rank-``k`` ``[L, d, d]`` estimates and warns if ``polar()`` is called).
    """
    if basis is not None and n_probes is not None:
        raise ValueError("Specify at most one of 'basis' (exact subspace) or 'n_probes' (Hutchinson probing)")

    use_fp8 = fp8 or (isinstance(model_or_spec, nn.Module) and bool(getattr(model_or_spec, "_fp8", False)))
    eff_skip = skip_first if first is None else int(first)

    # Resolve non-offloaded nn.Module to StackSpec ONCE before looping over documents.
    resolved = _resolve_target(model_or_spec)
    spec = from_module(resolved) if isinstance(resolved, nn.Module) else resolved
    L = spec.n_layers
    d = spec.d_model
    is_bar = spec.readout_router is not None or any(
        b.attn_router is not None or b.mlp_router is not None for b in spec.blocks
    )
    docs = _split_docs(inputs, embeds, inject_resid)
    if not docs:
        raise ValueError("fit_rs_lenses requires at least one document")
    n_docs = len(docs)

    sample_dt = torch.float32
    if spec.embed_weight is not None:
        sample_dt = spec.embed_weight.dtype
    elif spec.blocks:
        blk0 = spec.blocks[0]
        if blk0.mlp is not None:
            sample_dt = blk0.mlp.wd.dtype if isinstance(blk0.mlp, DenseMLPSpec) else blk0.mlp.gate_up_proj.dtype
        elif blk0.mixer is not None:
            sample_dt = blk0.mixer.w_qkv.dtype if isinstance(blk0.mixer, DeltaNetSpec) else blk0.mixer.wo.dtype
    acc_dev = torch.device(acc_device)
    acc_dt = torch.float64 if (sample_dt == torch.float64 and acc_dev.type != "mps") else torch.float32

    is_probed = False
    probes: torch.Tensor | None = None
    s_basis: torch.Tensor | None = None
    r_basis: torch.Tensor | None = None
    if basis is not None:
        if basis.ndim != 2 or int(basis.shape[1]) != d:
            raise ValueError(f"basis must have shape [k, {d}], got {tuple(basis.shape)}")
        s_basis = basis.detach().to(acc_dt)
    elif n_probes is not None:
        k_p = int(n_probes)
        if k_p <= 0:
            raise ValueError(f"n_probes must be > 0, got {k_p}")
        if k_p < d:
            is_probed = True
            probes = _haar_probes(k_p, d, probe_seed, acc_dt)
            s_basis = probes
            r_basis = probes

    r_layers = L if (is_bar or (not penultimate_r) or L < 2) else (L - 1)
    r_target_layer = (L - 1) if is_bar else (r_layers - 1)

    s_targets = {"mid": L, "out": L}
    if is_bar:
        r_targets = {"out": L, "mid": L, "in": L, "attn": L}
    else:
        r_targets = {"mid": r_layers, "in": r_layers}
        if r_layers > 1:
            r_targets["out"] = r_layers - 1

    d_s_in = d if s_basis is None else int(s_basis.shape[0])
    d_r_out = d if r_basis is None else int(r_basis.shape[0])

    acc_s = Accumulator(s_targets, d, device=acc_dev, d_in=d_s_in, doc_weighting=doc_weighting, dtype=acc_dt)
    acc_r = Accumulator(r_targets, d, device=acc_dev, d_out=d_r_out, doc_weighting=doc_weighting, dtype=acc_dt)
    acc_cov = Sums(L, d, device=acc_dev, dtype=acc_dt)
    rw_acc = _BARRouterWeightAcc(L, doc_weighting, acc_dt) if is_bar else None

    for idx, (doc_x, doc_emb, doc_inj) in enumerate(docs):
        if cancel_check is not None:
            cancel_check()
        half = idx % 2
        joint_doc(
            resolved,
            doc_x,
            half,
            acc_r=acc_r,
            acc_s=acc_s,
            acc_cov=acc_cov,
            r_layers=r_layers,
            dim_batch=dim_batch,
            s_basis=s_basis,
            r_basis=r_basis,
            source_rows=_doc_mask_at(source_rows, idx, n_docs),
            target_rows=_doc_mask_at(target_rows, idx, n_docs),
            seed_rows=_doc_mask_at(seed_rows, idx, n_docs),
            read_rows=_doc_mask_at(read_rows, idx, n_docs),
            skip_first=eff_skip,
            drop_last=drop_last,
            rules=rules,
            inject_resid=doc_inj,
            embeds=doc_emb,
            fp8=use_fp8,
            compile_steps=compile_steps,
            cancel_check=cancel_check,
            _rw_acc=rw_acc,
        )

    S_mid = acc_s.mean("mid")
    S_out = acc_s.mean("out")
    R_mid_raw = acc_r.mean("mid")
    R_in_raw = acc_r.mean("in")
    R_out_raw = acc_r.mean("out") if "out" in r_targets else None
    R_attn_raw = acc_r.mean("attn") if "attn" in r_targets else None

    if is_probed and probes is not None:
        k_p = int(probes.shape[0])
        scale = float(d) / float(k_p)
        P = probes.to(device=acc_dev, dtype=acc_dt)
        S_mid = (S_mid @ P) * scale
        S_out = (S_out @ P) * scale
        R_mid_raw = (P.T @ R_mid_raw) * scale
        R_in_raw = (P.T @ R_in_raw) * scale
        if R_out_raw is not None:
            R_out_raw = (P.T @ R_out_raw) * scale
        if R_attn_raw is not None:
            R_attn_raw = (P.T @ R_attn_raw) * scale

    eye = torch.eye(d, device=acc_dev, dtype=acc_dt)

    def _pad_r(raw: torch.Tensor | None) -> torch.Tensor:
        out = eye.unsqueeze(0).expand(L, d, d).clone()
        if raw is not None and int(raw.shape[0]) > 0:
            n_have = int(raw.shape[0])
            out[:n_have] = raw
        return out

    R_mid = _pad_r(R_mid_raw)
    R_in = _pad_r(R_in_raw)
    R_out = _pad_r(R_out_raw)
    R_attn = R_attn_raw

    covs = acc_cov.cov()
    gamma_in, gamma_mid, fnw, fn_centred = _extract_norm_gammas(spec, acc_dev, acc_dt)

    sh: dict[str, list[float]] = {
        "S_mid": acc_s.split_half("mid"),
        "S_out": acc_s.split_half("out"),
        "R_mid": acc_r.split_half("mid"),
        "R_in": acc_r.split_half("in"),
        "cov_in": acc_cov.split_half("in"),
        "cov_mid": acc_cov.split_half("mid"),
    }
    if "out" in r_targets:
        sh["R_out"] = acc_r.split_half("out")
    if "attn" in r_targets:
        sh["R_attn"] = acc_r.split_half("attn")

    mean_attn_rw: list[torch.Tensor | None] = []
    mean_mlp_rw: list[torch.Tensor | None] = []
    mean_readout_rw: torch.Tensor | None = None
    if rw_acc is not None:
        mean_attn_rw, mean_mlp_rw, mean_readout_rw = rw_acc.finish(acc_dev)

    return RSLenses(
        S_mid=S_mid,
        S_out=S_out,
        R_mid=R_mid,
        R_out=R_out,
        cov_in=covs["in"],
        cov_mid=covs["mid"],
        R_in=R_in,
        R_attn=R_attn,
        gamma_in=gamma_in,
        gamma_mid=gamma_mid,
        basis=basis.detach().to(device=acc_dev, dtype=acc_dt) if basis is not None else None,
        final_norm_weight=fnw,
        final_norm_centred=fn_centred,
        is_bar=is_bar,
        is_probed=is_probed,
        r_target_layer=r_target_layer,
        split_half=sh,
        mean_attn_rw=mean_attn_rw,
        mean_mlp_rw=mean_mlp_rw,
        mean_readout_rw=mean_readout_rw,
    )


__all__ = [
    "BAR_TARGETS",
    "DIM_BATCH",
    "SKIP_FIRST",
    "TARGETS",
    "Accumulator",
    "AsyncZeroRowsError",
    "CompileSteps",
    "DocWeighting",
    "fit_rs_lenses",
    "input_reads_doc",
    "joint_doc",
    "offload",
    "prefetch",
    "r_lens_doc",
    "resident",
    "s_lens_doc",
    "target_layers",
]
