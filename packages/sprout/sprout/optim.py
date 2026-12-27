"""NorMuonH (Hyperball / free-norm), constant-momentum NAdam, and WSD schedule.

- ``NorMuonH``: Nesterov momentum (0.95), 5-step quintic Newton-Schulz orthogonalization
  (optional BF16 iterations via ``bf16_ns=True``), longer-axis second-moment adaptation (0.95),
  and MPS-safe spectrally scaled updates (3 power iterations with strongest-row restart).
  Handles both 2D ``[R, C]`` and 3D ``[H, R, C]`` (per-head) matrices in a single padded batch.
  Hyperball groups (``hyperball=True``) take tangent steps retracted onto each matrix's initial
  FP32 Frobenius sphere; free-norm control groups (``hyperball=False``) take the full step.
  Supports ``momentum_dtype`` and ``materialize()`` for exact FP32 masters with BF16 working weights.
- ``NAdam``: constant-momentum Nesterov Adam (no momentum-warming ramp) with optional per-group
  ``min_val`` lower-bound clamping and ``materialize()`` FP32-master support.
- ``WSDSchedule``: 1-indexed linear warmup -> stable hold -> optional ``1/sqrt(t)`` extended-stable
  decay (when ``ref_steps`` is set) -> ``1 - sqrt(u)`` cooldown to zero.
- ``group_parameters`` / ``build_optimizers``: structural + predicate-based parameter grouping that
  works across both small organisms (``BTGATransformer``, ``HybridTransformer``, ``BGDNTransformer``)
  and Hugging Face ``SproutForCausalLM``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn

from .blocks import BGDNMixer, BlockRouter, BTGAAttention, HeadRMSNorm, RMSNorm, SwiGLUMLP

NS_COEFFS = (3.4445, -4.7750, 2.0315)
SPECTRAL_POWER_STEPS = 3
_NORMUONH_MAX_BUCKET_ELEMENTS = 16 * 1024 * 1024  # 16M elements (~64 MiB FP32)
_NADAM_CHUNK_NUMEL = 16 * 1024 * 1024  # 16M elements (~64 MiB FP32)

DEFAULT_LR = 5e-4
NORMUONH_LR_RATIO = 20.0
BASE_NORMAL_INIT_STD = 0.02
MUP_BASE_DIM = 1536
MUP_READOUT_BASE_DIM = 16
CONTROL_LR_SCALE = BASE_NORMAL_INIT_STD * math.sqrt(MUP_BASE_DIM)

FREE_CONTROL_GROUP = "normuon_control"
OPTIMIZER_GROUPS: tuple[tuple[str, ...], tuple[str, ...]] = (
    ("normuonh", FREE_CONTROL_GROUP),
    ("nadam", "nadam_router", "nadam_gain"),
)

ParamPredicate = Callable[[str, Tensor], bool]


def _foreach_copy_(dst: list[Tensor], src: list[Tensor]) -> None:
    getattr(torch, "_foreach_copy_")(dst, src)


def _load_state_dict_preserving_dtype(
    opt: torch.optim.Optimizer, state_dict: dict[str, Any]
) -> None:
    """Load optimizer ``state_dict`` without truncating FP32 state tensors to BF16/FP16 param dtype."""
    preserve = getattr(torch.optim, "preserve_state_dtype_on_load", None)
    if preserve is not None:
        with preserve(True):
            torch.optim.Optimizer.load_state_dict(opt, state_dict)
        return

    # Fallback for PyTorch builds without torch.optim.preserve_state_dtype_on_load:
    # snapshot original state tensors by target parameter before super().load_state_dict
    # downcasts them to param.dtype, then restore exact saved dtypes on param.device.
    saved_groups = state_dict.get("param_groups", [])
    saved_state = state_dict.get("state", {})
    orig_tensors: dict[Tensor, dict[Any, Tensor]] = {}
    if len(saved_groups) == len(opt.param_groups):
        id_map: dict[Any, Tensor] = {}
        matched = True
        for sg, g in zip(saved_groups, opt.param_groups):
            sp = sg.get("params", ())
            gp = g.get("params", ())
            if len(sp) != len(gp):
                matched = False
                break
            for sid, param in zip(sp, gp):
                id_map[sid] = param
        if matched:
            for sid, entry in saved_state.items():
                param = id_map.get(sid)
                if param is not None and isinstance(entry, dict):
                    tensors = {k: v for k, v in entry.items() if isinstance(v, torch.Tensor)}
                    if tensors:
                        orig_tensors[param] = tensors

    torch.optim.Optimizer.load_state_dict(opt, state_dict)

    for param, tensors in orig_tensors.items():
        st = opt.state.get(param)
        if not isinstance(st, dict):
            continue
        for k, orig in tensors.items():
            if k in st and isinstance(st[k], torch.Tensor) and st[k].dtype != orig.dtype:
                st[k] = orig.detach().to(device=param.device, dtype=orig.dtype, copy=True)


def is_hyperball_group(rate_name: str) -> bool:
    """Whether ``rate_name`` uses Hyperball sphere retraction."""
    return rate_name.startswith("normuonh")


def is_control_matrix(name: str) -> bool:
    """Name-based check for free-norm control matrices (attention gates, GDN controls, RNN hh)."""
    return (
        name.endswith(
            (
                ".attn.gate_proj.weight",
                ".self_attn.gate_proj.weight",
                ".self_attn.attn_gate.weight",
                ".attn_gate.weight",
                ".a_proj.weight",
                ".b_proj.weight",
                ".g_proj.weight",
            )
        )
        or name == "rnn.weight_hh_l0"
    )


def _is_readout_name(name: str) -> bool:
    return name in ("unembed.weight", "lm_head.weight", "linear.weight") or name.endswith(
        (".unembed.weight", ".lm_head.weight")
    )


def _is_gain_name(name: str) -> bool:
    return name in (
        "embed.weight",
        "pos_embed.weight",
        "val_embed.weight",
        "val_embed.bias",
        "rnn.weight_ih_l0",
    ) or name.endswith(
        (
            ".embed_tokens.weight",
            ".pre_attn_norm.weight",
            ".pre_mlp_norm.weight",
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            ".final_norm.weight",
            "final_norm.weight",
            ".norm.weight",
            ".q_norm",
            ".q_norm.weight",
            ".output_norm",
            ".output_norm.weight",
            ".o_norm.weight",
            ".A_log",
            ".dt_bias",
            ".q_conv.weight",
            ".k_conv.weight",
            ".v_conv.weight",
            ".conv1d.weight",
            ".attn_scale",
            ".mlp_scale",
            "_router.bias",
        )
    )


def _is_router_query_name(name: str) -> bool:
    return name.endswith("_router.query")


def _canonical_shape(param: Tensor) -> tuple[int, int]:
    """Return canonical tall-or-square shape ``(long_dim, short_dim)`` for a 2D or 3D parameter."""
    r, c = param.shape[-2], param.shape[-1]
    return (c, r) if r < c else (r, c)


def _grad_f32(param: Tensor) -> Tensor:
    g = cast(Tensor, param.grad).detach()
    return g if g.dtype == torch.float32 else g.float()


def _spectral_norm_batched(
    matrix: Tensor,
    vector: Tensor,
    eps: float,
    steps: int = SPECTRAL_POWER_STEPS,
    bf16_matvec: bool = False,
) -> tuple[Tensor, Tensor]:
    """Estimate spectral norms of batched 2D matrices ``[N, R, C]`` via power iteration.

    Uses ``@`` batched matvecs on CUDA (in BF16 when ``bf16_matvec=True`` for L2 throughput)
    and elementwise mul+sum on MPS/CPU to avoid batched-matvec stalls on MPS.
    """
    row = matrix.square().sum(dim=-1).argmax(dim=-1)
    idx = row[:, None, None].expand(-1, 1, matrix.shape[-1])
    restart = matrix.gather(1, idx).squeeze(1)
    restart = restart / restart.norm(dim=-1, keepdim=True).clamp_min(eps)

    if matrix.device.type == "cuda":
        if bf16_matvec:
            mat_w = matrix.bfloat16()
            mat_wt = mat_w.mT
            warm_image = (mat_w @ vector.bfloat16().unsqueeze(-1)).squeeze(-1).float()
            restart_image = (mat_w @ restart.bfloat16().unsqueeze(-1)).squeeze(-1).float()
            use_warm = warm_image.square().sum(dim=-1, keepdim=True) > restart_image.square().sum(
                dim=-1, keepdim=True
            )
            image = torch.where(use_warm, warm_image, restart_image)
            cur_vec = vector
            for iteration in range(steps):
                if iteration:
                    image = (mat_w @ cur_vec.bfloat16().unsqueeze(-1)).squeeze(-1).float()
                left = image / image.norm(dim=-1, keepdim=True).clamp_min(eps)
                cur_vec = (mat_wt @ left.bfloat16().unsqueeze(-1)).squeeze(-1).float()
                cur_vec = cur_vec / cur_vec.norm(dim=-1, keepdim=True).clamp_min(eps)
            image = (mat_w @ cur_vec.bfloat16().unsqueeze(-1)).squeeze(-1).float()
            return image.norm(dim=-1, keepdim=True).unsqueeze(-1), cur_vec

        mat_t = matrix.mT
        warm_image = (matrix @ vector.unsqueeze(-1)).squeeze(-1)
        restart_image = (matrix @ restart.unsqueeze(-1)).squeeze(-1)
        use_warm = warm_image.square().sum(dim=-1, keepdim=True) > restart_image.square().sum(
            dim=-1, keepdim=True
        )
        image = torch.where(use_warm, warm_image, restart_image)
        cur_vec = vector
        for iteration in range(steps):
            if iteration:
                image = (matrix @ cur_vec.unsqueeze(-1)).squeeze(-1)
            left = image / image.norm(dim=-1, keepdim=True).clamp_min(eps)
            cur_vec = (mat_t @ left.unsqueeze(-1)).squeeze(-1)
            cur_vec = cur_vec / cur_vec.norm(dim=-1, keepdim=True).clamp_min(eps)
        image = (matrix @ cur_vec.unsqueeze(-1)).squeeze(-1)
        return image.norm(dim=-1, keepdim=True).unsqueeze(-1), cur_vec

    warm_image = (matrix * vector.unsqueeze(-2)).sum(dim=-1)
    restart_image = (matrix * restart.unsqueeze(-2)).sum(dim=-1)
    use_warm = warm_image.square().sum(dim=-1, keepdim=True) > restart_image.square().sum(
        dim=-1, keepdim=True
    )
    image = torch.where(use_warm, warm_image, restart_image)
    cur_vec = vector
    for iteration in range(steps):
        if iteration:
            image = (matrix * cur_vec.unsqueeze(-2)).sum(dim=-1)
        left = image / image.norm(dim=-1, keepdim=True).clamp_min(eps)
        cur_vec = (matrix * left.unsqueeze(-1)).sum(dim=-2)
        cur_vec = cur_vec / cur_vec.norm(dim=-1, keepdim=True).clamp_min(eps)
    image = (matrix * cur_vec.unsqueeze(-2)).sum(dim=-1)
    return image.norm(dim=-1, keepdim=True).unsqueeze(-1), cur_vec


def _newton_schulz_batched(
    direction: Tensor,
    ns_steps: int,
    bf16_ns: bool,
) -> Tensor:
    a, b, c = NS_COEFFS
    x = direction.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if bf16_ns:
        x_ns = x.bfloat16()
        for _ in range(ns_steps):
            gram = torch.bmm(x_ns, x_ns.mT)
            x_ns = a * x_ns + torch.bmm(b * gram + c * torch.bmm(gram, gram), x_ns)
        return x_ns.float().mT
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.mT)
        x = a * x + torch.bmm(b * gram + c * torch.bmm(gram, gram), x)
    return x.mT


def _normuonh_step_inplace(
    master: Tensor,
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    radius: Tensor,
    vec: Tensor,
    step_scale: Tensor,
    hyperball_mask: Tensor,
    mu: float,
    beta2: float,
    eps: float,
    ns_steps: int,
    bf16_ns: bool = False,
) -> None:
    """In-place branchless NorMuonH update for exact-shape canonical ``[N, L, S]`` buckets."""
    grad_f = grad if grad.dtype == torch.float32 else grad.float()
    if mom.dtype == torch.float32:
        mom.lerp_(grad_f, 1.0 - mu)
        direction = torch.lerp(grad_f, mom, mu)
    else:
        mom_f = torch.lerp(mom.float(), grad_f, 1.0 - mu)
        mom.copy_(mom_f.to(mom.dtype))
        direction = torch.lerp(grad_f, mom_f, mu)

    update = _newton_schulz_batched(direction, ns_steps, bf16_ns)

    sec.lerp_(update.square().mean(dim=-1, keepdim=True), 1.0 - beta2)
    adapted = update.div_(sec.sqrt().add_(eps))

    tiny = 32.0 * torch.finfo(master.dtype).eps
    u_norm = adapted.norm(dim=(-2, -1), keepdim=True)
    u = adapted.div_(u_norm.clamp_min(eps))

    weight_sq = master.square().sum(dim=(-2, -1), keepdim=True)
    radial = (master * u).sum(dim=(-2, -1), keepdim=True).div_(weight_sq.clamp_min(eps))
    tangent = u - radial * master
    t_norm = tangent.norm(dim=(-2, -1), keepdim=True)

    d_norm = torch.where(hyperball_mask, t_norm, u_norm)
    moving = (d_norm > tiny) & (step_scale > 0.0)
    d_unit = torch.where(hyperball_mask, tangent.div_(t_norm.clamp_min(eps)), u)

    sigma, cand_vec = _spectral_norm_batched(d_unit, vec, eps, bf16_matvec=bf16_ns)
    trial = master - (step_scale / sigma.clamp_min(eps)) * d_unit
    projected = radius * trial / trial.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    cand = torch.where(hyperball_mask, projected, trial)
    master.copy_(torch.where(moving, cand, master))
    vec.copy_(torch.where(moving.squeeze(-1), cand_vec, vec))


def _normuonh_moments_only_inplace(
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    mu: float,
    beta2: float,
    ns_steps: int,
    bf16_ns: bool = False,
) -> None:
    """Update momentum and second moment in-place when ``lr == 0`` (preserves weights)."""
    grad_f = grad if grad.dtype == torch.float32 else grad.float()
    if mom.dtype == torch.float32:
        mom.lerp_(grad_f, 1.0 - mu)
        direction = torch.lerp(grad_f, mom, mu)
    else:
        mom_f = torch.lerp(mom.float(), grad_f, 1.0 - mu)
        mom.copy_(mom_f.to(mom.dtype))
        direction = torch.lerp(grad_f, mom_f, mu)
    update = _newton_schulz_batched(direction, ns_steps, bf16_ns)
    sec.lerp_(update.square().mean(dim=-1, keepdim=True), 1.0 - beta2)


@dataclass
class _ShapeBucket:
    params: list[Tensor]
    shapes: list[tuple[int, ...]]
    # (slot_start, slot_end, p_start, p_end, transposed, is_3d)
    shape_runs: list[tuple[int, int, int, int, bool, bool]]
    group_indices: list[int]
    unpadded_views: list[Tensor]
    master: Tensor
    momentum: Tensor
    second_moment: Tensor
    radius: Tensor
    spectral_vector: Tensor
    aspect_factors: Tensor
    hyperball_mask: Tensor
    base_step_scale: Tensor
    device: torch.device
    canonical_shape: tuple[int, int]
    mu: float
    beta2: float
    eps: float
    ns_steps: int
    uniform_untransposed_2d: bool
    base_lrs: tuple[float, ...] | None = None


def _partition_normuonh_entries(
    entries: list[tuple[Tensor, int, bool]],
    max_bucket_elements: int | None,
) -> list[list[tuple[Tensor, int, bool]]]:
    """Partition canonical-shape entries into chunks of at most ``max_bucket_elements`` elements.

    Sorts by ``(ndim, rows, cols)`` before partitioning so identical matrix layouts stay grouped
    in ``uniform_untransposed_2d`` buckets, and never splits a single parameter tensor (a parameter
    with ``>= max_bucket_elements`` elements receives its own singleton bucket).
    """
    sorted_entries = sorted(
        entries, key=lambda item: (item[0].ndim, item[0].shape[-2], item[0].shape[-1])
    )
    if max_bucket_elements is None:
        return [sorted_entries]
    chunks: list[list[tuple[Tensor, int, bool]]] = []
    cur: list[tuple[Tensor, int, bool]] = []
    cur_elems = 0
    for entry in sorted_entries:
        n = entry[0].numel()
        if n >= max_bucket_elements:
            chunks.append([entry])
            continue
        if cur and cur_elems + n > max_bucket_elements:
            chunks.append(cur)
            cur = []
            cur_elems = 0
        cur.append(entry)
        cur_elems += n
    if cur:
        chunks.append(cur)
    return chunks


class NorMuonH(torch.optim.Optimizer):
    """Spectrally scaled NorMuon with Hyperball sphere retraction or free-norm updates.

    Packs 2D ``(R, C)`` and stacked 3D ``(H, R, C)`` matrices with identical canonical shape
    ``(max(R, C), min(R, C))`` across parameter groups into exact-shape tall-or-square batches
    ``[N, L, S]`` (storing wide ``R < C`` matrices transposed) with zero wasted padding, bounded
    to ``max_bucket_elements`` elements per bucket (default 16M) to cap transient step VRAM.
    Call :meth:`materialize` while weights are FP32 before casting working parameters to
    BF16/FP16 to preserve exact FP32 masters and initial Hyperball radii.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = DEFAULT_LR * NORMUONH_LR_RATIO,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = 5,
        hyperball: bool = True,
        compile: bool = False,
        compile_mode: str = "default",
        bf16_ns: bool = False,
        momentum_dtype: torch.dtype | None = None,
        max_bucket_elements: int | None = _NORMUONH_MAX_BUCKET_ELEMENTS,
    ) -> None:
        if max_bucket_elements is not None and max_bucket_elements < 1:
            raise ValueError(
                f"max_bucket_elements must be >= 1 or None, got {max_bucket_elements}"
            )
        defaults: dict[str, Any] = {
            "lr": lr,
            "momentum": momentum,
            "beta2": beta2,
            "eps": eps,
            "ns_steps": ns_steps,
            "hyperball": hyperball,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 3):
                    raise ValueError(
                        f"NorMuonH requires 2D or 3D parameters, got shape {tuple(p.shape)}"
                    )
        self._bucket_cache: dict[tuple[Any, ...], _ShapeBucket] = {}
        self._grad_scratch: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._fast_plan: tuple[list[Tensor], list[_ShapeBucket]] | None = None
        self._bf16_ns = bool(bf16_ns)
        self._momentum_dtype = torch.float32 if momentum_dtype is None else momentum_dtype
        self._max_bucket_elements = max_bucket_elements
        self._compiled = bool(compile)
        if self._compiled:
            dynamo = getattr(torch, "_dynamo", None)
            dynamo_cfg = getattr(dynamo, "config", None)
            if dynamo_cfg is not None and hasattr(dynamo_cfg, "cache_size_limit"):
                dynamo_cfg.cache_size_limit = max(int(dynamo_cfg.cache_size_limit), 32)
        self._step_fn: Any = (
            torch.compile(_normuonh_step_inplace, mode=compile_mode)
            if self._compiled
            else _normuonh_step_inplace
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _load_state_dict_preserving_dtype(self, state_dict)
        self._fast_plan = None
        self._bucket_cache.clear()
        self._grad_scratch.clear()

    def _get_grad_scratch(
        self, dev: torch.device, dtype: torch.dtype, shape: tuple[int, int, int]
    ) -> Tensor:
        needed = shape[0] * shape[1] * shape[2]
        key = (dev, dtype)
        buf = self._grad_scratch.get(key)
        if buf is None or buf.numel() < needed:
            buf = torch.empty(needed, dtype=dtype, device=dev)
            self._grad_scratch[key] = buf
        return buf[:needed].view(shape)

    def _evict_stale_buckets(self, cache_key: tuple[Any, ...], params: list[Tensor]) -> None:
        param_ids = {id(p) for p in params}
        stale_keys = [
            k
            for k, b in self._bucket_cache.items()
            if k != cache_key and any(id(bp) in param_ids or bp.device != b.device for bp in b.params)
        ]
        for k in stale_keys:
            del self._bucket_cache[k]
        if stale_keys and self._grad_scratch:
            live_devs = {b.device for b in self._bucket_cache.values()} | {p.device for p in params}
            for s_key in [k for k in self._grad_scratch if k[0] not in live_devs]:
                del self._grad_scratch[s_key]

    def _get_or_build_bucket(
        self,
        cache_key: tuple[Any, ...],
        entries: list[tuple[Tensor, int, bool]],
        dev: torch.device,
        canonical_shape: tuple[int, int],
        mu: float,
        beta2: float,
        eps: float,
        ns_steps: int,
    ) -> _ShapeBucket:
        bucket = self._bucket_cache.get(cache_key)
        if bucket is not None:
            first_p = bucket.params[0]
            first_state = self.state.get(first_p)
            if (
                first_state
                and first_state["master"].data_ptr() == bucket.master.data_ptr()
                and first_state["master"].device == first_p.device
                and all(p.device == bucket.device for p in bucket.params)
            ):
                return bucket

        sorted_entries = sorted(
            entries, key=lambda item: (item[0].ndim, item[0].shape[-2], item[0].shape[-1])
        )
        params = [item[0] for item in sorted_entries]
        self._evict_stale_buckets(cache_key, params)
        shapes = [tuple(p.shape) for p in params]

        n_slots = sum(1 if p.ndim == 2 else p.shape[0] for p in params)
        long_d, short_d = canonical_shape

        mom_dt = self._momentum_dtype
        master = torch.empty((n_slots, long_d, short_d), dtype=torch.float32, device=dev)
        mom = torch.zeros((n_slots, long_d, short_d), dtype=mom_dt, device=dev)
        sec = torch.zeros((n_slots, long_d, 1), dtype=torch.float32, device=dev)
        radius = torch.empty((n_slots, 1, 1), dtype=torch.float32, device=dev)
        vec = torch.zeros((n_slots, short_d), dtype=torch.float32, device=dev)
        vec[:, 0] = 1.0
        aspect_factors = torch.empty((n_slots, 1, 1), dtype=torch.float32, device=dev)
        hyperballs_flat: list[bool] = []
        group_indices: list[int] = []

        unpadded_views: list[Tensor] = []
        slot_offsets: list[tuple[int, int]] = []
        off = 0
        for p, gi, hb in sorted_entries:
            is_3d = p.ndim == 3
            count = p.shape[0] if is_3d else 1
            r, c = p.shape[-2], p.shape[-1]
            transposed = r < c
            st = self.state[p]

            if st:
                m_src = st["master"].to(dev, dtype=torch.float32)
                mom_src = st["momentum"].to(dev, dtype=mom_dt)
                sec_src = st["second_moment"].to(dev, dtype=torch.float32)
                if is_3d:
                    master[off : off + count].copy_(m_src.mT if transposed else m_src)
                    mom[off : off + count].copy_(mom_src.mT if transposed else mom_src)
                    sec[off : off + count].copy_(sec_src.mT if transposed else sec_src)
                    radius[off : off + count].copy_(
                        st["radius"].to(dev, dtype=torch.float32).reshape(count, 1, 1)
                    )
                    v_src = st["spectral_vector"].to(dev, dtype=torch.float32)
                    if v_src.shape == (count, short_d):
                        vec[off : off + count].copy_(v_src)
                else:
                    master[off].copy_(m_src.T if transposed else m_src)
                    mom[off].copy_(mom_src.T if transposed else mom_src)
                    sec[off].copy_(sec_src.T if transposed else sec_src)
                    radius[off].copy_(st["radius"].to(dev, dtype=torch.float32).reshape(1, 1))
                    v_src = st["spectral_vector"].to(dev, dtype=torch.float32)
                    if v_src.numel() == short_d:
                        vec[off].copy_(v_src)
            else:
                p_f = p.detach().float()
                if is_3d:
                    master[off : off + count].copy_(p_f.mT if transposed else p_f)
                    radius[off : off + count].copy_(
                        master[off : off + count].norm(dim=(-2, -1), keepdim=True)
                    )
                else:
                    master[off].copy_(p_f.T if transposed else p_f)
                    radius[off].fill_(master[off].norm())

            aspect_factors[off : off + count].fill_(math.sqrt(r / c))
            hyperballs_flat.extend([hb] * count)
            group_indices.extend([gi] * count)

            if is_3d:
                view = master[off : off + count].mT if transposed else master[off : off + count]
                st["master"] = view
                st["momentum"] = (
                    mom[off : off + count].mT if transposed else mom[off : off + count]
                )
                st["second_moment"] = (
                    sec[off : off + count].mT if transposed else sec[off : off + count]
                )
                st["radius"] = radius[off : off + count].reshape(count)
                st["spectral_vector"] = vec[off : off + count]
            else:
                view = master[off].T if transposed else master[off]
                st["master"] = view
                st["momentum"] = mom[off].T if transposed else mom[off]
                st["second_moment"] = sec[off].T if transposed else sec[off]
                st["radius"] = radius[off].squeeze()
                st["spectral_vector"] = vec[off]

            unpadded_views.append(view)
            slot_offsets.append((off, off + count))
            off += count

        hyperball_mask = torch.tensor(hyperballs_flat, dtype=torch.bool, device=dev).view(
            n_slots, 1, 1
        )

        shape_runs: list[tuple[int, int, int, int, bool, bool]] = []
        i = 0
        while i < len(params):
            is_3d = params[i].ndim == 3
            r, c = params[i].shape[-2], params[i].shape[-1]
            j = i + 1
            while (
                j < len(params)
                and (params[j].ndim == 3) == is_3d
                and params[j].shape[-2] == r
                and params[j].shape[-1] == c
            ):
                j += 1
            transposed = r < c
            shape_runs.append(
                (slot_offsets[i][0], slot_offsets[j - 1][1], i, j, transposed, is_3d)
            )
            i = j

        bucket = _ShapeBucket(
            params=params,
            shapes=shapes,
            shape_runs=shape_runs,
            group_indices=group_indices,
            unpadded_views=unpadded_views,
            master=master,
            momentum=mom,
            second_moment=sec,
            radius=radius,
            spectral_vector=vec,
            aspect_factors=aspect_factors,
            hyperball_mask=hyperball_mask,
            base_step_scale=torch.zeros((n_slots, 1, 1), dtype=torch.float32, device=dev),
            device=dev,
            canonical_shape=canonical_shape,
            mu=mu,
            beta2=beta2,
            eps=eps,
            ns_steps=ns_steps,
            uniform_untransposed_2d=(
                len(shape_runs) == 1 and not shape_runs[0][4] and not shape_runs[0][5]
            ),
        )
        self._bucket_cache[cache_key] = bucket
        return bucket

    @torch.no_grad()
    def materialize(self) -> None:
        """Allocate FP32 master weights, initial Hyperball radii, and state before BF16 cast."""
        grouped: dict[tuple[Any, ...], list[tuple[Tensor, int, bool]]] = defaultdict(list)
        all_params: list[Tensor] = []
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            hyperball = bool(group["hyperball"])
            for p in group["params"]:
                all_params.append(p)
                grouped[(p.device, _canonical_shape(p), mu, beta2, eps, ns_steps)].append(
                    (p, gi, hyperball)
                )

        built: list[_ShapeBucket] = []
        for (dev, cshape, mu, beta2, eps, ns_steps), entries in grouped.items():
            for chunk in _partition_normuonh_entries(entries, self._max_bucket_elements):
                cache_key = (
                    dev,
                    cshape,
                    mu,
                    beta2,
                    eps,
                    ns_steps,
                    tuple(id(e[0]) for e in chunk),
                )
                built.append(
                    self._get_or_build_bucket(
                        cache_key, chunk, dev, cshape, mu, beta2, eps, ns_steps
                    )
                )
        if built:
            self._fast_plan = (all_params, built)

    def _step_bucket(self, bucket: _ShapeBucket, group_lrs: list[float]) -> None:
        n_slots = bucket.master.shape[0]
        long_d, short_d = bucket.canonical_shape
        g0_dt = cast(Tensor, bucket.params[0].grad).dtype
        use_native_grad = self._compiled and all(
            cast(Tensor, p.grad).dtype == g0_dt for p in bucket.params
        )
        grad_dt = g0_dt if use_native_grad else torch.float32
        grad = self._get_grad_scratch(bucket.device, grad_dt, (n_slots, long_d, short_d))

        def _g(p: Tensor) -> Tensor:
            raw = cast(Tensor, p.grad).detach()
            return raw if raw.dtype == grad_dt else raw.to(grad_dt)

        if bucket.uniform_untransposed_2d:
            torch.stack([_g(p) for p in bucket.params], out=grad)
        else:
            for s_start, s_end, p_start, p_end, transposed, is_3d in bucket.shape_runs:
                if p_end - p_start == 1:
                    g_val = _g(bucket.params[p_start])
                    if is_3d:
                        grad[s_start:s_end].copy_(g_val.mT if transposed else g_val)
                    else:
                        grad[s_start].copy_(g_val.T if transposed else g_val)
                elif is_3d:
                    grads = [
                        _g(p).mT if transposed else _g(p) for p in bucket.params[p_start:p_end]
                    ]
                    torch.cat(grads, dim=0, out=grad[s_start:s_end])
                else:
                    grads = [_g(p).T if transposed else _g(p) for p in bucket.params[p_start:p_end]]
                    torch.stack(grads, out=grad[s_start:s_end])

        use_bf16_ns = self._bf16_ns and bucket.device.type == "cuda"

        lrs_tuple = tuple(group_lrs[gi] for gi in bucket.group_indices)
        if all(lr == 0.0 for lr in lrs_tuple):
            _normuonh_moments_only_inplace(
                grad,
                bucket.momentum,
                bucket.second_moment,
                bucket.mu,
                bucket.beta2,
                bucket.ns_steps,
                use_bf16_ns,
            )
            return

        lr_mult = 1.0
        if bucket.base_lrs is not None:
            ratio: float | None = None
            uniform_scale = True
            for cur, base in zip(lrs_tuple, bucket.base_lrs):
                if base == 0.0:
                    if cur != 0.0:
                        uniform_scale = False
                        break
                else:
                    r = cur / base
                    if ratio is None:
                        ratio = r
                    elif abs(r - ratio) > 1e-12 * max(1.0, abs(ratio)):
                        uniform_scale = False
                        break
            if uniform_scale and ratio is not None:
                lr_mult = ratio
            else:
                lrs_t = torch.tensor(lrs_tuple, dtype=torch.float32, device=bucket.device).view(
                    -1, 1, 1
                )
                bucket.base_step_scale.copy_(lrs_t * bucket.aspect_factors)
                bucket.base_lrs = lrs_tuple
        else:
            lrs_t = torch.tensor(lrs_tuple, dtype=torch.float32, device=bucket.device).view(
                -1, 1, 1
            )
            bucket.base_step_scale.copy_(lrs_t * bucket.aspect_factors)
            bucket.base_lrs = lrs_tuple

        step_scale = (
            bucket.base_step_scale if lr_mult == 1.0 else bucket.base_step_scale * lr_mult
        )
        self._step_fn(
            bucket.master,
            grad,
            bucket.momentum,
            bucket.second_moment,
            bucket.radius,
            bucket.spectral_vector,
            step_scale,
            bucket.hyperball_mask,
            bucket.mu,
            bucket.beta2,
            bucket.eps,
            bucket.ns_steps,
            use_bf16_ns,
        )

        first_dt = bucket.params[0].dtype
        if all(p.dtype == first_dt for p in bucket.params):
            _foreach_copy_(bucket.params, bucket.unpadded_views)
        else:
            by_dtype: dict[torch.dtype, tuple[list[Tensor], list[Tensor]]] = {}
            for p, v in zip(bucket.params, bucket.unpadded_views):
                pair = by_dtype.get(p.dtype)
                if pair is None:
                    by_dtype[p.dtype] = ([p], [v])
                else:
                    pair[0].append(p)
                    pair[1].append(v)
            for dsts, srcs in by_dtype.values():
                _foreach_copy_(dsts, srcs)

    def _fast_plan_valid(self) -> bool:
        if self._fast_plan is None:
            return False
        tracked, buckets = self._fast_plan
        for b in buckets:
            first_p = b.params[0]
            first_st = self.state.get(first_p)
            if (
                not first_st
                or first_st["master"].data_ptr() != b.master.data_ptr()
                or first_st["master"].device != first_p.device
                or any(p.device != b.device for p in b.params)
            ):
                return False
        return all(p.grad is not None for p in tracked)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None if closure is None else closure()
        group_lrs = [float(group["lr"]) for group in self.param_groups]

        if self._fast_plan_valid():
            assert self._fast_plan is not None
            for bucket in self._fast_plan[1]:
                self._step_bucket(bucket, group_lrs)
            return loss
        self._fast_plan = None

        grouped: dict[tuple[Any, ...], list[tuple[Tensor, int, bool]]] = defaultdict(list)
        all_params: list[Tensor] = []
        all_have_grad = True
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            hyperball = bool(group["hyperball"])
            for p in group["params"]:
                all_params.append(p)
                if p.grad is not None:
                    grouped[(p.device, _canonical_shape(p), mu, beta2, eps, ns_steps)].append(
                        (p, gi, hyperball)
                    )
                else:
                    all_have_grad = False

        built_buckets: list[_ShapeBucket] = []
        for (dev, cshape, mu, beta2, eps, ns_steps), entries in grouped.items():
            for chunk in _partition_normuonh_entries(entries, self._max_bucket_elements):
                cache_key = (
                    dev,
                    cshape,
                    mu,
                    beta2,
                    eps,
                    ns_steps,
                    tuple(id(e[0]) for e in chunk),
                )
                bucket = self._get_or_build_bucket(
                    cache_key, chunk, dev, cshape, mu, beta2, eps, ns_steps
                )
                built_buckets.append(bucket)
                self._step_bucket(bucket, group_lrs)

        if all_have_grad and built_buckets:
            self._fast_plan = (all_params, built_buckets)
        return loss


def _nadam_step_inplace(
    master: Tensor,
    flat_g: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_coeffs: Tensor,
    mu: float,
    beta2: float,
    eps: float,
    min_val: float | None,
) -> None:
    """In-place NAdam update driven by 3-element ``step_coeffs = [bc2_inv, g_coeff, m_coeff]``."""
    g = flat_g if flat_g.dtype == torch.float32 else flat_g.float()
    exp_avg.lerp_(g, 1.0 - mu)
    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    denom = (exp_avg_sq * step_coeffs[0]).sqrt_().add_(eps)
    delta = (step_coeffs[1] * g + step_coeffs[2] * exp_avg).div_(denom)
    master.add_(delta)
    if min_val is not None:
        master.clamp_min_(min_val)


def _partition_nadam_params(
    params: list[Tensor], max_bucket_numel: int = _NADAM_CHUNK_NUMEL
) -> list[list[Tensor]]:
    """Keep huge tensors standalone and pack smaller ones up to ``max_bucket_numel`` elements."""
    chunks: list[list[Tensor]] = []
    cur: list[Tensor] = []
    cur_numel = 0
    for p in params:
        n = p.numel()
        if n >= max_bucket_numel:
            chunks.append([p])
            continue
        if cur and cur_numel + n > max_bucket_numel:
            chunks.append(cur)
            cur = []
            cur_numel = 0
        cur.append(p)
        cur_numel += n
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class _NAdamFlatBucket:
    params: list[Tensor]
    states: list[dict[str, Any]]
    group_idx: int
    master: Tensor
    master_views: list[Tensor]
    exp_avg: Tensor
    exp_avg_sq: Tensor
    step_coeffs: Tensor
    step_coeffs_views: tuple[Tensor, Tensor, Tensor]
    device: torch.device
    mu: float
    beta2: float
    eps: float
    min_val: float | None
    step: int


class NAdam(torch.optim.Optimizer):
    """Constant-momentum Nesterov Adam with optional ``min_val`` clamping and FP32 masters.

    Buckets parameters by ``(device, group_idx, dtype, mu, beta2, eps, min_val, step)`` with
    a single scalar learning rate per bucket (no per-element LR vector), keeps huge matrices
    (``>= 16M`` elements) in standalone chunk-stepped buckets, and updates device-resident
    ``step_coeffs`` in-place via stream-ordered scalar ``.fill_()`` writes (zero host staging,
    CUDA-graph safe, and free of async H2D DMA races). Call :meth:`materialize` while weights
    are FP32 before casting working parameters to BF16/FP16.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = DEFAULT_LR,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
        min_val: float | None = None,
        compile: bool = False,
        compile_mode: str = "default",
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": lr,
            "momentum": momentum,
            "beta2": beta2,
            "eps": eps,
            "min_val": min_val,
        }
        super().__init__(params, defaults)
        self._bucket_cache: dict[tuple[Any, ...], _NAdamFlatBucket] = {}
        self._fast_plan: tuple[list[Tensor], list[_NAdamFlatBucket]] | None = None
        self._compiled = bool(compile)
        self._step_fn: Any = (
            torch.compile(_nadam_step_inplace, mode=compile_mode)
            if compile
            else _nadam_step_inplace
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _load_state_dict_preserving_dtype(self, state_dict)
        self._fast_plan = None
        self._bucket_cache.clear()

    def _evict_stale_buckets(self, cache_key: tuple[Any, ...], params: list[Tensor]) -> None:
        param_ids = {id(p) for p in params}
        stale_keys = [
            k
            for k, b in self._bucket_cache.items()
            if k != cache_key and any(id(bp) in param_ids or bp.device != b.device for bp in b.params)
        ]
        for k in stale_keys:
            del self._bucket_cache[k]

    def _get_or_build_bucket(
        self,
        cache_key: tuple[Any, ...],
        params: list[Tensor],
        group_idx: int,
        dev: torch.device,
        mu: float,
        beta2: float,
        eps: float,
        min_val: float | None,
        step: int,
    ) -> _NAdamFlatBucket:
        bucket = self._bucket_cache.get(cache_key)
        if bucket is not None:
            first_p = bucket.params[0]
            first_st = self.state.get(first_p)
            if (
                first_st
                and first_st["exp_avg"].data_ptr() == bucket.exp_avg.data_ptr()
                and first_st["exp_avg"].device == first_p.device
                and first_st["step"] == bucket.step
                and all(p.device == bucket.device for p in bucket.params)
            ):
                return bucket

        self._evict_stale_buckets(cache_key, params)
        numels = tuple(p.numel() for p in params)
        total = sum(numels)

        master = torch.empty(total, dtype=torch.float32, device=dev)
        exp_avg = torch.zeros(total, dtype=torch.float32, device=dev)
        exp_avg_sq = torch.zeros(total, dtype=torch.float32, device=dev)

        states: list[dict[str, Any]] = []
        master_views: list[Tensor] = []
        off = 0
        for p, n in zip(params, numels):
            st = self.state[p]
            if st:
                if "master" in st:
                    master[off : off + n].copy_(
                        st["master"].to(dev, dtype=torch.float32).reshape(-1)
                    )
                else:
                    master[off : off + n].copy_(p.detach().to(dev, dtype=torch.float32).reshape(-1))
                exp_avg[off : off + n].copy_(
                    st["exp_avg"].to(dev, dtype=torch.float32).reshape(-1)
                )
                exp_avg_sq[off : off + n].copy_(
                    st["exp_avg_sq"].to(dev, dtype=torch.float32).reshape(-1)
                )
            else:
                master[off : off + n].copy_(p.detach().to(dev, dtype=torch.float32).reshape(-1))
                st["step"] = step
            m_view = master[off : off + n].view(p.shape)
            st["master"] = m_view
            st["exp_avg"] = exp_avg[off : off + n].view(p.shape)
            st["exp_avg_sq"] = exp_avg_sq[off : off + n].view(p.shape)
            master_views.append(m_view)
            states.append(st)
            off += n

        step_coeffs = torch.zeros(3, dtype=torch.float32, device=dev)
        step_coeffs_views = (
            step_coeffs.select(0, 0),
            step_coeffs.select(0, 1),
            step_coeffs.select(0, 2),
        )

        bucket = _NAdamFlatBucket(
            params=params,
            states=states,
            group_idx=group_idx,
            master=master,
            master_views=master_views,
            exp_avg=exp_avg,
            exp_avg_sq=exp_avg_sq,
            step_coeffs=step_coeffs,
            step_coeffs_views=step_coeffs_views,
            device=dev,
            mu=mu,
            beta2=beta2,
            eps=eps,
            min_val=min_val,
            step=step,
        )
        self._bucket_cache[cache_key] = bucket
        return bucket

    @staticmethod
    def _stage_step_coeffs(
        bucket: _NAdamFlatBucket, bc2_inv: float, g_coeff: float, m_coeff: float
    ) -> None:
        v0, v1, v2 = bucket.step_coeffs_views
        v0.fill_(bc2_inv)
        v1.fill_(g_coeff)
        v2.fill_(m_coeff)

    @torch.no_grad()
    def materialize(self) -> None:
        """Allocate FP32 master weights and moment buffers before casting working weights to BF16."""
        grouped: dict[tuple[Any, ...], list[Tensor]] = defaultdict(list)
        all_params: list[Tensor] = []
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            min_val = group.get("min_val")
            for p in group["params"]:
                all_params.append(p)
                st = self.state.get(p)
                step = int(st["step"]) if st else 0
                grouped[(p.device, gi, p.dtype, mu, beta2, eps, min_val, step)].append(p)

        built: list[_NAdamFlatBucket] = []
        for (dev, gi, _dt, mu, beta2, eps, min_val, step), params in grouped.items():
            for chunk in _partition_nadam_params(params):
                cache_key = (dev, gi, mu, beta2, eps, min_val, tuple(id(p) for p in chunk))
                built.append(
                    self._get_or_build_bucket(
                        cache_key, chunk, gi, dev, mu, beta2, eps, min_val, step
                    )
                )
        if built:
            self._fast_plan = (all_params, built)

    @torch.no_grad()
    def _step_bucket(self, bucket: _NAdamFlatBucket, group_lrs: list[float]) -> None:
        bucket.step += 1
        step = bucket.step
        mu = bucket.mu
        beta2 = bucket.beta2
        eps = bucket.eps
        lr = group_lrs[bucket.group_idx]

        # Standalone huge parameters (e.g. embed_tokens / lm_head) step in bounded chunks so
        # peak temporary VRAM stays ~64 MiB instead of full-matrix flat_g + cast_master spikes.
        total = bucket.master.numel()
        if len(bucket.params) == 1 and total > _NADAM_CHUNK_NUMEL:
            p0 = bucket.params[0]
            g0 = cast(Tensor, p0.grad).detach()
            if p0.is_contiguous() and g0.is_contiguous():
                g_flat = g0.reshape(-1)
                p_flat = p0.view(-1)
                if lr == 0.0:
                    for start in range(0, total, _NADAM_CHUNK_NUMEL):
                        end = min(start + _NADAM_CHUNK_NUMEL, total)
                        gc = g_flat[start:end]
                        gc_f = gc if gc.dtype == torch.float32 else gc.float()
                        bucket.exp_avg[start:end].lerp_(gc_f, 1.0 - mu)
                        bucket.exp_avg_sq[start:end].mul_(beta2).addcmul_(
                            gc_f, gc_f, value=1.0 - beta2
                        )
                else:
                    bc2_inv = 1.0 / (1.0 - beta2**step)
                    g_coeff = -lr * (1.0 - mu) / (1.0 - mu**step)
                    m_coeff = -lr * mu / (1.0 - mu ** (step + 1))
                    if self._compiled:
                        self._stage_step_coeffs(bucket, bc2_inv, g_coeff, m_coeff)
                    for start in range(0, total, _NADAM_CHUNK_NUMEL):
                        end = min(start + _NADAM_CHUNK_NUMEL, total)
                        m_c = bucket.master[start:end]
                        ea_c = bucket.exp_avg[start:end]
                        eas_c = bucket.exp_avg_sq[start:end]
                        g_c = g_flat[start:end]
                        if self._compiled:
                            self._step_fn(
                                m_c,
                                g_c,
                                ea_c,
                                eas_c,
                                bucket.step_coeffs,
                                mu,
                                beta2,
                                eps,
                                bucket.min_val,
                            )
                        else:
                            g_f = g_c if g_c.dtype == torch.float32 else g_c.float()
                            ea_c.lerp_(g_f, 1.0 - mu)
                            eas_c.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                            denom = (eas_c * bc2_inv).sqrt_().add_(eps)
                            delta = (g_coeff * g_f + m_coeff * ea_c).div_(denom)
                            m_c.add_(delta)
                            if bucket.min_val is not None:
                                m_c.clamp_min_(bucket.min_val)
                        p_flat[start:end].copy_(m_c)
                for s in bucket.states:
                    s["step"] = step
                return

        if len(bucket.params) == 1:
            g0 = cast(Tensor, bucket.params[0].grad).detach()
            flat_g = (
                g0.reshape(-1)
                if (self._compiled or g0.dtype == torch.float32)
                else g0.float().reshape(-1)
            )
        else:
            g0_dt = cast(Tensor, bucket.params[0].grad).dtype
            if self._compiled and all(cast(Tensor, p.grad).dtype == g0_dt for p in bucket.params):
                flat_g = torch.cat(
                    [cast(Tensor, p.grad).detach().reshape(-1) for p in bucket.params]
                )
            else:
                flat_g = torch.cat([_grad_f32(p).reshape(-1) for p in bucket.params])

        if lr == 0.0:
            g_f = flat_g if flat_g.dtype == torch.float32 else flat_g.float()
            bucket.exp_avg.lerp_(g_f, 1.0 - mu)
            bucket.exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
        else:
            bc2_inv = 1.0 / (1.0 - beta2**step)
            g_coeff = -lr * (1.0 - mu) / (1.0 - mu**step)
            m_coeff = -lr * mu / (1.0 - mu ** (step + 1))
            if self._compiled:
                self._stage_step_coeffs(bucket, bc2_inv, g_coeff, m_coeff)
                self._step_fn(
                    bucket.master,
                    flat_g,
                    bucket.exp_avg,
                    bucket.exp_avg_sq,
                    bucket.step_coeffs,
                    mu,
                    beta2,
                    eps,
                    bucket.min_val,
                )
            else:
                g_f = flat_g if flat_g.dtype == torch.float32 else flat_g.float()
                bucket.exp_avg.lerp_(g_f, 1.0 - mu)
                bucket.exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                denom = (bucket.exp_avg_sq * bc2_inv).sqrt_().add_(eps)
                delta = (g_coeff * g_f + m_coeff * bucket.exp_avg).div_(denom)
                bucket.master.add_(delta)
                if bucket.min_val is not None:
                    bucket.master.clamp_min_(bucket.min_val)

            if len(bucket.params) == 1:
                bucket.params[0].copy_(bucket.master_views[0])
            else:
                _foreach_copy_(bucket.params, bucket.master_views)

        for s in bucket.states:
            s["step"] = step

    def _fast_plan_valid(self) -> bool:
        if self._fast_plan is None:
            return False
        tracked, buckets = self._fast_plan
        for b in buckets:
            first_p = b.params[0]
            first_st = self.state.get(first_p)
            if (
                not first_st
                or first_st["exp_avg"].data_ptr() != b.exp_avg.data_ptr()
                or first_st["exp_avg"].device != first_p.device
                or first_st["step"] != b.step
            ):
                return False
            dt = first_p.dtype
            if any(p.dtype != dt or p.device != b.device for p in b.params):
                return False
        return all(p.grad is not None for p in tracked)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None if closure is None else closure()
        group_lrs = [float(group["lr"]) for group in self.param_groups]

        if self._fast_plan_valid():
            assert self._fast_plan is not None
            for bucket in self._fast_plan[1]:
                self._step_bucket(bucket, group_lrs)
            return loss
        self._fast_plan = None

        grouped: dict[tuple[Any, ...], list[Tensor]] = defaultdict(list)
        all_params: list[Tensor] = []
        all_have_grad = True
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            min_val = group.get("min_val")
            for p in group["params"]:
                all_params.append(p)
                if p.grad is not None:
                    st = self.state.get(p)
                    step = int(st["step"]) if st else 0
                    grouped[(p.device, gi, p.dtype, mu, beta2, eps, min_val, step)].append(p)
                else:
                    all_have_grad = False

        built_buckets: list[_NAdamFlatBucket] = []
        for (dev, gi, _dt, mu, beta2, eps, min_val, step), params in grouped.items():
            for chunk in _partition_nadam_params(params):
                cache_key = (dev, gi, mu, beta2, eps, min_val, tuple(id(p) for p in chunk))
                bucket = self._get_or_build_bucket(
                    cache_key, chunk, gi, dev, mu, beta2, eps, min_val, step
                )
                built_buckets.append(bucket)
                self._step_bucket(bucket, group_lrs)

        if all_have_grad and built_buckets:
            self._fast_plan = (all_params, built_buckets)
        return loss


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup -> Stable -> optional ``1/sqrt(t)`` -> ``1 - sqrt(u)`` Cooldown schedule.

    Step indexing is **1-indexed** over ``1 .. total_steps`` (so ``multiplier(total_steps) == 0.0``
    whenever ``cooldown_steps > 0``).

    - When ``ref_steps is None`` (standard WSD): linear warmup over ``round(warmup_frac * total_steps)``,
      constant ``1.0`` through ``stable_end = total_steps - cooldown_steps``, and ``1 - sqrt(u)``
      cooldown over the final ``cooldown_steps = round(cooldown_frac * total_steps)``.
    - When ``ref_steps`` is given (extended-stable WSD+rsqrt): warmup uses ``ref_steps``,
      an extra ``sqrt(flat_step / step)`` factor engages past ``flat_step = round(rsqrt_flat_frac * ref_steps)``,
      and cooldown runs over the final ``cooldown_frac * total_steps``.
    """

    total_steps: int
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.25
    ref_steps: int | None = None
    rsqrt_flat_frac: float = 0.75

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not 0.0 <= self.warmup_frac <= 1.0:
            raise ValueError(f"warmup_frac must be in [0, 1], got {self.warmup_frac}")
        if not 0.0 <= self.cooldown_frac <= 1.0:
            raise ValueError(f"cooldown_frac must be in [0, 1], got {self.cooldown_frac}")
        if not 0.0 < self.rsqrt_flat_frac <= 1.0:
            raise ValueError(f"rsqrt_flat_frac must be in (0, 1], got {self.rsqrt_flat_frac}")
        if self.ref_steps is not None and self.ref_steps < 1:
            raise ValueError(f"ref_steps must be >= 1, got {self.ref_steps}")
        if self.warmup_steps + self.cooldown_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + cooldown_steps ({self.cooldown_steps}) "
                f"exceeds total_steps ({self.total_steps})"
            )

    @property
    def cooldown_steps(self) -> int:
        return round(self.cooldown_frac * self.total_steps)

    @property
    def warmup_steps(self) -> int:
        if self.ref_steps is None:
            return round(self.warmup_frac * self.total_steps)
        raw = round(self.warmup_frac * self.ref_steps)
        return min(raw, max(0, self.total_steps - self.cooldown_steps))

    @property
    def stable_end(self) -> int:
        return self.total_steps - self.cooldown_steps

    @property
    def flat_step(self) -> int | None:
        if self.ref_steps is None:
            return None
        return max(1, round(self.rsqrt_flat_frac * self.ref_steps))

    def multiplier(self, step: int) -> float:
        """Pure function of 1-indexed global ``step`` in ``1 .. total_steps``."""
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        w = self.warmup_steps
        if w > 0 and step <= w:
            env = step / w
        elif step <= self.stable_end:
            env = 1.0
        else:
            u = (step - self.stable_end) / self.cooldown_steps
            env = 1.0 - math.sqrt(u)
        fs = self.flat_step
        ramp = 1.0 if (fs is None or step <= fs) else math.sqrt(fs / step)
        return env * ramp

    def phase(self, step: int) -> str:
        """Return ``'warmup'``, ``'stable'``, ``'rsqrt'``, or ``'cooldown'`` at 1-indexed ``step``."""
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return "warmup"
        if step > self.stable_end:
            return "cooldown"
        fs = self.flat_step
        if fs is not None and step > fs:
            return "rsqrt"
        return "stable"


def _classify_structural_roles(model: nn.Module) -> dict[int, str]:
    """Infer parameter rate groups from module structure (works on both organisms and HF Sprout)."""
    roles: dict[int, str] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (RMSNorm, HeadRMSNorm, nn.Embedding, nn.Conv1d)):
            for p in mod.parameters(recurse=False):
                roles[id(p)] = "nadam_gain"
        elif isinstance(mod, BlockRouter):
            roles[id(mod.query)] = "nadam_router"
            roles[id(mod.bias)] = "nadam_gain"
        elif isinstance(mod, BTGAAttention):
            roles[id(mod.gate_proj.weight)] = FREE_CONTROL_GROUP
            for proj in (mod.q_proj, mod.k_proj, mod.v_proj, mod.o_proj):
                roles[id(proj.weight)] = "normuonh"
            if mod.qk_bilinear is not None:
                roles[id(mod.qk_bilinear)] = "normuonh"
        elif isinstance(mod, BGDNMixer):
            for ctrl in (mod.a_proj, mod.b_proj, mod.g_proj):
                roles[id(ctrl.weight)] = FREE_CONTROL_GROUP
            for proj in (mod.q_proj, mod.k_proj, mod.v_proj, mod.o_proj):
                roles[id(proj.weight)] = "normuonh"
            if mod.qk_bilinear is not None:
                roles[id(mod.qk_bilinear)] = "normuonh"
            roles[id(mod.A_log)] = "nadam_gain"
            roles[id(mod.dt_bias)] = "nadam_gain"
        elif isinstance(mod, SwiGLUMLP):
            for proj in (mod.gate_proj, mod.up_proj, mod.down_proj):
                roles[id(proj.weight)] = "normuonh"
        else:
            # Structural support for HF SproutAttention / SproutGatedDeltaNet without importing hf.py.
            cls_name = type(mod).__name__
            if cls_name == "SproutAttention":
                attn_gate = getattr(mod, "attn_gate", None)
                if isinstance(attn_gate, nn.Linear):
                    roles[id(attn_gate.weight)] = FREE_CONTROL_GROUP
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    proj = getattr(mod, attr, None)
                    if isinstance(proj, nn.Linear):
                        roles[id(proj.weight)] = "normuonh"
                qkb = getattr(mod, "qk_bilinear", None)
                if isinstance(qkb, nn.Parameter):
                    roles[id(qkb)] = "normuonh"
            elif cls_name == "SproutGatedDeltaNet":
                for attr in ("a_proj", "b_proj", "g_proj"):
                    ctrl = getattr(mod, attr, None)
                    if isinstance(ctrl, nn.Linear):
                        roles[id(ctrl.weight)] = FREE_CONTROL_GROUP
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    proj = getattr(mod, attr, None)
                    if isinstance(proj, nn.Linear):
                        roles[id(proj.weight)] = "normuonh"
                qkb = getattr(mod, "qk_bilinear", None)
                if isinstance(qkb, nn.Parameter):
                    roles[id(qkb)] = "normuonh"
                for attr in ("A_log", "dt_bias"):
                    param = getattr(mod, attr, None)
                    if isinstance(param, nn.Parameter):
                        roles[id(param)] = "nadam_gain"
            elif mod_name in ("unembed", "lm_head", "linear") or mod_name.endswith(
                (".unembed", ".lm_head")
            ):
                if isinstance(mod, nn.Linear):
                    roles[id(mod.weight)] = "nadam"
                    if mod.bias is not None:
                        roles[id(mod.bias)] = "nadam"
            elif mod_name == "val_embed" or mod_name.endswith(".val_embed"):
                for p in mod.parameters(recurse=False):
                    roles[id(p)] = "nadam_gain"
    return roles


def group_parameters(
    model: nn.Module,
    *,
    is_control: ParamPredicate | None = None,
    is_readout: ParamPredicate | None = None,
    is_gain: ParamPredicate | None = None,
    is_router_query: ParamPredicate | None = None,
) -> dict[str, list[nn.Parameter]]:
    """Partition trainable model parameters into NorMuonH and NAdam rate groups.

    Uses structural module inspection (immune to ``gate_proj`` naming collisions between
    attention output gates and SwiGLU MLP gates) with clean name-based fallbacks and optional
    caller-supplied predicates.
    """
    structural = _classify_structural_roles(model)
    groups: dict[str, list[nn.Parameter]] = {
        name: [] for names in OPTIMIZER_GROUPS for name in names
    }
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)

        rate_name: str
        if is_readout is not None and is_readout(name, param):
            rate_name = "nadam"
        elif is_router_query is not None and is_router_query(name, param):
            rate_name = "nadam_router"
        elif is_control is not None and is_control(name, param):
            rate_name = FREE_CONTROL_GROUP if param.ndim in (2, 3) else "nadam_gain"
        elif is_gain is not None and is_gain(name, param):
            rate_name = "nadam_gain"
        elif pid in structural:
            rate_name = structural[pid]
        elif _is_readout_name(name):
            rate_name = "nadam"
        elif _is_router_query_name(name):
            rate_name = "nadam_router"
        elif _is_gain_name(name) or param.ndim not in (2, 3):
            rate_name = "nadam_gain"
        elif is_control_matrix(name):
            rate_name = FREE_CONTROL_GROUP
        else:
            rate_name = "normuonh"

        groups[rate_name].append(param)
    return groups


def build_optimizers(
    model: nn.Module,
    *,
    lr: float = DEFAULT_LR,
    mup_ratio: float | None = None,
    compile: bool = False,
    compile_mode: str = "default",
    bf16_ns: bool = False,
    momentum_dtype: torch.dtype | None = None,
    materialize: bool = False,
    is_control: ParamPredicate | None = None,
    is_readout: ParamPredicate | None = None,
    is_gain: ParamPredicate | None = None,
    is_router_query: ParamPredicate | None = None,
) -> list[torch.optim.Optimizer]:
    """Build the ``[NorMuonH, NAdam]`` optimizer stack keyed to one base ``lr``."""
    if mup_ratio is None:
        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "mup_ratio"):
            mup_ratio = float(cfg.mup_ratio)
        else:
            mup_ratio = 1.0

    groups = group_parameters(
        model,
        is_control=is_control,
        is_readout=is_readout,
        is_gain=is_gain,
        is_router_query=is_router_query,
    )
    budget = lr * NORMUONH_LR_RATIO
    rates: dict[str, float] = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        "nadam": lr,
        "nadam_router": lr * mup_ratio,
        "nadam_gain": budget,
    }

    def make_group(name: str, **extra: Any) -> dict[str, Any]:
        return {
            "params": groups[name],
            "lr": rates[name],
            "rate_name": name,
            "stable_lr": rates[name],
            **extra,
        }

    normuonh = NorMuonH(
        [make_group(name, hyperball=is_hyperball_group(name)) for name in OPTIMIZER_GROUPS[0]],
        lr=budget,
        compile=compile,
        compile_mode=compile_mode,
        bf16_ns=bf16_ns,
        momentum_dtype=momentum_dtype,
    )
    nadam = NAdam(
        [make_group(name) for name in OPTIMIZER_GROUPS[1]],
        lr=lr,
        compile=compile,
        compile_mode=compile_mode,
    )
    if materialize:
        normuonh.materialize()
        nadam.materialize()
    return [normuonh, nadam]


def apply_schedule(
    optimizers: list[torch.optim.Optimizer],
    schedule: WSDSchedule,
    step: int,
) -> dict[str, float]:
    """Set every parameter group's ``lr`` from the shared WSD multiplier at 1-indexed ``step``."""
    mult = schedule.multiplier(step)
    rates: dict[str, float] = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            rate = float(group["stable_lr"]) * mult
            group["lr"] = rate
            rates[str(group["rate_name"])] = rate
    return rates
