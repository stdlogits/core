"""Tests for sprout.gdn_ops (recurrences, state caching, L2 norm backward, causal conv)."""

from __future__ import annotations

import pytest
import torch

from sprout.gdn_ops import (
    _L2NormFn,
    causal_depthwise_conv,
    causal_depthwise_conv_stateful,
    causal_mask,
    fused_qkv_conv_silu_l2norm,
    gdn_decay,
    gdn_recurrence,
    gdn_recurrence_sequential,
    gdn_recurrence_wy,
    gdn_tril_mask,
    gdn_wy_precompute,
    gdn_wy_query,
    l2norm,
    rms_normalize,
)


def _sample_gdn_inputs(
    *,
    B: int = 2,
    H: int = 3,
    T: int = 16,
    D_k: int = 8,
    D_v: int | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dv = D_k if D_v is None else D_v
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((B, H, T, D_k), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, D_k), generator=gen, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    q = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * (D_k**-0.5)
    v = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64)
    decay = -torch.rand((B, H, T), generator=gen, dtype=torch.float64) * 0.4
    beta = 2.0 * torch.sigmoid(torch.randn((B, H, T), generator=gen, dtype=torch.float64))
    dev = torch.device(device)
    return (
        q.to(device=dev, dtype=dtype),
        k.to(device=dev, dtype=dtype),
        v.to(device=dev, dtype=dtype),
        decay.to(device=dev, dtype=dtype),
        beta.to(device=dev, dtype=dtype),
    )


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("T", [12, 70])
def test_wy_matches_sequential_across_dtypes_and_chunks(dtype: torch.dtype, atol: float, T: int) -> None:
    q, k, v, decay, beta = _sample_gdn_inputs(B=2, H=2, T=T, D_k=8, D_v=8, dtype=dtype, seed=42)
    out_wy, st_wy = gdn_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_seq, st_seq = gdn_recurrence_sequential(q, k, v, decay.exp(), beta, output_final_state=True)

    assert out_wy.shape == (2, T, 2, 8)
    assert out_wy.dtype == dtype
    assert st_wy is not None and st_seq is not None
    assert torch.allclose(out_wy.float(), out_seq.float(), atol=atol, rtol=atol)
    assert torch.allclose(st_wy.float(), st_seq.float(), atol=atol, rtol=atol)


def test_wy_matches_sequential_nonsquare_and_last_only() -> None:
    q, k, v, decay, beta = _sample_gdn_inputs(B=2, H=3, T=72, D_k=6, D_v=10, dtype=torch.float64, seed=7)
    out_full, st_full = gdn_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_last, st_last = gdn_recurrence_wy(q, k, v, decay, beta, last_only=True, output_final_state=True)
    out_seq, st_seq = gdn_recurrence_sequential(q, k, v, decay.exp(), beta, last_only=True, output_final_state=True)

    assert out_last.shape == (2, 1, 3, 10)
    assert st_full is not None and st_last is not None and st_seq is not None
    assert torch.allclose(out_last, out_full[:, -1:], atol=1e-11)
    assert torch.allclose(out_last, out_seq, atol=1e-11)
    assert torch.allclose(st_full, st_last, atol=1e-11)
    assert torch.allclose(st_last, st_seq, atol=1e-11)


def test_initial_state_and_output_final_state_equivalence() -> None:
    T1, T2 = 17, 13
    q, k, v, decay, beta = _sample_gdn_inputs(B=2, H=2, T=T1 + T2, D_k=8, D_v=6, dtype=torch.float64, seed=11)

    full_out, full_st = gdn_recurrence(
        q, k, v, None, beta, decay_h=decay, output_final_state=True, allow_fla=False
    )
    assert full_st is not None

    # Split into two chunks via WY recurrence.
    o1, st1 = gdn_recurrence_wy(
        q[:, :, :T1], k[:, :, :T1], v[:, :, :T1], decay[:, :, :T1], beta[:, :, :T1], output_final_state=True
    )
    assert st1 is not None
    o2, st2 = gdn_recurrence_wy(
        q[:, :, T1:],
        k[:, :, T1:],
        v[:, :, T1:],
        decay[:, :, T1:],
        beta[:, :, T1:],
        initial_state=st1,
        output_final_state=True,
    )
    assert st2 is not None
    assert torch.allclose(torch.cat([o1, o2], dim=1), full_out, atol=1e-11)
    assert torch.allclose(st2, full_st, atol=1e-11)

    # Token-by-token decode via unified gdn_recurrence dispatcher.
    state: torch.Tensor | None = None
    step_outs: list[torch.Tensor] = []
    for t in range(T1 + T2):
        ot, state = gdn_recurrence(
            q[:, :, t : t + 1],
            k[:, :, t : t + 1],
            v[:, :, t : t + 1],
            None,
            beta[:, :, t : t + 1],
            decay_h=decay[:, :, t : t + 1],
            initial_state=state,
            output_final_state=True,
            allow_fla=False,
        )
        step_outs.append(ot)
    assert state is not None
    assert torch.allclose(torch.cat(step_outs, dim=1), full_out, atol=1e-11)
    assert torch.allclose(state, full_st, atol=1e-11)


def test_wy_precompute_and_query_equivalence() -> None:
    q, k, v, decay, beta = _sample_gdn_inputs(B=2, H=2, T=70, D_k=8, D_v=8, dtype=torch.float64, seed=19)
    init = torch.randn((2, 2, 8, 8), dtype=torch.float64) * 0.2
    out_ref, _ = gdn_recurrence_wy(q, k, v, decay, beta, initial_state=init)
    cache = gdn_wy_precompute(k, v, decay, beta, initial_state=init)
    out_cached = gdn_wy_query(q, cache)
    out_last = gdn_wy_query(q, cache, last_only=True)

    assert torch.allclose(out_cached, out_ref, atol=1e-11)
    assert torch.allclose(out_last, out_ref[:, -1:], atol=1e-11)


def test_l2norm_custom_backward_matches_autograd() -> None:
    x = torch.randn((3, 5, 8), dtype=torch.float64, requires_grad=True)
    eps = 1e-6
    assert torch.autograd.gradcheck(lambda t: _L2NormFn.apply(t, eps), (x,), eps=1e-6, atol=1e-8)

    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = x_ref * torch.rsqrt(x_ref.square().sum(dim=-1, keepdim=True) + eps)
    y_fn = _L2NormFn.apply(x, eps)
    assert isinstance(y_fn, torch.Tensor)
    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_fn.backward(grad_out)
    assert x.grad is not None and x_ref.grad is not None
    assert torch.allclose(y_fn, y_ref, atol=1e-12)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-12)

    # Also check l2norm helper preserves dtypes.
    x_bf16 = torch.randn((2, 4, 8), dtype=torch.bfloat16)
    assert l2norm(x_bf16).dtype == torch.bfloat16
    assert rms_normalize(x_bf16).dtype == torch.bfloat16


def test_causal_depthwise_conv_and_stateful_parity() -> None:
    gen = torch.Generator().manual_seed(23)
    B, T, C, K = 2, 11, 12, 4
    x = torch.randn((B, T, C), generator=gen, dtype=torch.float64)
    w = torch.randn((C, K), generator=gen, dtype=torch.float64)

    y_ref = causal_depthwise_conv(x, w)
    # Check grad-enabled path matches no-grad path.
    x_req = x.clone().requires_grad_(True)
    y_grad = causal_depthwise_conv(x_req, w)
    assert torch.allclose(y_grad, y_ref, atol=1e-12)
    y_grad.sum().backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()

    # Check stateful split vs full sequence.
    y1, st1 = causal_depthwise_conv_stateful(x[:, :5], w, update_state=True)
    y2, st2 = causal_depthwise_conv_stateful(x[:, 5:8], w, conv_state=st1, update_state=True)
    y3, _ = causal_depthwise_conv_stateful(x[:, 8:], w, conv_state=st2, update_state=False)
    assert torch.allclose(torch.cat([y1, y2, y3], dim=1), y_ref, atol=1e-12)


def test_fused_qkv_conv_silu_l2norm_and_decay_and_masks() -> None:
    gen = torch.Generator().manual_seed(29)
    B, T, H, D, K = 2, 10, 3, 4, 4
    d = H * D
    qkv = torch.randn((B, T, 3 * d), generator=gen, dtype=torch.float64)
    w = torch.randn((3 * d, K), generator=gen, dtype=torch.float64)
    q, k, v = fused_qkv_conv_silu_l2norm(qkv, w, n_heads=H, head_dim=D)
    assert q.shape == (B, T, H, D)
    assert k.shape == (B, T, H, D)
    assert v.shape == (B, T, H, D)
    assert torch.allclose(q.norm(dim=-1), torch.ones((B, T, H), dtype=torch.float64), atol=1e-3)
    assert torch.allclose(k.norm(dim=-1), torch.ones((B, T, H), dtype=torch.float64), atol=1e-3)

    raw_a = torch.randn((B, T, H), dtype=torch.float64)
    A_log = torch.zeros(H, dtype=torch.float64)
    dt_bias = torch.zeros(H, dtype=torch.float64)
    g = gdn_decay(raw_a, A_log, dt_bias)
    assert g.shape == (B, T, H)
    assert (g <= 0).all()

    cm = causal_mask(6, torch.device("cpu"))
    assert cm.shape == (6, 6)
    assert cm.data_ptr() == causal_mask(6, torch.device("cpu")).data_ptr()
    assert cm.dtype == torch.bool and not cm[2, 2] and cm[2, 3]
    tm = gdn_tril_mask(6, torch.device("cpu"), torch.float32)
    assert tm.shape == (6, 6)
    assert tm.data_ptr() == gdn_tril_mask(6, torch.device("cpu"), torch.float32).data_ptr()
    assert tm[2, 2] == 1.0 and tm[2, 3] == 0.0

    # Mask caches stay bounded to one max-size tensor per (device, dtype).
    from sprout.gdn_ops import _CAUSAL_MASK_CACHE, _GDN_TRIL_CACHE

    cpu = torch.device("cpu")
    for sz in (5, 13, 7, 29, 4):
        c = causal_mask(sz, cpu)
        assert c.shape == (sz, sz)
        t = gdn_tril_mask(sz, cpu, torch.float32)
        assert t.shape == (sz, sz)
    assert sum(1 for dev in _CAUSAL_MASK_CACHE if dev == cpu) == 1
    assert sum(1 for k in _GDN_TRIL_CACHE if k == (cpu, torch.float32)) == 1


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_gdn_ops_mps_parity_and_l2norm_backward() -> None:
    dev = torch.device("mps")
    q, k, v, decay, beta = _sample_gdn_inputs(B=2, H=2, T=20, D_k=8, D_v=8, dtype=torch.float32, device=dev, seed=5)
    out_wy, st_wy = gdn_recurrence_wy(q, k, v, decay, beta, output_final_state=True)
    out_seq, st_seq = gdn_recurrence_sequential(q, k, v, decay.exp(), beta, output_final_state=True)
    assert st_wy is not None and st_seq is not None
    assert torch.allclose(out_wy.cpu(), out_seq.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(st_wy.cpu(), st_seq.cpu(), atol=1e-4, rtol=1e-4)

    x_mps = torch.randn((2, 4, 8), device=dev, dtype=torch.float32, requires_grad=True)
    x_cpu = x_mps.detach().cpu().clone().requires_grad_(True)
    y_mps = l2norm(x_mps)
    y_cpu = l2norm(x_cpu)
    grad_out = torch.randn((2, 4, 8), dtype=torch.float32)
    y_mps.backward(grad_out.to(dev))
    y_cpu.backward(grad_out)
    assert x_mps.grad is not None and x_cpu.grad is not None
    assert torch.allclose(y_mps.cpu(), y_cpu, atol=1e-5)
    assert torch.allclose(x_mps.grad.cpu(), x_cpu.grad, atol=1e-5)


def test_fla_gdn_recurrence_kwarg_probing_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sprout.gdn_ops as gdn_mod

    B, H, D = 2, 3, 8
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_chunk_full(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        state_v_first: bool = False,
        disable_recompute: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        calls.append(
            (
                "chunk_full",
                {
                    "A_log_dtype": None if A_log is None else A_log.dtype,
                    "dt_bias_dtype": None if dt_bias is None else dt_bias.dtype,
                    "use_gate_in_kernel": use_gate_in_kernel,
                    "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
                    "allow_neg_eigval": allow_neg_eigval,
                    "state_v_first": state_v_first,
                    "disable_recompute": disable_recompute,
                },
            )
        )
        return v, None

    def fake_rec_fork(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        state_v_first: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Intentionally does NOT accept disable_recompute (matching pinned FLA fork).
        calls.append(
            (
                "rec_fork",
                {
                    "A_log_dtype": None if A_log is None else A_log.dtype,
                    "dt_bias_dtype": None if dt_bias is None else dt_bias.dtype,
                    "use_gate_in_kernel": use_gate_in_kernel,
                    "state_v_first": state_v_first,
                },
            )
        )
        return v, None

    def fake_chunk_no_extras(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Has neg_eig/beta_sigmoid, lacks state_v_first, disable_recompute, use_gate_in_kernel.
        calls.append(("chunk_no_extras", {"g_dtype": g.dtype, "beta_dtype": beta.dtype}))
        return v, None

    def fake_upstream(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        calls.append(("upstream", {"g_dtype": g.dtype, "beta_max": float(beta.max().item())}))
        return v, None

    def _call(
        T: int,
        *,
        output_final_state: bool = False,
        b_logits: torch.Tensor | None = None,
    ) -> None:
        gdn_mod.fla_gdn_recurrence(
            q=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            k=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            v=torch.randn((B, T, H, D), dtype=torch.bfloat16),
            scale=D**-0.5,
            b_logits=(
                torch.randn((B, T, H), dtype=torch.bfloat16) if b_logits is None else b_logits
            ),
            raw_decay=torch.randn((B, T, H), dtype=torch.bfloat16),
            A_log=torch.zeros(H, dtype=torch.bfloat16),
            dt_bias=torch.zeros(H, dtype=torch.bfloat16),
            output_final_state=output_final_state,
        )

    # 1. Pinned fork: T=80 -> chunk_full with FP32 A_log/dt_bias, state_v_first, disable_recompute.
    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", fake_chunk_full)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", fake_rec_fork)
    _call(80)
    assert calls[-1][0] == "chunk_full"
    assert calls[-1][1]["A_log_dtype"] == torch.float32
    assert calls[-1][1]["dt_bias_dtype"] == torch.float32
    assert calls[-1][1]["use_gate_in_kernel"] is True
    assert calls[-1][1]["state_v_first"] is False
    assert calls[-1][1]["disable_recompute"] is False

    # 2. T <= 16 dispatches to _fla_rec_gdn ONLY under no_grad; under grad it MUST use chunk!
    with torch.no_grad():
        _call(8)
    assert calls[-1][0] == "rec_fork"
    assert calls[-1][1]["A_log_dtype"] == torch.float32
    with torch.enable_grad():
        for short_t in (1, 8, 16):
            _call(short_t)
            assert calls[-1][0] == "chunk_full", f"T={short_t} must not dispatch to rec under grad"

    # 3. output_final_state=True and T <= 64 dispatches to rec under no_grad, chunk under grad.
    with torch.no_grad():
        _call(32, output_final_state=True)
    assert calls[-1][0] == "rec_fork"
    with torch.enable_grad():
        _call(32, output_final_state=True)
    assert calls[-1][0] == "chunk_full"

    # 4. Chunk function lacking state_v_first / disable_recompute must not receive them.
    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", fake_chunk_no_extras)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", None)
    _call(32)
    assert calls[-1][0] == "chunk_no_extras"
    assert calls[-1][1]["g_dtype"] == torch.float32

    # 5. Upstream FLA fallback computes beta = 2 * sigmoid(b_logits) and omits custom kwargs.
    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", fake_upstream)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", fake_upstream)
    _call(12, b_logits=torch.full((B, 12, H), 4.0, dtype=torch.bfloat16))
    assert calls[-1][0] == "upstream"
    assert float(calls[-1][1]["beta_max"]) > 1.9  # type: ignore[arg-type]


def test_fla_chunk_gdn_kwargs_gate_in_kernel_probing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Custom FLA fork forwards use_gate_in_kernel via **kwargs; upstream FLA must not false-positive."""
    import functools

    import sprout.gdn_ops as gdn_mod

    fork_calls: list[dict[str, object]] = []
    upstream_calls: list[dict[str, object]] = []

    fork_ns: dict[str, object] = {"functools": functools, "fork_calls": fork_calls}
    exec(
        """
class ChunkGatedDeltaRuleFunction:
    @staticmethod
    def forward(ctx, q, k, v, g, beta, scale, use_gate_in_kernel=False, A_log=None, dt_bias=None):
        return v, None

def _wrap(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapped

@_wrap
def chunk_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    **kwargs,
):
    fork_calls.append(dict(kwargs))
    return v, None
""",
        fork_ns,
    )

    upstream_ns: dict[str, object] = {"functools": functools, "upstream_calls": upstream_calls}
    exec(
        """
class ChunkGatedDeltaRuleFunction:
    @staticmethod
    def forward(ctx, q, k, v, g, beta, scale):
        return v, None

def _wrap(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapped

@_wrap
def chunk_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False, **kwargs,
):
    upstream_calls.append({"kwargs": dict(kwargs), "g_dtype": g.dtype})
    return v, None
""",
        upstream_ns,
    )

    chunk_fork = fork_ns["chunk_gated_delta_rule"]
    chunk_upstream = upstream_ns["chunk_gated_delta_rule"]

    assert gdn_mod._fn_has_gate_in_kernel(chunk_fork) is True
    assert gdn_mod._fn_has_gate_in_kernel(chunk_upstream) is False

    B, T, H, D = 2, 32, 3, 8
    q = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    k = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    v = torch.randn((B, T, H, D), dtype=torch.bfloat16)
    b_logits = torch.randn((B, T, H), dtype=torch.bfloat16)
    raw_decay = torch.randn((B, T, H), dtype=torch.bfloat16)
    A_log = torch.zeros(H, dtype=torch.bfloat16)
    dt_bias = torch.zeros(H, dtype=torch.bfloat16)

    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", chunk_fork)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", None)
    gdn_mod.fla_gdn_recurrence(
        q=q, k=k, v=v, scale=D**-0.5, b_logits=b_logits, raw_decay=raw_decay, A_log=A_log, dt_bias=dt_bias
    )
    assert fork_calls[-1]["use_gate_in_kernel"] is True
    assert isinstance(fork_calls[-1]["A_log"], torch.Tensor)
    assert fork_calls[-1]["A_log"].dtype == torch.float32
    assert isinstance(fork_calls[-1]["dt_bias"], torch.Tensor)
    assert fork_calls[-1]["dt_bias"].dtype == torch.float32

    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", chunk_upstream)
    gdn_mod.fla_gdn_recurrence(
        q=q, k=k, v=v, scale=D**-0.5, b_logits=b_logits, raw_decay=raw_decay, A_log=A_log, dt_bias=dt_bias
    )
    assert upstream_calls[-1]["kwargs"] == {}
    assert upstream_calls[-1]["g_dtype"] == torch.float32


def test_fla_gdn_recurrence_state_param_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """FLA dispatch must never silently drop initial_state or output_final_state."""
    import sprout.gdn_ops as gdn_mod

    def chunk_no_state(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return v, None

    def rec_with_state(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return v, initial_state

    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", chunk_no_state)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", rec_with_state)
    monkeypatch.setattr(gdn_mod, "should_use_fla_gdn", lambda dev, T, D: True)

    B, H, T, D = 1, 2, 8, 8
    q, k, v, decay, beta = _sample_gdn_inputs(B=B, H=H, T=T, D_k=D, D_v=D, dtype=torch.float32, seed=9)
    s0 = torch.randn((B, H, D, D), dtype=torch.float32)

    # Direct fla_gdn_recurrence under grad selects chunk_no_state and must raise instead of silently dropping state.
    with torch.enable_grad(), pytest.raises(ValueError, match="initial_state"):
        gdn_mod.fla_gdn_recurrence(
            q=q.transpose(1, 2),
            k=k.transpose(1, 2),
            v=v.transpose(1, 2),
            scale=1.0,
            beta=beta.transpose(1, 2),
            decay=decay.transpose(1, 2),
            initial_state=s0,
        )
    with torch.enable_grad(), pytest.raises(ValueError, match="output_final_state"):
        gdn_mod.fla_gdn_recurrence(
            q=q.transpose(1, 2),
            k=k.transpose(1, 2),
            v=v.transpose(1, 2),
            scale=1.0,
            beta=beta.transpose(1, 2),
            decay=decay.transpose(1, 2),
            output_final_state=True,
        )

    # High-level gdn_recurrence under grad must fall back to pure-PyTorch WY (exact match) rather than calling chunk_no_state.
    with torch.enable_grad():
        out_got, st_got = gdn_mod.gdn_recurrence(
            q, k, v, None, beta, decay_h=decay, initial_state=s0, output_final_state=True, allow_fla=True
        )
        out_ref, st_ref = gdn_mod.gdn_recurrence(
            q, k, v, None, beta, decay_h=decay, initial_state=s0, output_final_state=True, allow_fla=False
        )
    assert st_got is not None and st_ref is not None
    assert torch.allclose(out_got, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(st_got, st_ref, atol=1e-5, rtol=1e-5)
