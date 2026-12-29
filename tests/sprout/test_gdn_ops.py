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


def test_causal_depthwise_conv_zero_tap_gradients_and_compile() -> None:
    import torch.nn.functional as F

    torch.manual_seed(101)
    B, T, C, K = 2, 10, 6, 4
    for x_req in (False, True):
        x = torch.randn((B, T, C), dtype=torch.float64, requires_grad=x_req)
        w = torch.zeros((C, K), dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            w[:, -1] = 1.0

        x_ref = x.detach().clone().requires_grad_(x_req)
        w_ref = w.detach().clone().requires_grad_(True)

        y = causal_depthwise_conv(x, w)
        y_ref = F.conv1d(x_ref.transpose(1, 2), w_ref.unsqueeze(1), padding=K - 1, groups=C)[
            :, :, :T
        ].transpose(1, 2)
        g_out = torch.randn_like(y)
        y.backward(g_out)
        y_ref.backward(g_out)

        assert torch.allclose(y, y_ref, atol=1e-12)
        assert w.grad is not None and w_ref.grad is not None
        assert w.grad[:, :-1].abs().max().item() > 0.1
        assert torch.allclose(w.grad, w_ref.grad, atol=1e-12)
        if x_req:
            assert x.grad is not None and x_ref.grad is not None
            assert torch.allclose(x.grad, x_ref.grad, atol=1e-12)

    # CPU causal_depthwise_conv must trace with 0 Dynamo graph breaks.
    x_c = torch.randn((2, 8, 6), dtype=torch.float32)
    w_c = torch.randn((6, 4), dtype=torch.float32)
    exp = torch._dynamo.explain(causal_depthwise_conv)(x_c, w_c)
    assert exp.graph_break_count == 0


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 1e-6), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("T", [1, 7])
@pytest.mark.parametrize("K", [1, 4])
def test_causal_depthwise_conv_stateful_cpu_fast_paths_match_conv1d(
    dtype: torch.dtype, atol: float, T: int, K: int
) -> None:
    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(202 + T * 10 + K)
    B, C = 2, 12
    x = torch.randn((B, T, C), generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn((C, K), generator=gen, dtype=torch.float64).to(dtype)
    st0 = torch.randn((B, C, K), generator=gen, dtype=torch.float64).to(dtype)

    for prev in (None, st0):
        x_req = x.detach().clone().requires_grad_(dtype != torch.bfloat16)
        w_req = w.detach().clone().requires_grad_(dtype != torch.bfloat16)
        out, new_st = causal_depthwise_conv_stateful(x_req, w_req, conv_state=prev, update_state=True)
        out_ng, new_st_ng = causal_depthwise_conv_stateful(x, w, conv_state=prev, update_state=True)

        # Reference via F.conv1d.
        xt = x.transpose(1, 2)
        if K > 1:
            comb = torch.cat((prev[:, :, -(K - 1) :], xt), dim=-1) if prev is not None else F.pad(xt, (K - 1, 0))
        else:
            comb = xt
        ref_out = F.conv1d(comb.float() if dtype == torch.bfloat16 else comb, (w.float() if dtype == torch.bfloat16 else w).unsqueeze(1), groups=C).transpose(1, 2).to(dtype)
        ref_st = comb[:, :, -K:] if comb.shape[-1] >= K else F.pad(comb, (K - comb.shape[-1], 0))

        assert out.is_contiguous() and out_ng.is_contiguous()
        assert torch.allclose(out.float(), ref_out.float(), atol=atol, rtol=atol)
        assert torch.allclose(out_ng.float(), ref_out.float(), atol=atol, rtol=atol)
        assert new_st is not None and new_st_ng is not None
        assert torch.equal(new_st, ref_st)
        assert torch.equal(new_st_ng, ref_st)
        if dtype != torch.bfloat16:
            out.sum().backward()
            assert x_req.grad is not None and w_req.grad is not None
            assert torch.isfinite(x_req.grad).all() and torch.isfinite(w_req.grad).all()


def test_gdn_recurrence_t1_fast_path_scale_and_initial_state_contiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.gdn_ops as gdn_mod

    # 1. T==1 fast path (rep=1 and GVA rep=2, with/without initial_state, grad & no_grad).
    for H_k, H_v in ((2, 2), (2, 4)):
        gen = torch.Generator().manual_seed(303 + H_v)
        B, D_k, D_v = 2, 6, 8
        q = torch.randn((B, H_k, 1, D_k), generator=gen, dtype=torch.float64)
        k = torch.randn((B, H_k, 1, D_k), generator=gen, dtype=torch.float64)
        v = torch.randn((B, H_v, 1, D_v), generator=gen, dtype=torch.float64)
        alpha = torch.rand((B, H_v, 1), generator=gen, dtype=torch.float64) * 0.5 + 0.4
        beta = torch.rand((B, H_v, 1), generator=gen, dtype=torch.float64) * 1.5
        s0 = torch.randn((B, H_v, D_k, D_v), generator=gen, dtype=torch.float64)
        scale = D_k**-0.5

        for init in (None, s0):
            # Reference via manual 1-step delta rule.
            rep = H_v // H_k
            k_exp = k.repeat_interleave(rep, dim=1)
            q_exp = q.repeat_interleave(rep, dim=1) * scale
            st_ref = torch.zeros((B, H_v, D_k, D_v), dtype=torch.float64) if init is None else init.clone()
            st_ref = st_ref * alpha.unsqueeze(-1)
            res = v[:, :, 0, :] - torch.einsum("bhd,bhde->bhe", k_exp[:, :, 0, :], st_ref)
            st_ref = st_ref + torch.einsum("bhd,bhe->bhde", beta[:, :, 0:1] * k_exp[:, :, 0, :], res)
            out_ref = torch.einsum("bhd,bhde->bhe", q_exp[:, :, 0, :], st_ref).unsqueeze(1)

            with torch.no_grad():
                out_ng, st_ng = gdn_recurrence_sequential(
                    q, k, v, alpha, beta, scale=scale, initial_state=init, output_final_state=True
                )
            assert st_ng is not None
            assert torch.allclose(out_ng, out_ref, atol=1e-12)
            assert torch.allclose(st_ng, st_ref, atol=1e-12)
            # initial_state must not be mutated in-place.
            if init is not None:
                assert torch.equal(init, s0)

            q_g = q.clone().requires_grad_(True)
            out_g, st_g = gdn_recurrence_sequential(
                q_g, k, v, alpha, beta, scale=scale, initial_state=init, output_final_state=True
            )
            assert st_g is not None
            assert torch.allclose(out_g, out_ref, atol=1e-12)
            (out_g.sum() + st_g.sum()).backward()
            assert q_g.grad is not None and torch.isfinite(q_g.grad).all()

    # 2. gdn_recurrence scale= matches pre-scaled q_h on WY and forwards scale + contiguous initial_state to FLA.
    q2, k2, v2, decay2, beta2 = _sample_gdn_inputs(B=2, H=2, T=70, D_k=8, D_v=6, dtype=torch.float64, seed=404)
    sc = 8**-0.5
    o_pre, s_pre = gdn_recurrence(q2 * sc, k2, v2, None, beta2, decay_h=decay2, output_final_state=True, allow_fla=False)
    o_sc, s_sc = gdn_recurrence(q2, k2, v2, None, beta2, scale=sc, decay_h=decay2, output_final_state=True, allow_fla=False)
    assert s_pre is not None and s_sc is not None
    assert torch.allclose(o_sc, o_pre, atol=1e-12)
    assert torch.allclose(s_sc, s_pre, atol=1e-12)

    seen_fla: dict[str, object] = {}

    def fake_chunk(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float = 1.0,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seen_fla["scale"] = scale
        seen_fla["init_contig"] = None if initial_state is None else initial_state.is_contiguous()
        return v, initial_state

    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", fake_chunk)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", None)
    monkeypatch.setattr(gdn_mod, "should_use_fla_gdn", lambda _dev, _t, _d: True)
    non_contig_init = torch.randn((2, 2, 6, 8), dtype=torch.float32).transpose(-1, -2)
    assert not non_contig_init.is_contiguous()
    gdn_mod.gdn_recurrence(
        q2.float(),
        k2.float(),
        v2.float(),
        None,
        beta2.float(),
        scale=sc,
        decay_h=decay2.float(),
        initial_state=non_contig_init,
        output_final_state=True,
        allow_fla=True,
    )
    assert seen_fla["scale"] == sc
    assert seen_fla["init_contig"] is True


@pytest.mark.parametrize("H_k,H_v", [(2, 2), (2, 4)])
def test_gdn_recurrence_sequential_t1_noncontiguous_and_inplace_state(H_k: int, H_v: int) -> None:
    torch.manual_seed(81)
    B, T, D_k, D_v = 2, 1, 6, 10
    q = torch.randn((B, H_k, T, D_k), dtype=torch.float32)
    k = l2norm(torch.randn((B, H_k, T, D_k), dtype=torch.float32))
    v = torch.randn((B, H_v, T, D_v), dtype=torch.float32)
    alpha = torch.rand((B, H_v, T), dtype=torch.float32) * 0.5 + 0.4
    beta = torch.rand((B, H_v, T), dtype=torch.float32) * 1.5

    # Non-contiguous initial_state (transpose(0, 1)) must not crash for T == 1 GVA under no_grad.
    init_nc = torch.randn((H_v, B, D_k, D_v), dtype=torch.float32).transpose(0, 1)
    assert not init_nc.is_contiguous()
    init_c = init_nc.contiguous().clone()

    with torch.no_grad():
        o_ref, s_ref = gdn_recurrence_sequential(
            q, k, v, alpha, beta, scale=D_k**-0.5, initial_state=init_c, output_final_state=True
        )
        o_nc, s_nc = gdn_recurrence_sequential(
            q, k, v, alpha, beta, scale=D_k**-0.5, initial_state=init_nc, output_final_state=True
        )
        assert s_ref is not None and s_nc is not None
        assert torch.allclose(o_nc, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(s_nc, s_ref, atol=1e-6, rtol=1e-6)

        # inplace_state=True updates contiguous initial_state in-place with exact parity.
        init_ip = init_c.clone()
        orig_ptr = init_ip.data_ptr()
        o_ip, s_ip = gdn_recurrence(
            q,
            k,
            v,
            alpha,
            beta,
            scale=D_k**-0.5,
            initial_state=init_ip,
            output_final_state=True,
            allow_fla=False,
            inplace_state=True,
        )
        assert s_ip is not None
        assert s_ip.data_ptr() == orig_ptr
        assert torch.allclose(o_ip, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(init_ip, s_ref, atol=1e-6, rtol=1e-6)

        # inplace_state=True with non-contiguous initial_state falls back cleanly without crashing.
        o_nc_ip, s_nc_ip = gdn_recurrence_sequential(
            q,
            k,
            v,
            alpha,
            beta,
            scale=D_k**-0.5,
            initial_state=init_nc,
            output_final_state=True,
            inplace_state=True,
        )
        assert s_nc_ip is not None
        assert torch.allclose(o_nc_ip, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(s_nc_ip, s_ref, atol=1e-6, rtol=1e-6)

    # inference_mode initial_state continued under no_grad with inplace_state=True falls back cleanly.
    with torch.inference_mode():
        init_inf = init_c.clone()
    assert init_inf.is_inference()
    with torch.no_grad():
        o_inf_ng, s_inf_ng = gdn_recurrence_sequential(
            q,
            k,
            v,
            alpha,
            beta,
            scale=D_k**-0.5,
            initial_state=init_inf,
            output_final_state=True,
            inplace_state=True,
        )
        assert s_inf_ng is not None
        assert not s_inf_ng.is_inference()
        assert s_inf_ng.data_ptr() != init_inf.data_ptr()
        assert torch.equal(init_inf, init_c)
        assert torch.allclose(o_inf_ng, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(s_inf_ng, s_ref, atol=1e-6, rtol=1e-6)

    # Staying inside inference_mode still updates inference initial_state in-place.
    with torch.inference_mode():
        init_inf2 = init_c.clone()
        inf2_ptr = init_inf2.data_ptr()
        o_inf_in, s_inf_in = gdn_recurrence_sequential(
            q,
            k,
            v,
            alpha,
            beta,
            scale=D_k**-0.5,
            initial_state=init_inf2,
            output_final_state=True,
            inplace_state=True,
        )
        assert s_inf_in is not None
        assert s_inf_in.data_ptr() == inf2_ptr
        assert torch.allclose(o_inf_in, o_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(init_inf2, s_ref, atol=1e-6, rtol=1e-6)


def test_causal_depthwise_conv_stateful_noncontiguous_and_gdn_decay_compile_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.gdn_ops as gdn_mod

    torch.manual_seed(82)
    x = torch.randn((2, 7, 12), dtype=torch.bfloat16)
    w = torch.randn((12, 1, 4), dtype=torch.bfloat16)
    st = torch.randn((2, 12, 4), dtype=torch.bfloat16)
    y_c, s_c = causal_depthwise_conv_stateful(x, w, st, update_state=True, contiguous=True)
    y_nc, s_nc = causal_depthwise_conv_stateful(x, w, st, update_state=True, contiguous=False)
    assert s_c is not None and s_nc is not None
    assert torch.equal(y_c, y_nc)
    assert torch.equal(s_c, s_nc)

    # gdn_decay must skip _fla_gate_call when torch.compiler.is_compiling() is True.
    fla_called = False

    def spy_fla_gate(*_args: object, **_kwargs: object) -> torch.Tensor:
        nonlocal fla_called
        fla_called = True
        raise AssertionError("_fla_gate_call must not run while compiling")

    monkeypatch.setattr(gdn_mod, "_fla_fused_gdn_gate", spy_fla_gate)
    monkeypatch.setattr(gdn_mod, "_FLA_LOADED", True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    raw_a = torch.randn((2, 4, 3), dtype=torch.float32)
    a_log = torch.randn((3,), dtype=torch.float32)
    dt_bias = torch.randn((3,), dtype=torch.float32)
    out = gdn_decay(raw_a, a_log, dt_bias)
    assert not fla_called
    assert out.shape == (2, 4, 3) and (out <= 0.0).all()


def test_gdn_chunk_parallel_wy_amp_edges_and_fla_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sprout.gdn_ops as gdn_mod
    from sprout import GDNWYCache, l2norm

    torch.manual_seed(901)
    # 1. Exact FP64 multi-chunk UT/WY parity (with/without initial_state, GVA, non-square, last_only).
    for rep, D_k, D_v, T, cs in ((1, 8, 8, 130, 64), (2, 6, 10, 70, 16), (2, 8, 6, 12, 16)):
        B, H_k = 2, 2
        H_v = H_k * rep
        q = l2norm(torch.randn(B, H_k, T, D_k, dtype=torch.float64))
        k = l2norm(torch.randn(B, H_k, T, D_k, dtype=torch.float64))
        v = torch.randn(B, H_v, T, D_v, dtype=torch.float64)
        g = -torch.rand(B, H_v, T, dtype=torch.float64) * 0.3
        b = 2.0 * torch.sigmoid(torch.randn(B, H_v, T, dtype=torch.float64))
        st0 = torch.randn(B, H_v, D_k, D_v, dtype=torch.float64) * 0.2
        for init_st in (None, st0):
            for lo in (False, True):
                o_wy, s_wy = gdn_recurrence_wy(
                    q, k, v, g, b, initial_state=init_st, last_only=lo, output_final_state=True, chunk_size=cs
                )
                o_sq, s_sq = gdn_recurrence_sequential(
                    q, k, v, g.exp(), b, initial_state=init_st, last_only=lo, output_final_state=True
                )
                assert s_wy is not None and s_sq is not None
                assert torch.allclose(o_wy, o_sq, atol=1e-10, rtol=1e-10)
                assert torch.allclose(s_wy, s_sq, atol=1e-10, rtol=1e-10)

                cache = gdn_wy_precompute(k, v, g, b, initial_state=init_st, last_only=lo, chunk_size=cs)
                assert isinstance(cache, GDNWYCache)
                o_q = gdn_wy_query(q, cache, last_only=lo)
                assert torch.allclose(o_q, o_sq, atol=1e-10, rtol=1e-10)

    # 2. AMP autocast must not downcast FP32 GDN recurrences or T=1 final_state dtype.
    q32 = l2norm(torch.randn(2, 2, 64, 16))
    k32 = l2norm(torch.randn(2, 2, 64, 16))
    v32 = torch.randn(2, 4, 64, 16)
    g32 = -torch.rand(2, 4, 64) * 0.2
    b32 = torch.rand(2, 4, 64) * 1.8
    st32 = torch.randn(2, 4, 16, 16)
    o_ref, s_ref = gdn_recurrence_wy(q32, k32, v32, g32, b32, initial_state=st32, output_final_state=True, chunk_size=16)
    assert s_ref is not None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o_ac, s_ac = gdn_recurrence_wy(q32, k32, v32, g32, b32, initial_state=st32, output_final_state=True, chunk_size=16)
        _, st_t1 = gdn_recurrence_sequential(
            q32[:, :, :1], k32[:, :, :1], v32[:, :, :1], g32[:, :, :1].exp(), b32[:, :, :1], output_final_state=True
        )
    assert s_ac is not None and st_t1 is not None
    assert torch.allclose(o_ac, o_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(s_ac, s_ref, atol=1e-6, rtol=1e-6)
    assert st_t1.dtype == torch.float32

    # 3. Empty T == 0 / B == 0, invalid chunk_size, last_only cache mismatch, inference_mode -> autograd.
    q0 = torch.randn(2, 2, 0, 8)
    v0 = torch.randn(2, 4, 0, 6)
    g0 = torch.randn(2, 4, 0)
    b0 = torch.randn(2, 4, 0)
    o0, s0 = gdn_recurrence(q0, q0, v0, None, b0, decay_h=g0, output_final_state=True)
    assert o0.shape == (2, 0, 4, 6) and s0 is not None and s0.shape == (2, 4, 8, 6)
    c0 = gdn_wy_precompute(q0, v0, g0, b0)
    assert gdn_wy_query(q0, c0).shape == (2, 0, 4, 6)
    with pytest.raises(ValueError, match="chunk_size"):
        gdn_recurrence_wy(q32, k32, v32, g32, b32, chunk_size=0)
    with pytest.raises(ValueError, match="last_only=True"):
        c_lo = gdn_wy_precompute(k32, v32, g32, b32, last_only=True)
        gdn_wy_query(q32, c_lo, last_only=False)

    with torch.inference_mode():
        c_inf = gdn_wy_precompute(k32, v32, g32, b32, initial_state=st32, chunk_size=16)
    q_req = q32.clone().requires_grad_(True)
    gdn_wy_query(q_req, c_inf).sum().backward()
    assert q_req.grad is not None and torch.isfinite(q_req.grad).all()

    # 4. torch.compile(fullgraph=True) with initial_state and vmap with unbatched initial_state.
    exp_wy = torch._dynamo.explain(
        lambda q_, k_, v_, g_, b_, s_: gdn_recurrence_wy(q_, k_, v_, g_, b_, initial_state=s_, chunk_size=16)[0]
    )(q32, k32, v32, g32, b32, st32)
    assert exp_wy.graph_break_count == 0, f"gdn_recurrence_wy breaks: {exp_wy.break_reasons}"

    with torch.no_grad():
        qv = torch.randn(3, 2, 2, 1, 8)
        av = torch.rand(3, 2, 2, 1)
        bv = torch.rand(3, 2, 2, 1)
        stv = torch.randn(2, 2, 8, 8)
        out_v = torch.func.vmap(
            lambda q_, a_, b_: gdn_recurrence_sequential(q_, q_, q_, a_, b_, initial_state=stv)[0]
        )(qv, av, bv)
        assert out_v.shape == (3, 2, 1, 2, 8)

    # 5. FLA dispatch guards: explicit beta/decay precedence, FP32 initial_state, T == 0 rejection.
    assert not gdn_mod.should_use_fla_gdn(torch.device("cuda"), seq_len=0, head_dim=128)
    captured: dict[str, object] = {}

    def spy_chunk_gdn(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        captured.update(
            {
                "beta": beta,
                "g": g,
                "initial_state": initial_state,
                "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
                "use_gate_in_kernel": use_gate_in_kernel,
            }
        )
        return v, initial_state

    monkeypatch.setattr(gdn_mod, "_fla_chunk_gdn", spy_chunk_gdn)
    monkeypatch.setattr(gdn_mod, "_fla_rec_gdn", None)
    monkeypatch.setattr(gdn_mod, "_FLA_LOADED", True)
    q_fl = torch.randn(2, 4, 2, 8)
    v_fl = torch.randn(2, 4, 2, 8)
    gdn_mod.fla_gdn_recurrence(
        q=q_fl,
        k=q_fl,
        v=v_fl,
        scale=0.5,
        beta=torch.zeros(2, 4, 2),
        b_logits=torch.full((2, 4, 2), 5.0),
        decay=torch.zeros(2, 4, 2),
        raw_decay=torch.full((2, 4, 2), 5.0),
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        initial_state=torch.zeros(2, 2, 8, 8, dtype=torch.bfloat16),
    )
    assert captured["use_beta_sigmoid_in_kernel"] is False
    assert captured["use_gate_in_kernel"] is False
    assert isinstance(captured["initial_state"], torch.Tensor)
    assert captured["initial_state"].dtype == torch.float32

    # 6. Extreme -inf hard-reset decay in WY matches sequential without NaN.
    from sprout import kda_recurrence_sequential, kda_recurrence_wy

    q_inf = l2norm(torch.randn(1, 1, 8, 4))
    k_inf = l2norm(torch.randn(1, 1, 8, 4))
    v_inf = torch.randn(1, 1, 8, 4)
    b_inf = torch.full((1, 1, 8), 0.5)
    g_inf = torch.full((1, 1, 8), -0.1)
    g_inf[:, :, 3] = float("-inf")
    o_sq_inf, _ = gdn_recurrence_sequential(q_inf, k_inf, v_inf, g_inf.exp(), b_inf)
    o_wy_inf, _ = gdn_recurrence_wy(q_inf, k_inf, v_inf, g_inf, b_inf, chunk_size=8)
    assert torch.isfinite(o_wy_inf).all() and torch.allclose(o_wy_inf, o_sq_inf, atol=1e-5, rtol=1e-5)

    g_inf_k = g_inf.unsqueeze(-1).expand_as(q_inf).clone()
    ok_sq_inf, _ = kda_recurrence_sequential(q_inf, k_inf, v_inf, g_inf_k.exp(), b_inf)
    ok_wy_inf, _ = kda_recurrence_wy(q_inf, k_inf, v_inf, g_inf_k, b_inf, chunk_size=8)
    assert torch.isfinite(ok_wy_inf).all() and torch.allclose(ok_wy_inf, ok_sq_inf, atol=1e-5, rtol=1e-5)

    # 7. MPS checks: _L2NormFn 2nd-order grads, conv_state contiguous storage size, autocast conv dtype.
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        xm = torch.randn(2, 4, 8, device=dev, requires_grad=True)
        g1m = torch.autograd.grad(l2norm(xm).square().sum(), xm, create_graph=True)[0]
        (g2m,) = torch.autograd.grad(g1m.square().sum(), xm)
        assert torch.isfinite(g2m).all()

        with torch.no_grad():
            _, st_conv = causal_depthwise_conv_stateful(
                torch.randn(2, 256, 32, device=dev), torch.randn(32, 4, device=dev), update_state=True
            )
        assert st_conv is not None and st_conv.is_contiguous()
        assert st_conv.untyped_storage().nbytes() == st_conv.numel() * st_conv.element_size()

        xc = torch.randn(2, 6, 8, device=dev, requires_grad=True)
        wc = torch.randn(8, 4, device=dev, requires_grad=True)
        with torch.autocast("mps", dtype=torch.float16):
            dt_grad = causal_depthwise_conv(xc, wc).dtype
            with torch.no_grad():
                dt_nograd = causal_depthwise_conv(xc, wc).dtype
        assert dt_grad == dt_nograd == torch.float32
