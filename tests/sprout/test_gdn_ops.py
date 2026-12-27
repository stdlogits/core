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
