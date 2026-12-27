"""Round 2 convergence audit regression tests for rslens."""

from __future__ import annotations

import torch

from relp import linearize
from rslens import Accumulator, layer_reads, r_lens_doc, readout_gram
from rslens.transport import AsyncZeroRowsError
from sprout import BTGATransformer, OrganismConfig


def test_r_lens_doc_retry_with_precomputed_maps_and_penultimate_r() -> None:
    """Proves r_lens_doc retry computes max_layer = len(maps) - 1 cleanly (both full and penultimate)."""
    torch.manual_seed(7)
    cfg = OrganismConfig(
        arch="btga",
        vocab_size=16,
        output_size=16,
        seq_len=8,
        d_model=8,
        n_layers=3,
        n_heads=2,
        mlp_dim=16,
        causal=True,
        pos_embed=False,
    )
    model = BTGATransformer(cfg).double().eval()
    ids = torch.randint(0, 16, (8,))

    for n_maps in (3, 2):  # full stack and penultimate (L - 1)
        maps_ref = linearize(model, ids, skip_first=0, drop_last=False, max_layer=n_maps - 1)
        acc_ref = Accumulator({"out": n_maps, "mid": n_maps}, 8)
        r_lens_doc(model, ids, acc_ref, 0, skip_first=0, drop_last=False, maps=list(maps_ref), consume=False)

        # Simulate a retry after consuming layer 0 via a one-shot AsyncZeroRowsError
        maps_retry = list(maps_ref)
        acc_retry = Accumulator({"out": n_maps, "mid": n_maps}, 8)
        calls = {"n": 0}

        def _flaky_cancel() -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                maps_retry[0] = None  # type: ignore[call-overload]
                raise AsyncZeroRowsError("simulated retry after partial consume")

        r_lens_doc(
            model,
            ids,
            acc_retry,
            0,
            skip_first=0,
            drop_last=False,
            dim_batch=4,
            maps=maps_retry,  # type: ignore[arg-type]
            consume=True,
            cancel_check=_flaky_cancel,
        )
        assert calls["n"] > 1
        assert torch.allclose(acc_retry.mean("out"), acc_ref.mean("out"), atol=1e-12, rtol=1e-12)
        assert torch.allclose(acc_retry.mean("mid"), acc_ref.mean("mid"), atol=1e-12, rtol=1e-12)


def test_readout_gram_preserves_fp64_final_norm_weight() -> None:
    """Proves FP64 readout_gram does not downcast final_norm_weight to FP32."""
    torch.manual_seed(11)
    V, d = 64, 16
    W_U = torch.randn(V, d, dtype=torch.float64)
    gamma = torch.exp(torch.randn(d, dtype=torch.float64) * 2.0)

    G = readout_gram(W_U, final_norm_weight=gamma, centred=True)
    U = W_U * gamma
    U = U - U.mean(dim=-1, keepdim=True)
    U = U - U.mean(dim=0, keepdim=True)
    G_exact = U.T @ U
    assert torch.allclose(G, G_exact, atol=1e-11, rtol=1e-11)


def test_layer_reads_renorm_false_respects_centre_true() -> None:
    """Proves layer_reads(renorm=False, centre=True) subtracts column mean before scaling by gamma."""
    torch.manual_seed(13)
    V, d, n = 32, 12, 4
    W_U = torch.randn(V, d)
    gamma = torch.linspace(0.5, 2.0, d)
    vecs = torch.randn(d, n)
    vecs_shifted = vecs + 5.0  # pure DC offset across coordinates

    r_base = layer_reads(vecs, W_U, gamma=gamma, renorm=False, centre=True, k=5, kz=5)
    r_shift = layer_reads(vecs_shifted, W_U, gamma=gamma, renorm=False, centre=True, k=5, kz=5)
    r_nocentre = layer_reads(vecs_shifted, W_U, gamma=gamma, renorm=False, centre=False, k=5, kz=5)

    assert torch.equal(r_base["ids"][1], r_shift["ids"][1])
    assert torch.allclose(r_base["probs"][1], r_shift["probs"][1], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(r_shift["probs"][1], r_nocentre["probs"][1], atol=1e-3)
