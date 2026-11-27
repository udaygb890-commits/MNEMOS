"""Phase 6 unit & integrity tests: delayed-symbol recall, headless viz, and preserved checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from training.checkpoint import verify_checkpoint
from training.memory_benchmark import (
    ALL_CUE_SEQUENCES,
    BLANK_TOKEN,
    CUE_LEN,
    DISTRACTOR_TOKENS,
    HELDOUT_SEQUENCES,
    QUERY_TOKEN,
    TRAIN_SEQUENCES,
    SymbolRecallConfig,
    SymbolRecallGRU,
    SymbolRecallMemorylessMLP,
    count_parameters,
    evaluate_symbol_recall_grid,
    generate_recall_batch,
    record_symbol_recall_activations,
    train_symbol_recall_model,
)
from training.viz import (
    plot_ablation_bars,
    plot_retention_curves,
    plot_symbol_hidden_heatmap,
    plot_toy_puzzle_heatmap,
)

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_symbol_recall_sequence_split_is_disjoint_and_exhaustive():
    assert len(ALL_CUE_SEQUENCES) == 1296
    assert len(TRAIN_SEQUENCES) == 972
    assert len(HELDOUT_SEQUENCES) == 324
    assert set(TRAIN_SEQUENCES).isdisjoint(set(HELDOUT_SEQUENCES))
    assert set(TRAIN_SEQUENCES) | set(HELDOUT_SEQUENCES) == set(ALL_CUE_SEQUENCES)


def test_symbol_recall_batch_structure_and_distractors():
    rng = np.random.default_rng(123)
    toks, targets = generate_recall_batch(32, delay=10, distractor_prob=0.5, split="heldout", rng=rng)
    assert toks.shape == (32, CUE_LEN + 10 + 1)
    assert targets.shape == (32, CUE_LEN)
    seqs = {tuple(row) for row in targets.tolist()}
    assert seqs.issubset(set(HELDOUT_SEQUENCES))
    assert torch.equal(toks[:, :CUE_LEN], targets)
    assert torch.all(toks[:, -1] == QUERY_TOKEN)

    mid = toks[:, CUE_LEN:-1]
    allowed = set(DISTRACTOR_TOKENS) | {BLANK_TOKEN}
    assert set(mid.flatten().tolist()).issubset(allowed)
    assert any(t in DISTRACTOR_TOKENS for t in mid.flatten().tolist())
    assert BLANK_TOKEN in mid.flatten().tolist()


def test_symbol_recall_parameter_parity_and_memoryless_isolation():
    cfg = SymbolRecallConfig()
    gru = SymbolRecallGRU(
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.gru_hidden_dim,
        cue_len=cfg.cue_len,
    )
    mem = SymbolRecallMemorylessMLP(
        embed_dim=cfg.embed_dim,
        mlp_hidden=cfg.mlp_hidden_dim,
        out_hidden=cfg.gru_hidden_dim,
        cue_len=cfg.cue_len,
    )
    p_gru = count_parameters(gru)
    p_mem = count_parameters(mem)
    assert abs(p_gru - p_mem) / p_gru < 0.01

    rng = np.random.default_rng(7)
    t1, _ = generate_recall_batch(8, delay=6, distractor_prob=0.5, split="heldout", rng=rng)
    t2 = t1.clone()
    t2[:, 0] = (t2[:, 0] + 1) % 6  # alter first cue only

    # Memoryless query logits must be invariant to past cue tokens
    m_a, tr_m = mem.forward_sequence(t1, return_trace=True)
    m_b, _ = mem.forward_sequence(t2, return_trace=True)
    assert tr_m is not None and tr_m.shape == (8, CUE_LEN + 7, cfg.gru_hidden_dim)
    assert torch.allclose(m_a, m_b)

    # GRU query logits must depend on past cue tokens
    g_a, tr_g = gru.forward_sequence(t1, return_trace=True)
    g_b, _ = gru.forward_sequence(t2, return_trace=True)
    assert tr_g is not None and tr_g.shape == (8, CUE_LEN + 7, cfg.gru_hidden_dim)
    assert torch.isfinite(g_a).all() and torch.isfinite(tr_g).all()
    assert not torch.allclose(g_a, g_b)


def test_symbol_recall_short_training_checkpoint_and_viz(tmp_path: Path):
    cfg = SymbolRecallConfig(
        seed=9,
        train_steps=15,
        batch_size=16,
        eval_delays=(2, 8),
        eval_distractor_probs=(0.0, 0.5),
        eval_episodes=16,
    )
    res = train_symbol_recall_model(
        model_kind="gru",
        output_dir=tmp_path / "sr",
        run_name="smoke_gru",
        cfg=cfg,
        device="cpu",
    )
    ckpt = Path(res["checkpoint_path"])
    assert ckpt.is_file()
    verify_checkpoint(ckpt)

    rows = evaluate_symbol_recall_grid(
        res["restored_model"],
        model_kind="gru",
        delays=cfg.eval_delays,
        distractor_probs=cfg.eval_distractor_probs,
        episodes_per_cell=16,
        device="cpu",
    )
    assert len(rows) == 8
    mem_fake_rows = [{**r, "model_kind": "memoryless"} for r in rows]

    trace = record_symbol_recall_activations(res["restored_model"], delay=6, device="cpu")
    assert trace["hidden_a"].shape == (CUE_LEN + 7, cfg.gru_hidden_dim)

    dummy_summary = {
        "parameter_counts": {"gru": 250250, "memoryless": 249994},
        "aggregates": {
            mk: {
                preset: {
                    "exit_rate": {"mean": 0.5, "std": 0.1, "values": [0.4, 0.5, 0.6, 0.5, 0.5]},
                    "mean_return": {"mean": 2.0, "std": 0.5, "values": [1.5, 2.0, 2.5, 2.0, 2.0]},
                }
                for preset in ("memory_branch_puzzle", "heldout_long_memory_branch")
            }
            for mk in ("gru", "memoryless")
        },
    }
    dummy_tp = {
        "seed": 1,
        "steps": 10,
        "exit_reached": True,
        "cue_end_step": 4,
        "door_open_step": 7,
        "hidden": np.zeros((10, 128), dtype=np.float32),
    }

    plots = [
        plot_ablation_bars(dummy_summary, tmp_path / "a.png"),
        plot_retention_curves(rows + mem_fake_rows, tmp_path / "b.png"),
        plot_symbol_hidden_heatmap(trace, tmp_path / "c.png"),
        plot_toy_puzzle_heatmap(dummy_tp, dummy_tp, tmp_path / "d.png"),
    ]
    for p in plots:
        assert p.is_file()
        data = p.read_bytes()
        assert data.startswith(PNG_MAGIC)
        assert len(data) > 5_000


def test_all_preserved_checkpoints_remain_valid():
    exp_dir = ROOT / "training" / "experiments"
    ckpts = sorted(exp_dir.glob("**/*.pt"))
    if not ckpts:
        pytest.skip("no preserved experiment checkpoints on disk")
    for ckpt in ckpts:
        verify_checkpoint(ckpt)
