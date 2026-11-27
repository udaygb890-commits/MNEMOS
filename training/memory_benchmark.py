"""Independent abstract delayed-symbol-recall benchmark (non-DOOM, non-combat).

Tests recurrent neural memory (GRU) against a parameter-matched memoryless MLP
on 4-symbol ordered recall under variable delays, irrelevant distractor tokens,
and strictly reserved held-out cue sequences.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.checkpoint import load_checkpoint, save_checkpoint
from training.logger import ExperimentLogger
from training.profiling import gpu_memory_snapshot, measure_time, reset_gpu_stats
from training.seed import get_experiment_metadata, set_seed

NUM_CUES = 6
CUE_LEN = 4
NUM_DISTRACTORS = 8
CUE_TOKENS = tuple(range(NUM_CUES))  # 0..5
DISTRACTOR_TOKENS = tuple(range(NUM_CUES, NUM_CUES + NUM_DISTRACTORS))  # 6..13
QUERY_TOKEN = NUM_CUES + NUM_DISTRACTORS  # 14
BLANK_TOKEN = QUERY_TOKEN + 1  # 15
VOCAB_SIZE = BLANK_TOKEN + 1  # 16

ALL_CUE_SEQUENCES: tuple[tuple[int, int, int, int], ...] = tuple(
    itertools.product(CUE_TOKENS, repeat=CUE_LEN)
)


def _split_sequences() -> (
    tuple[tuple[tuple[int, int, int, int], ...], tuple[tuple[int, int, int, int], ...]]
):
    rng = np.random.default_rng(202604)
    perm = rng.permutation(len(ALL_CUE_SEQUENCES))
    n_heldout = len(ALL_CUE_SEQUENCES) // 4  # 324 held-out vs 972 train
    held_idx = set(int(i) for i in perm[:n_heldout])
    train_seqs = tuple(ALL_CUE_SEQUENCES[i] for i in range(len(ALL_CUE_SEQUENCES)) if i not in held_idx)
    heldout_seqs = tuple(ALL_CUE_SEQUENCES[i] for i in range(len(ALL_CUE_SEQUENCES)) if i in held_idx)
    return train_seqs, heldout_seqs


TRAIN_SEQUENCES, HELDOUT_SEQUENCES = _split_sequences()


@dataclass(frozen=True)
class SymbolRecallConfig:
    """Configuration for the delayed-symbol-recall benchmark."""

    seed: int = 42
    embed_dim: int = 32
    gru_hidden_dim: int = 64
    mlp_hidden_dim: int = 96
    cue_len: int = CUE_LEN
    train_steps: int = 700
    batch_size: int = 128
    learning_rate: float = 3e-3
    weight_decay: float = 5e-4
    train_min_delay: int = 2
    train_max_delay: int = 16
    train_distractor_prob: float = 0.60
    eval_delays: tuple[int, ...] = (2, 4, 8, 12, 16, 20, 24, 32, 48, 64)
    eval_distractor_probs: tuple[float, ...] = (0.0, 0.5, 1.0)
    eval_episodes: int = 256


class SymbolRecallGRU(nn.Module):
    """Recurrent GRU model for ordered 4-symbol delayed recall."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        num_cues: int = NUM_CUES,
        cue_len: int = CUE_LEN,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_cues = num_cues
        self.cue_len = cue_len

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRUCell(embed_dim, hidden_dim)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, num_cues) for _ in range(cue_len)])

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        *,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process ``(B, T)`` token indices and return ``(B, K, num_cues)`` logits and optional trace."""
        bsz, seq_len = tokens.shape
        device = tokens.device
        h = torch.zeros(bsz, self.hidden_dim, dtype=torch.float32, device=device)
        trace: list[torch.Tensor] | None = [] if return_trace else None

        embeds = self.embedding(tokens)  # (B, T, E)
        for t in range(seq_len):
            h = self.gru(embeds[:, t, :], h)
            if trace is not None:
                trace.append(h)

        logits = torch.stack([head(h) for head in self.heads], dim=1)  # (B, K, C)
        stacked = torch.stack(trace, dim=1) if trace is not None else None
        return logits, stacked


class SymbolRecallMemorylessMLP(nn.Module):
    """Parameter-matched feedforward baseline with no cross-timestep recurrence."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 32,
        mlp_hidden: int = 96,
        out_hidden: int = 64,
        num_cues: int = NUM_CUES,
        cue_len: int = CUE_LEN,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.mlp_hidden = mlp_hidden
        self.out_hidden = out_hidden
        self.num_cues = num_cues
        self.cue_len = cue_len

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, out_hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(out_hidden, num_cues) for _ in range(cue_len)])

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        *,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process each token independently without cross-timestep hidden state."""
        embeds = self.embedding(tokens)
        features = self.mlp(embeds)
        last_h = features[:, -1, :]
        logits = torch.stack([head(last_h) for head in self.heads], dim=1)
        return logits, features if return_trace else None


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def generate_recall_batch(
    batch_size: int,
    delay: int,
    *,
    distractor_prob: float,
    split: str,
    rng: np.random.Generator,
    device: str | torch.device = "cpu",
    forced_seq: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of delayed 4-symbol recall sequences.

    Layout: ``[c1, c2, c3, c4, (delay distractor/blank tokens), QUERY]``.
    Returns ``(tokens (B, K+delay+1), targets (B, K))``.
    """
    if delay < 1:
        raise ValueError(f"delay must be >= 1, got {delay}")
    if not 0.0 <= distractor_prob <= 1.0:
        raise ValueError(f"distractor_prob must be in [0, 1], got {distractor_prob}")

    if split == "train":
        pool = TRAIN_SEQUENCES
    elif split == "heldout":
        pool = HELDOUT_SEQUENCES
    elif split == "all":
        pool = ALL_CUE_SEQUENCES
    else:
        raise ValueError(f"unknown split {split!r}")

    seq_len = CUE_LEN + delay + 1
    tokens = np.full((batch_size, seq_len), BLANK_TOKEN, dtype=np.int64)
    targets = np.zeros((batch_size, CUE_LEN), dtype=np.int64)

    if forced_seq is not None:
        if len(forced_seq) != CUE_LEN:
            raise ValueError(f"forced_seq length must be {CUE_LEN}, got {len(forced_seq)}")
        targets[:] = np.asarray(forced_seq, dtype=np.int64)
    else:
        seq_idx = rng.integers(0, len(pool), size=batch_size)
        for i, idx in enumerate(seq_idx):
            targets[i] = pool[int(idx)]

    tokens[:, :CUE_LEN] = targets
    tokens[:, -1] = QUERY_TOKEN

    if delay > 0 and distractor_prob > 0.0:
        mask = rng.random((batch_size, delay)) < distractor_prob
        rand_distractors = rng.integers(
            DISTRACTOR_TOKENS[0],
            DISTRACTOR_TOKENS[-1] + 1,
            size=(batch_size, delay),
            dtype=np.int64,
        )
        tokens[:, CUE_LEN : CUE_LEN + delay] = np.where(mask, rand_distractors, BLANK_TOKEN)

    dev = torch.device(device)
    return torch.from_numpy(tokens).to(dev), torch.from_numpy(targets).to(dev)


def format_token_label(token_id: int) -> str:
    """Human-readable label for a benchmark vocabulary token ID."""
    if 0 <= token_id < NUM_CUES:
        return f"C{token_id}"
    if NUM_CUES <= token_id < QUERY_TOKEN:
        return f"D{token_id - NUM_CUES}"
    if token_id == QUERY_TOKEN:
        return "Q"
    if token_id == BLANK_TOKEN:
        return "_"
    return f"?{token_id}"


def build_symbol_recall_model(
    model_kind: str,
    cfg: SymbolRecallConfig,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Construct either ``'gru'`` or ``'memoryless'`` symbol-recall model."""
    if model_kind == "gru":
        model: nn.Module = SymbolRecallGRU(
            vocab_size=VOCAB_SIZE,
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.gru_hidden_dim,
            num_cues=NUM_CUES,
            cue_len=cfg.cue_len,
        )
    elif model_kind == "memoryless":
        model = SymbolRecallMemorylessMLP(
            vocab_size=VOCAB_SIZE,
            embed_dim=cfg.embed_dim,
            mlp_hidden=cfg.mlp_hidden_dim,
            out_hidden=cfg.gru_hidden_dim,
            num_cues=NUM_CUES,
            cue_len=cfg.cue_len,
        )
    else:
        raise ValueError(f"unknown model_kind {model_kind!r}")
    return model.to(device)


def train_symbol_recall_model(
    *,
    model_kind: str,
    output_dir: Path,
    run_name: str,
    cfg: SymbolRecallConfig | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train a symbol-recall model exclusively on ``TRAIN_SEQUENCES`` and save checkpoint."""
    cfg = cfg or SymbolRecallConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / f"{run_name}.pt"

    set_seed(cfg.seed, deterministic=True)
    if device.startswith("cuda"):
        reset_gpu_stats()

    rng = np.random.default_rng(cfg.seed)
    model = build_symbol_recall_model(model_kind, cfg, device=device)
    param_count = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    fieldnames = [
        "step",
        "delay",
        "loss",
        "train_seq_acc",
        "train_symbol_acc",
        "grad_norm",
        "wall_s",
    ]
    last_row: dict[str, Any] = {}
    t0 = time.perf_counter()

    with (
        ExperimentLogger(output_dir, name=run_name, fieldnames=fieldnames) as logger,
        measure_time() as timer,
    ):
        meta = get_experiment_metadata(cfg.seed)
        meta["symbol_recall_config"] = asdict(cfg)
        meta["model_kind"] = model_kind
        meta["parameter_count"] = param_count
        meta["train_sequence_count"] = len(TRAIN_SEQUENCES)
        meta["heldout_sequence_count"] = len(HELDOUT_SEQUENCES)
        logger.save_metadata(meta)

        for step in range(1, cfg.train_steps + 1):
            model.train()
            delay = int(rng.integers(cfg.train_min_delay, cfg.train_max_delay + 1))
            tokens, targets = generate_recall_batch(
                cfg.batch_size,
                delay,
                distractor_prob=cfg.train_distractor_prob,
                split="train",
                rng=rng,
                device=device,
            )
            logits, _ = model.forward_sequence(tokens, return_trace=False)  # (B, K, C)
            loss = F.cross_entropy(logits.reshape(-1, NUM_CUES), targets.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                slot_eq = (preds == targets).float()
                seq_acc = float(slot_eq.all(dim=-1).float().mean().item())
                sym_acc = float(slot_eq.mean().item())

            if step == 1 or step % 20 == 0 or step == cfg.train_steps:
                last_row = {
                    "step": step,
                    "delay": delay,
                    "loss": round(float(loss.item()), 5),
                    "train_seq_acc": round(seq_acc, 4),
                    "train_symbol_acc": round(sym_acc, 4),
                    "grad_norm": round(grad_norm, 4),
                    "wall_s": round(time.perf_counter() - t0, 3),
                }
                logger.log(last_row)

    sha256 = save_checkpoint(
        model,
        ckpt_path,
        optimizer=optimizer,
        metadata={
            "phase": "phase6_symbol_recall",
            "model_kind": model_kind,
            "seed": cfg.seed,
            "train_steps": cfg.train_steps,
            "parameter_count": param_count,
            "last_metrics": last_row,
        },
    )

    restored = build_symbol_recall_model(model_kind, cfg, device=device)
    load_checkpoint(ckpt_path, restored, device=device, verify=True)

    return {
        "run_name": run_name,
        "model_kind": model_kind,
        "parameter_count": param_count,
        "elapsed_s": round(timer["elapsed_s"], 3),
        "checkpoint_path": Path(ckpt_path).as_posix(),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "checkpoint_sha256": sha256,
        "last_metrics": last_row,
        "gpu_memory": gpu_memory_snapshot() if device.startswith("cuda") else {},
        "restored_model": restored,
    }


def evaluate_symbol_recall_grid(
    model: nn.Module,
    *,
    model_kind: str,
    delays: tuple[int, ...],
    distractor_probs: tuple[float, ...],
    splits: tuple[str, ...] = ("heldout", "train"),
    episodes_per_cell: int = 256,
    seed: int = 2026,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Evaluate full-sequence and per-slot recall across delays, distractors, and splits."""
    model.eval()
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for split in splits:
            for p_dist in distractor_probs:
                for delay in delays:
                    rng = np.random.default_rng(seed + delay * 97 + int(round(p_dist * 100)))
                    tokens, targets = generate_recall_batch(
                        episodes_per_cell,
                        delay,
                        distractor_prob=p_dist,
                        split=split,
                        rng=rng,
                        device=device,
                    )
                    logits, _ = model.forward_sequence(tokens, return_trace=False)
                    if not torch.isfinite(logits).all():
                        raise RuntimeError(
                            f"non-finite symbol recall logits at delay={delay}, p_dist={p_dist}"
                        )
                    preds = logits.argmax(dim=-1)
                    slot_eq = preds == targets  # (B, K)
                    seq_hits = slot_eq.all(dim=-1).float()
                    seq_acc = float(seq_hits.mean().item())
                    seq_se = math.sqrt(max(seq_acc * (1.0 - seq_acc), 0.0) / episodes_per_cell)
                    nll = float(F.cross_entropy(logits.reshape(-1, NUM_CUES), targets.reshape(-1)).item())

                    rows.append(
                        {
                            "model_kind": model_kind,
                            "split": split,
                            "distractor_prob": round(float(p_dist), 2),
                            "delay": int(delay),
                            "episodes": int(episodes_per_cell),
                            "seq_accuracy": round(seq_acc, 4),
                            "seq_se": round(seq_se, 4),
                            "symbol_accuracy": round(float(slot_eq.float().mean().item()), 4),
                            "slot1_accuracy": round(float(slot_eq[:, 0].float().mean().item()), 4),
                            "slot2_accuracy": round(float(slot_eq[:, 1].float().mean().item()), 4),
                            "slot3_accuracy": round(float(slot_eq[:, 2].float().mean().item()), 4),
                            "slot4_accuracy": round(float(slot_eq[:, 3].float().mean().item()), 4),
                            "mean_nll": round(nll, 4),
                        }
                    )
    return rows


def record_symbol_recall_activations(
    model: SymbolRecallGRU,
    *,
    seq_a: tuple[int, int, int, int] | None = None,
    seq_b: tuple[int, int, int, int] | None = None,
    delay: int = 16,
    distractor_prob: float = 0.65,
    seed: int = 777,
    device: str = "cuda",
) -> dict[str, Any]:
    """Record hidden activations for two reserved held-out sequences sharing identical distractors."""
    if seq_a is None:
        seq_a = HELDOUT_SEQUENCES[0]
    if seq_b is None:
        # Pick a held-out sequence differing in all cue positions if available
        seq_b = next(
            (s for s in HELDOUT_SEQUENCES if all(a != b for a, b in zip(seq_a, s))),
            HELDOUT_SEQUENCES[-1],
        )

    model.eval()
    rng = np.random.default_rng(seed)
    tokens_a, targets_a = generate_recall_batch(
        1,
        delay,
        distractor_prob=distractor_prob,
        split="heldout",
        rng=rng,
        device=device,
        forced_seq=seq_a,
    )
    tokens_b = tokens_a.clone()
    tokens_b[0, :CUE_LEN] = torch.tensor(seq_b, dtype=torch.long, device=tokens_b.device)

    with torch.no_grad():
        logits_a, ha = model.forward_sequence(tokens_a, return_trace=True)
        logits_b, hb = model.forward_sequence(tokens_b, return_trace=True)
        assert ha is not None and hb is not None

        trace_a = ha.squeeze(0).detach().cpu().numpy()  # (T, H)
        trace_b = hb.squeeze(0).detach().cpu().numpy()  # (T, H)
        pred_a = tuple(int(x) for x in logits_a.squeeze(0).argmax(-1).tolist())
        pred_b = tuple(int(x) for x in logits_b.squeeze(0).argmax(-1).tolist())

    prev_a = np.vstack([np.zeros((1, trace_a.shape[1]), dtype=np.float32), trace_a[:-1]])
    delta_norm_a = np.linalg.norm(trace_a - prev_a, axis=1)
    diff_ab = np.abs(trace_a - trace_b)
    diff_norm = np.linalg.norm(trace_a - trace_b, axis=1)

    tok_ids_a = tokens_a.squeeze(0).detach().cpu().tolist()
    tok_labels_a = [format_token_label(int(tid)) for tid in tok_ids_a]

    delay_slice = diff_ab[CUE_LEN:-1, :].mean(axis=0)
    top_units = np.argsort(delay_slice)[::-1][:32].copy()

    dist_deltas = [
        delta_norm_a[t]
        for t, tid in enumerate(tok_ids_a)
        if NUM_CUES <= tid < QUERY_TOKEN
    ]
    blank_deltas = [
        delta_norm_a[t]
        for t, tid in enumerate(tok_ids_a)
        if tid == BLANK_TOKEN
    ]

    return {
        "seq_a": list(seq_a),
        "seq_b": list(seq_b),
        "pred_a": list(pred_a),
        "pred_b": list(pred_b),
        "correct_a": bool(pred_a == seq_a),
        "correct_b": bool(pred_b == seq_b),
        "delay": delay,
        "cue_len": CUE_LEN,
        "token_ids_a": tok_ids_a,
        "token_labels_a": tok_labels_a,
        "hidden_a": trace_a,
        "hidden_b": trace_b,
        "diff_ab": diff_ab,
        "delta_norm_a": delta_norm_a,
        "diff_norm": diff_norm,
        "top_units": top_units,
        "mean_cue_delta": round(float(delta_norm_a[:CUE_LEN].mean()), 4),
        "mean_distractor_delta": round(float(np.mean(dist_deltas)) if dist_deltas else 0.0, 4),
        "mean_blank_delta": round(float(np.mean(blank_deltas)) if blank_deltas else 0.0, 4),
        "query_delta": round(float(delta_norm_a[-1]), 4),
        "targets_a": targets_a.squeeze(0).detach().cpu().tolist(),
    }
