"""Exact token-NLL and decoded-text byte accounting for causal LM metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F


def decoded_target_bytes(
    target_ids: Sequence[int], tokenizer: Any, *, special_token_ids: set[int]
) -> int | None:
    """UTF-8 bytes represented by scored, non-special target tokens.

    Decode contiguous target runs together: token-by-token decoding is wrong
    for byte-level BPE and SentencePiece. A tokenizer whose decoder cannot
    provide text is reported as unavailable by returning ``None``.
    """
    runs: list[list[int]] = []
    current: list[int] = []
    for token_id in target_ids:
        token_id = int(token_id)
        if token_id in special_token_ids:
            if current:
                runs.append(current)
                current = []
        else:
            current.append(token_id)
    if current:
        runs.append(current)

    byte_count = 0
    try:
        for run in runs:
            text = tokenizer.decode(
                run,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            byte_count += len(text.encode("utf-8"))
    except (AttributeError, TypeError, ValueError, UnicodeError):
        return None
    return byte_count


def causal_lm_batch_stats(
    *, logits: torch.Tensor, labels: torch.Tensor, tokenizer: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-row (all-token NLL, text-token NLL, token count, byte count).

    The causal shift is applied here. ``-100`` targets are ignored. BOS/EOS,
    padding and other special-token likelihoods remain in token NLL and token
    perplexity, but are excluded from both the BPB numerator and denominator.
    BPB therefore measures decoded text only, using the tokenizer's actual
    decoder (including normalization and context-sensitive byte merging).
    """
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("expected logits [batch, sequence, vocab] and aligned labels")

    targets = labels[:, 1:]
    shifted_logits = logits.detach()[:, :-1, :]
    active = targets.ne(-100)
    # Work one row at a time so a non-contiguous batch slice never triggers a
    # second full [batch, sequence, vocab] allocation on memory-limited GPUs.
    nll = torch.stack([
        F.cross_entropy(
            shifted_logits[row], targets[row],
            ignore_index=-100, reduction="none",
        )
        for row in range(labels.shape[0])
    ])
    token_nll = nll.sum(dim=1)
    token_count = active.sum(dim=1)

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    text_active = active
    if special_ids:
        special = torch.zeros_like(active)
        for token_id in special_ids:
            special |= targets.eq(int(token_id))
        text_active = active & ~special
    text_nll = nll.masked_fill(~text_active, 0).sum(dim=1)

    byte_counts: list[int] = []
    cpu_targets = targets.detach().cpu().tolist()
    cpu_active = text_active.detach().cpu().tolist()
    for row_ids, row_mask in zip(cpu_targets, cpu_active):
        # Keep contiguous scored runs separate across completion prompt masks.
        total = 0
        run: list[int] = []
        for token_id, scored in zip(row_ids, row_mask):
            if scored:
                run.append(int(token_id))
            elif run:
                count = decoded_target_bytes(run, tokenizer, special_token_ids=special_ids)
                if count is None:
                    total = -1
                    break
                total += count
                run = []
        if run:
            count = decoded_target_bytes(run, tokenizer, special_token_ids=special_ids)
            if count is None:
                total = -1
            elif total >= 0:
                total += count
        byte_counts.append(total)

    bytes_tensor = torch.tensor(byte_counts, dtype=torch.long, device=labels.device)
    return token_nll, text_nll, token_count, bytes_tensor


def bpb(text_nll_sum: float, byte_count: int) -> float | None:
    """Bits per UTF-8 byte, or ``None`` when no text bytes were scored."""
    if byte_count <= 0 or not math.isfinite(text_nll_sum):
        return None
    return text_nll_sum / (math.log(2.0) * byte_count)


def perplexity(token_nll_sum: float, token_count: int) -> float | None:
    """Exponentiated mean token NLL, or ``None`` for invalid aggregates."""
    if token_count <= 0 or not math.isfinite(token_nll_sum):
        return None
    try:
        value = math.exp(token_nll_sum / token_count)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None
