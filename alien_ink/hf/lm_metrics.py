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
            # Replacement characters can mean an incomplete byte fallback at
            # a score-mask boundary, so their UTF-8 length is not trustworthy.
            if "\ufffd" in text:
                return None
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

    raw_special_ids = getattr(tokenizer, "all_special_ids", None)
    has_special_metadata = raw_special_ids is not None
    special_ids = set(raw_special_ids or ())
    text_active = active
    if special_ids:
        special = torch.zeros_like(active)
        for token_id in special_ids:
            special |= targets.eq(int(token_id))
        text_active = active & ~special
    byte_counts: list[int] = []
    bpb_masks: list[list[bool]] = []
    cpu_targets = targets.detach().cpu().tolist()
    cpu_active = text_active.detach().cpu().tolist()
    for row_ids, row_mask in zip(cpu_targets, cpu_active):
        # Keep contiguous scored runs separate across completion prompt masks.
        if not has_special_metadata:
            byte_counts.append(-1)
            bpb_masks.append([False] * len(row_ids))
            continue
        total = 0
        bpb_mask = [False] * len(row_ids)
        run: list[tuple[int, int]] = []
        for index, (token_id, scored) in enumerate(zip(row_ids, row_mask)):
            if scored:
                run.append((index, int(token_id)))
            elif run:
                count = decoded_target_bytes(
                    [token for _, token in run], tokenizer, special_token_ids=special_ids
                )
                if count is None:
                    total = -1
                    break
                total += count
                if count:
                    for run_index, _ in run:
                        bpb_mask[run_index] = True
                run = []
        if run:
            count = decoded_target_bytes(
                [token for _, token in run], tokenizer, special_token_ids=special_ids
            )
            if count is None:
                total = -1
            elif total >= 0:
                total += count
                if count:
                    for run_index, _ in run:
                        bpb_mask[run_index] = True
        byte_counts.append(total)
        bpb_masks.append(bpb_mask if total >= 0 else [False] * len(row_ids))

    bytes_tensor = torch.tensor(byte_counts, dtype=torch.long, device=labels.device)
    bpb_active = torch.tensor(bpb_masks, dtype=torch.bool, device=labels.device)
    text_nll = nll.masked_fill(~bpb_active, 0).sum(dim=1)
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
