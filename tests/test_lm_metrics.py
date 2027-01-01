import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset

from alien_ink.hf.lm_metrics import (
    bpb,
    causal_lm_batch_stats,
    decoded_target_bytes,
    perplexity,
)


class Tokenizer:
    all_special_ids = [0, 7]

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        return "".join(self.pieces[token] for token in ids if token not in self.all_special_ids)


def logits_for(targets, vocab_size=8):
    del targets
    return torch.zeros(1, 5, vocab_size)


def test_bpb_uses_scored_utf8_text_and_excludes_special_tokens():
    tok = Tokenizer({1: "你", 2: "好", 0: "<bos>", 7: "<eos>"})
    labels = torch.tensor([[0, 1, 2, 7, -100]])
    stats = causal_lm_batch_stats(logits=logits_for(labels[0].tolist()), labels=labels, tokenizer=tok)
    assert stats is not None
    token_nll, text_nll, token_count, byte_count = stats
    assert token_count.tolist() == [3]  # includes EOS for loss/perplexity
    assert byte_count.tolist() == [6]  # UTF-8 bytes for 你好 only
    assert text_nll.item() == pytest.approx(2 * math.log(8))
    assert token_nll.item() > text_nll.item()  # EOS likelihood is excluded from BPB
    assert bpb(text_nll.item(), byte_count.item()) == pytest.approx(
        text_nll.item() / (math.log(2) * 6)
    )


def test_decoder_joins_multibyte_byte_fallback_before_counting():
    tok = Tokenizer({1: "�", 2: "�"})
    # A tokenizer decoder can reconstruct the character from multiple IDs.
    tok.decode = lambda ids, **kwargs: "é" if list(ids) == [1, 2] else "�"
    assert decoded_target_bytes([1, 2], tok, special_token_ids=set()) == 2


def test_same_text_with_different_tokenizations_has_same_byte_count():
    one_piece = Tokenizer({1: "é"})
    two_pieces = Tokenizer({1: "", 2: "é"})
    assert decoded_target_bytes([1], one_piece, special_token_ids=set()) == 2
    assert decoded_target_bytes([1, 2], two_pieces, special_token_ids=set()) == 2


def test_tinystories_bytelevel_bpe_counts_split_utf8_bytes_at_block_edges(tmp_path):
    from runpy import run_path

    from alien_ink.hf.model import load_tokenizer

    train_tokenizer = run_path(
        str(Path(__file__).resolve().parents[1] / "bin/prepare-tinystories-tokenizer.py")
    )["train_tokenizer"]
    trained = train_tokenizer(["ASCII only", "alpha beta"], vocab_size=270)
    path = tmp_path / "bytelevel"
    trained.save_pretrained(path)
    tok = load_tokenizer(path)
    ids = tok("é", add_special_tokens=False).input_ids
    assert len(ids) == 2
    assert [tok.convert_ids_to_tokens(token_id) for token_id in ids] == ["Ã", "©"]
    assert "\ufffd" in tok.decode([ids[0]], skip_special_tokens=True)

    full_labels = torch.tensor([[tok.bos_token_id, *ids]])
    full = causal_lm_batch_stats(
        logits=torch.zeros(1, 3, len(tok)), labels=full_labels, tokenizer=tok
    )
    assert full[2].tolist() == [2]
    assert full[3].tolist() == [2]

    # The final scored target of one block can be only the leading UTF-8 byte;
    # the continuation byte at the next block's position zero is context and
    # must not be counted as a target there.
    first_block = causal_lm_batch_stats(
        logits=torch.zeros(1, 2, len(tok)),
        labels=torch.tensor([[tok.bos_token_id, ids[0]]]),
        tokenizer=tok,
    )
    second_block = causal_lm_batch_stats(
        logits=torch.zeros(1, 2, len(tok)),
        labels=torch.tensor([[ids[1], tok.eos_token_id]]),
        tokenizer=tok,
    )
    assert first_block[3].tolist() == [1]
    assert second_block[2].tolist() == [1]  # EOS remains a scored target
    assert second_block[3].tolist() == [0]  # continuation is unscored at shift


def test_causal_shift_masks_prompt_and_padding_and_weights_rows_by_sums():
    tok = Tokenizer({1: "A", 2: "BC", 3: "D"})
    labels = torch.tensor([[-100, -100, 1, 7], [-100, 2, 3, -100]])
    logits = torch.zeros(2, 4, 8)
    # First row's scored labels at positions 2 and 3 use logits at 1 and 2.
    logits[0, 1, 1] = math.log(7)
    logits[0, 2, 7] = math.log(7)
    logits[1, 0, 2] = math.log(7)
    logits[1, 1, 3] = math.log(7)
    token_nll, text_nll, token_count, byte_count = causal_lm_batch_stats(
        logits=logits, labels=labels, tokenizer=tok
    )
    assert token_count.tolist() == [2, 2]
    assert byte_count.tolist() == [1, 3]
    # Batch BPB is aggregate text NLL / aggregate bytes, never mean row BPB.
    expected = text_nll.sum().item() / (math.log(2) * byte_count.sum().item())
    assert bpb(text_nll.sum().item(), int(byte_count.sum())) == pytest.approx(expected)
    assert token_nll.sum().item() > text_nll.sum().item()


def test_zero_bytes_and_unsupported_decoder_are_unavailable():
    tok = Tokenizer({1: ""})
    assert bpb(1.0, 0) is None
    assert decoded_target_bytes([1], tok, special_token_ids=set()) == 0
    assert perplexity(2.0, 2) == pytest.approx(math.e)
    assert perplexity(float("nan"), 2) is None
    assert perplexity(1000.0, 1) is None

    class NoDecoder:
        all_special_ids = []

        def decode(self, ids):
            raise TypeError("decoder options unsupported")

    logits = torch.zeros(1, 2, 8)
    stats = causal_lm_batch_stats(
        logits=logits, labels=torch.tensor([[1, 2]]), tokenizer=NoDecoder()
    )
    assert stats is not None
    assert stats[0].sum().item() == pytest.approx(math.log(8))
    assert stats[3].tolist() == [-1]

    class MissingSpecialIds:
        def decode(self, ids, **kwargs):
            return "text"

    stats = causal_lm_batch_stats(
        logits=logits, labels=torch.tensor([[1, 2]]), tokenizer=MissingSpecialIds()
    )
    assert stats[3].tolist() == [-1]

    zero_byte_tok = Tokenizer({0: "<bos>", 1: "", 2: "a", 7: "<eos>"})
    stats = causal_lm_batch_stats(
        logits=torch.zeros(1, 4, 8),
        labels=torch.tensor([[0, 1, 7, 2]]),
        tokenizer=zero_byte_tok,
    )
    assert stats[3].tolist() == [1]
    assert stats[1].item() == pytest.approx(math.log(8))

    class FallbackTokenizer:
        all_special_ids = []

        def convert_ids_to_tokens(self, ids):
            return ["<0xE4>"]

        def decode(self, ids, **kwargs):
            return "\ufffd"

    class LiteralReplacementTokenizer(FallbackTokenizer):
        def convert_ids_to_tokens(self, ids):
            return ["\ufffd"]

    incomplete = causal_lm_batch_stats(
        logits=logits, labels=torch.tensor([[1, 2]]), tokenizer=FallbackTokenizer()
    )
    literal = causal_lm_batch_stats(
        logits=logits, labels=torch.tensor([[1, 2]]), tokenizer=LiteralReplacementTokenizer()
    )
    assert incomplete[3].tolist() == [-1]
    assert literal[3].tolist() == [3]


def test_trainer_emits_named_eval_metrics_and_train_metrics(tmp_path):
    from transformers import TrainingArguments
    from transformers.modeling_outputs import CausalLMOutput

    from alien_ink.hf.trainer import ModuleKeyedTrainer, build_lm_data_collator

    class BatchTokenizer(Tokenizer):
        pad_token_id = 0
        padding_side = "right"

        def pad(self, features, return_tensors):
            width = max(len(row["input_ids"]) for row in features)
            ids, masks = [], []
            for row in features:
                values = list(row["input_ids"])
                ids.append(values + [0] * (width - len(values)))
                masks.append([1] * len(values) + [0] * (width - len(values)))
            return {
                "input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(masks),
            }

    class Rows(Dataset):
        def __init__(self):
            self.rows = [
                {"input_ids": [1, 2], "labels": [-100, 2]},
                {"input_ids": [4, 3, 3, 7], "labels": [-100, 3, 3, 7]},
            ]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    class TinyLm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = type("Config", (), {"model_type": "tiny", "use_cache": False})()

        def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
            logits = self.anchor * 0 + torch.zeros(*input_ids.shape, 8)
            for row in range(input_ids.shape[0]):
                score = 0.0 if int(input_ids[row, 0]) == 1 else math.log(7.0)
                for position in range(input_ids.shape[1] - 1):
                    target = int(labels[row, position + 1])
                    if target != -100:
                        logits[row, position, target] = score
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            return CausalLMOutput(loss=loss, logits=logits)

    tok = BatchTokenizer({1: "prompt", 2: "é", 3: "B", 4: "context", 0: "<pad>", 7: "<eos>"})
    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to="none",
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=1, logging_steps=1, save_strategy="no",
        eval_strategy="no", gradient_checkpointing=False,
    )
    trainer = ModuleKeyedTrainer(
        model=TinyLm(), args=args, train_dataset=Rows(), eval_dataset=None,
        processing_class=tok, data_collator=build_lm_data_collator(tok),
    )
    trainer.train()
    train_log = next(row for row in trainer.state.log_history if "train_bpb" in row)
    expected_nll = math.log(8) + 3 * math.log(2)
    expected_text_nll = math.log(8) + 2 * math.log(2)
    assert train_log["train_likelihood_loss"] == pytest.approx(expected_nll / 4)
    assert train_log["train_perplexity"] == pytest.approx(math.exp(expected_nll / 4))
    assert train_log["train_bpb"] == pytest.approx(expected_text_nll / (math.log(2) * 4))
    assert train_log["train_bpb_available"] == 1

    metrics = trainer.evaluate(eval_dataset=Rows(), metric_key_prefix="eval_named")
    assert "eval_named_loss" in metrics
    assert "eval_named_perplexity" in metrics
    assert "eval_named_bpb" in metrics
    assert metrics["eval_named_likelihood_loss"] == pytest.approx(expected_nll / 4)
    assert metrics["eval_named_perplexity"] == pytest.approx(math.exp(expected_nll / 4))
    assert metrics["eval_named_bpb"] == pytest.approx(
        expected_text_nll / (math.log(2) * 4)
    )
    assert metrics["eval_named_loss"] == pytest.approx(2 * math.log(2))
    persisted = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert any('"train_bpb"' in row for row in persisted)
    assert any('"eval_named_bpb"' in row for row in persisted)

    class BrokenDecodeTokenizer(BatchTokenizer):
        def decode(self, ids, **kwargs):
            raise ValueError("incomplete byte fallback")

    trainer.processing_class = BrokenDecodeTokenizer(tok.pieces)
    unavailable = trainer.evaluate(eval_dataset=Rows(), metric_key_prefix="eval_broken")
    assert unavailable["eval_broken_bpb_available"] == 0
    assert "eval_broken_bpb" not in unavailable
    trainer.processing_class = tok
    available = trainer.evaluate(eval_dataset=Rows(), metric_key_prefix="eval_after")
    assert available["eval_after_bpb_available"] == 1
    assert "eval_after_bpb" in available

    def log_one_train_window(processing_class):
        trainer.processing_class = processing_class
        trainer.model.train()
        batch = build_lm_data_collator(processing_class)([Rows()[0]])
        loss = trainer.compute_loss(trainer.model, batch)
        logs = {"loss": float(loss.detach())}
        trainer.log(logs)
        return logs

    invalid_window = log_one_train_window(BrokenDecodeTokenizer(tok.pieces))
    assert invalid_window["train_bpb_available"] == 0
    assert "train_bpb" not in invalid_window
    valid_window = log_one_train_window(tok)
    assert valid_window["train_bpb_available"] == 1
    assert valid_window["train_bpb"] > 0
