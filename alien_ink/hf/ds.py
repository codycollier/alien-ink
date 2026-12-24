"""Hugging Face dataset helpers — Hub text corpora for causal-LM pretraining.

Supports three load modes:
  - ``stream``     — train stays an ``IterableDataset``
  - ``subset``     — materialize a bounded train prefix (``max_train_samples``)
  - ``complete``   — materialize the full Hub split (non-streaming download)

Built-in corpora: English Wikipedia, WikiText-103, C4 English, and
geo-us-states. Use :func:`hub_text` for any other Hub text corpus, or add a
factory that returns ``PretrainDataConfig`` to extend.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from datasets import Dataset, IterableDataset, load_dataset

from alien_ink.com.log import blank, detail, get_logger, step
from alien_ink.hf.tok import tokenize_and_chunk

log = get_logger("hf.ds")

LoadMode = Literal["stream", "subset", "complete"]

# Default size for non-streamed "subset" corpora (train prefix + eval cap).
DEFAULT_SUBSET_TRAIN_SAMPLES = 20_000
DEFAULT_SUBSET_EVAL_SAMPLES = 1_000


@dataclass(frozen=True)
class HubTextSource:
    """Identity of a text corpus on the Hugging Face Hub."""

    dataset: str
    name: str | None = None
    split: str = "train"
    text_column: str = "text"
    revision: str | None = None


@dataclass(frozen=True)
class PretrainDataConfig:
    """How to load a Hub text corpus and pack it for causal LM pretraining.

    If ``completion_eval_path`` is set, Trainer eval comes from that external
    prompt/completion JSON (loaded at runtime) and the full train split is
    used — no Hub hold-out. ``eval_source`` / ``max_eval_samples`` are ignored
    for building the Trainer eval set.

    Otherwise: if ``eval_source`` is set, eval rows are taken from that split
    (capped by ``max_eval_samples``). Else the first ``max_eval_samples`` rows
    of the train stream/split are held out so train/eval do not overlap.

    ``mode``:
      - ``stream``   — train is streamed; ``max_train_samples`` must be ``None``
      - ``subset``   — materialize ``max_train_samples`` train rows
      - ``complete`` — download/materialize the full train split

    ``respect_document_boundaries``:
      - ``True``  (default) — chunk each Hub row independently; blocks never
        span two documents. Short-row corpora (e.g. WikiText) should set
        ``False`` or most rows produce zero blocks.
      - ``False`` — concatenate tokens across rows before slicing (classic packing)
    """

    source: HubTextSource
    eval_source: HubTextSource | None = None
    completion_eval_path: str | None = None
    mode: LoadMode = "stream"
    max_eval_samples: int = 1_000
    max_train_samples: int | None = None
    stream_shuffle_buffer: int = 10_000
    block_size: int = 1024
    respect_document_boundaries: bool = True
    tokenizer_num_proc: int = 4
    seed: int = 101

    def validate(self) -> None:
        if self.mode not in {"stream", "subset", "complete"}:
            raise ValueError(
                f"mode must be one of stream, subset, complete; got {self.mode!r}"
            )
        for field_name, value in (("completion_eval_path", self.completion_eval_path),):
            if value is None:
                continue
            path = Path(value)
            if not str(value).strip():
                raise ValueError(f"{field_name} must be a non-empty path")
            if not path.is_file():
                raise ValueError(f"{field_name} does not exist: {path}")
        if self.max_eval_samples < 1:
            raise ValueError(
                f"max_eval_samples must be >= 1, got {self.max_eval_samples}"
            )
        if self.mode == "subset":
            if self.max_train_samples is None or self.max_train_samples < 1:
                raise ValueError(
                    "mode='subset' requires max_train_samples >= 1, "
                    f"got {self.max_train_samples}"
                )
        elif self.max_train_samples is not None and self.max_train_samples < 1:
            raise ValueError(
                f"max_train_samples must be >= 1 when set, "
                f"got {self.max_train_samples}"
            )
        if self.mode == "stream" and self.max_train_samples is not None:
            raise ValueError(
                "mode='stream' requires max_train_samples=None; "
                "use mode='subset' for a materialized prefix"
            )
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if self.stream_shuffle_buffer < 1:
            raise ValueError(
                "stream_shuffle_buffer must be >= 1, "
                f"got {self.stream_shuffle_buffer}"
            )
        if self.tokenizer_num_proc < 1:
            raise ValueError(
                f"tokenizer_num_proc must be >= 1, got {self.tokenizer_num_proc}"
            )


def _data_config(
    source: HubTextSource,
    *,
    eval_source: HubTextSource | None = None,
    mode: LoadMode = "stream",
    max_eval_samples: int = 1_000,
    max_train_samples: int | None = None,
    respect_document_boundaries: bool = True,
) -> PretrainDataConfig:
    return PretrainDataConfig(
        source=source,
        eval_source=eval_source,
        mode=mode,
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
        respect_document_boundaries=respect_document_boundaries,
    )


def wikipedia_english(
    *,
    name: str = "20231101.en",
    mode: LoadMode = "stream",
    max_eval_samples: int = 1_000,
    max_train_samples: int | None = None,
) -> PretrainDataConfig:
    """English Wikipedia dump (single train split; eval via hold-out prefix)."""
    if mode == "subset" and max_train_samples is None:
        max_train_samples = DEFAULT_SUBSET_TRAIN_SAMPLES
    return _data_config(
        HubTextSource(dataset="wikimedia/wikipedia", name=name),
        mode=mode,
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
    )


def wikipedia_english_subset(
    *,
    name: str = "20231101.en",
    max_train_samples: int = DEFAULT_SUBSET_TRAIN_SAMPLES,
    max_eval_samples: int = DEFAULT_SUBSET_EVAL_SAMPLES,
) -> PretrainDataConfig:
    """Materialized English Wikipedia prefix (default 20k train + 1k hold-out)."""
    return wikipedia_english(
        name=name,
        mode="subset",
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
    )


def wikipedia_english_complete(
    *,
    name: str = "20231101.en",
    max_eval_samples: int = 1_000,
) -> PretrainDataConfig:
    """Fully materialized English Wikipedia train split."""
    return wikipedia_english(
        name=name,
        mode="complete",
        max_eval_samples=max_eval_samples,
    )


def wikitext_103(
    *,
    name: str = "wikitext-103-v1",
    mode: LoadMode = "stream",
    max_eval_samples: int = 1_000,
    max_train_samples: int | None = None,
) -> PretrainDataConfig:
    """WikiText-103 (train + validation splits).

    Uses cross-document packing because Hub rows are line-oriented and usually
    shorter than ``block_size``.
    """
    if mode == "subset" and max_train_samples is None:
        max_train_samples = DEFAULT_SUBSET_TRAIN_SAMPLES
    return _data_config(
        HubTextSource(dataset="Salesforce/wikitext", name=name, split="train"),
        eval_source=HubTextSource(
            dataset="Salesforce/wikitext", name=name, split="validation"
        ),
        mode=mode,
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
        respect_document_boundaries=False,
    )


def wikitext_103_subset(
    *,
    name: str = "wikitext-103-v1",
    max_train_samples: int = DEFAULT_SUBSET_TRAIN_SAMPLES,
    max_eval_samples: int = DEFAULT_SUBSET_EVAL_SAMPLES,
) -> PretrainDataConfig:
    """Materialized WikiText-103 prefix (default 20k train + 1k validation)."""
    return wikitext_103(
        name=name,
        mode="subset",
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
    )


def wikitext_103_complete(
    *,
    name: str = "wikitext-103-v1",
    max_eval_samples: int = 1_000,
) -> PretrainDataConfig:
    """Fully materialized WikiText-103 train + validation splits."""
    return wikitext_103(
        name=name,
        mode="complete",
        max_eval_samples=max_eval_samples,
    )


def c4_english(
    *,
    name: str = "en",
    mode: LoadMode = "stream",
    max_eval_samples: int = 1_000,
    max_train_samples: int | None = None,
) -> PretrainDataConfig:
    """Colossal Clean Crawled Corpus, English (train + validation splits)."""
    if mode == "subset" and max_train_samples is None:
        max_train_samples = DEFAULT_SUBSET_TRAIN_SAMPLES
    return _data_config(
        HubTextSource(dataset="allenai/c4", name=name, split="train"),
        eval_source=HubTextSource(dataset="allenai/c4", name=name, split="validation"),
        mode=mode,
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
    )


def c4_english_subset(
    *,
    name: str = "en",
    max_train_samples: int = DEFAULT_SUBSET_TRAIN_SAMPLES,
    max_eval_samples: int = DEFAULT_SUBSET_EVAL_SAMPLES,
) -> PretrainDataConfig:
    """Materialized C4 English prefix (default 20k train + 1k validation)."""
    return c4_english(
        name=name,
        mode="subset",
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
    )


def c4_english_complete(
    *,
    name: str = "en",
    max_eval_samples: int = 1_000,
) -> PretrainDataConfig:
    """Fully materialized C4 English train + validation splits."""
    return c4_english(
        name=name,
        mode="complete",
        max_eval_samples=max_eval_samples,
    )


def hub_text(
    dataset: str,
    *,
    name: str | None = None,
    split: str = "train",
    text_column: str = "text",
    eval_source: HubTextSource | None = None,
    mode: LoadMode = "complete",
    max_eval_samples: int = 1_000,
    max_train_samples: int | None = None,
    respect_document_boundaries: bool = True,
) -> PretrainDataConfig:
    """Generic factory for any Hub text corpus (e.g. personal datasets).

    Defaults to ``mode="complete"`` with a hold-out eval, which suits small
    custom corpora. For corpora with fewer rows than ``max_eval_samples``,
    lower it or the hold-out will swallow the whole train split.
    """
    return _data_config(
        HubTextSource(
            dataset=dataset,
            name=name,
            split=split,
            text_column=text_column,
        ),
        eval_source=eval_source,
        mode=mode,
        max_eval_samples=max_eval_samples,
        max_train_samples=max_train_samples,
        respect_document_boundaries=respect_document_boundaries,
    )


def geo_us_states(*, max_eval_samples: int = 4) -> PretrainDataConfig:
    """``codycollier/geo-us-states`` — 56 long documents, one per US state/territory.

    Rows are ~17k tokens each, so document-bounded chunking still yields many
    blocks per row. The corpus is tiny; eval holds out just a few rows so the
    train split keeps nearly all states.
    """
    return hub_text(
        "codycollier/geo-us-states",
        mode="complete",
        max_eval_samples=max_eval_samples,
    )


def tinystories(*, max_eval_samples: int = 1_000) -> PretrainDataConfig:
    """Stream the pinned TinyStories training split and pack across stories."""
    source = HubTextSource(
        dataset="roneneldan/TinyStories",
        name="default",
        split="train",
        text_column="text",
        revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
    )
    return PretrainDataConfig(
        source=source,
        eval_source=replace(source, split="validation"),
        mode="stream",
        max_eval_samples=max_eval_samples,
        stream_shuffle_buffer=10_000,
        block_size=512,
        respect_document_boundaries=False,
        tokenizer_num_proc=1,
        seed=101,
    )


def stream_hub_text(
    source: HubTextSource,
    *,
    trust_remote_code: bool = False,
) -> IterableDataset:
    """Open a streaming view of a Hub text split (no materialization)."""
    return _load_hub(source, True, trust_remote_code)


def load_hub_text(
    source: HubTextSource,
    *,
    trust_remote_code: bool = False,
) -> Dataset:
    """Download/materialize a full Hub text split (non-streaming)."""
    return _load_hub(source, False, trust_remote_code)


def _load_hub(source: HubTextSource, streaming: bool, trust_remote_code: bool):
    kwargs: dict = {
        "split": source.split,
        "streaming": streaming,
        "trust_remote_code": trust_remote_code,
    }
    if source.revision is not None:
        kwargs["revision"] = source.revision
    if source.name is not None:
        return load_dataset(source.dataset, source.name, **kwargs)
    return load_dataset(source.dataset, **kwargs)


def materialize_prefix(stream: IterableDataset, n: int) -> Dataset:
    """Take the first ``n`` rows from a stream into a map-style Dataset."""
    rows = list(itertools.islice(stream, n))
    return Dataset.from_list(rows)


def shuffled_stream(
    stream: IterableDataset,
    *,
    seed: int,
    buffer_size: int,
) -> IterableDataset:
    """Return a deterministic bounded-buffer shuffle for sampling or training."""
    return stream.shuffle(seed=seed, buffer_size=buffer_size)


def skip_and_shuffle(
    stream: IterableDataset,
    *,
    skip: int,
    seed: int,
    buffer_size: int,
) -> IterableDataset:
    """Skip held-out rows, then shuffle with a bounded buffer."""
    return stream.skip(skip).shuffle(seed=seed, buffer_size=buffer_size)


def _source_label(source: HubTextSource) -> str:
    if source.name:
        return f"{source.dataset} ({source.name})"
    return source.dataset


def uses_completion_eval(data: PretrainDataConfig) -> bool:
    """True when Trainer eval comes from an external prompt/completion JSON."""
    return data.completion_eval_path is not None


def _empty_hub_eval(text_column: str) -> Dataset:
    """Placeholder Hub eval when completion JSON supplies Trainer eval instead."""
    return Dataset.from_dict({text_column: []})


def uses_prefix_holdout(data: PretrainDataConfig) -> bool:
    return data.eval_source is None and not uses_completion_eval(data)


def _load_splits(data: PretrainDataConfig, trust_remote_code: bool, verbose: bool):
    complete = data.mode == "complete"
    load = load_hub_text if complete else stream_hub_text
    if verbose:
        step(f"Loading {_source_label(data.source)} ({data.mode})...", logger=log)
    train = load(data.source, trust_remote_code=trust_remote_code)

    def shuffle(rows):
        if complete:
            return rows.shuffle(seed=data.seed)
        return shuffled_stream(rows, seed=data.seed, buffer_size=data.stream_shuffle_buffer)

    if uses_completion_eval(data):
        evaluation = _empty_hub_eval(data.source.text_column)
    else:
        holdout = uses_prefix_holdout(data)
        rows = train if holdout else load(data.eval_source, trust_remote_code=trust_remote_code)
        sampled = shuffle(rows)
        if complete:
            n = min(data.max_eval_samples, len(sampled))
            evaluation = sampled.select(range(n))
            if holdout:
                train = sampled.select(range(n, len(sampled)))
        else:
            evaluation = materialize_prefix(sampled, data.max_eval_samples)
            if holdout:
                train = sampled.skip(data.max_eval_samples)

    # Dedicated eval splits keep subset selection on the original train prefix.
    if data.mode == "subset":
        train = materialize_prefix(train, data.max_train_samples).shuffle(seed=data.seed)
    elif not uses_prefix_holdout(data):
        train = shuffle(train)
    if verbose:
        size = "streaming" if data.mode == "stream" else f"{len(train):,}"
        detail(f"train examples: {size}, Hub eval examples: {len(evaluation):,}", logger=log)
    return train, evaluation


def load_streaming_train_eval(
    data: PretrainDataConfig,
    *,
    trust_remote_code: bool = False,
    verbose: bool = True,
) -> tuple[IterableDataset, Dataset]:
    """Stream training text; materialize a bounded eval set."""
    if data.mode != "stream":
        raise ValueError(
            f"load_streaming_train_eval requires mode='stream', got {data.mode!r}"
        )
    if data.max_train_samples is not None:
        raise ValueError(
            "load_streaming_train_eval requires max_train_samples=None; "
            "use mode='subset' or load_train_eval instead"
        )

    return _load_splits(data, trust_remote_code, verbose)


def load_materialized_train_eval(
    data: PretrainDataConfig,
    *,
    trust_remote_code: bool = False,
    verbose: bool = True,
) -> tuple[Dataset, Dataset]:
    """Materialize bounded train and eval map-style Datasets from Hub streams.

    Requires ``mode='subset'`` and ``max_train_samples``. Eval follows the same
    rules as the streaming loader (dedicated ``eval_source`` or hold-out prefix).
    """
    if data.mode != "subset":
        raise ValueError(
            f"load_materialized_train_eval requires mode='subset', got {data.mode!r}"
        )
    if data.max_train_samples is None:
        raise ValueError(
            "load_materialized_train_eval requires max_train_samples; "
            "use mode='stream'/'complete' or load_train_eval instead"
        )

    return _load_splits(data, trust_remote_code, verbose)


def load_complete_train_eval(
    data: PretrainDataConfig,
    *,
    trust_remote_code: bool = False,
    verbose: bool = True,
) -> tuple[Dataset, Dataset]:
    """Download full Hub splits into map-style Datasets (non-streaming)."""
    if data.mode != "complete":
        raise ValueError(
            f"load_complete_train_eval requires mode='complete', got {data.mode!r}"
        )

    return _load_splits(data, trust_remote_code, verbose)


def load_train_eval(
    data: PretrainDataConfig,
    *,
    trust_remote_code: bool = False,
    verbose: bool = True,
) -> tuple[Dataset | IterableDataset, Dataset]:
    """Load train/eval for pretraining — streamed, subset, or complete.

    Dispatches on ``mode``. Eval is always a bounded map-style Dataset.
    """
    data.validate()
    if data.mode == "subset":
        return load_materialized_train_eval(
            data,
            trust_remote_code=trust_remote_code,
            verbose=verbose,
        )
    if data.mode == "complete":
        return load_complete_train_eval(
            data,
            trust_remote_code=trust_remote_code,
            verbose=verbose,
        )
    return load_streaming_train_eval(
        data,
        trust_remote_code=trust_remote_code,
        verbose=verbose,
    )


def text_to_prompt(text: str, *, soft_limit: int = 200, hard_limit: int = 120) -> str | None:
    """Turn a document into a short prompt-like prefix, or None if too short."""
    text = text.strip().replace("\n", " ")
    if len(text) < 40:
        return None

    for sep in (". ", ".\n", "! ", "? "):
        if sep in text[:soft_limit]:
            return text.split(sep, 1)[0] + sep.strip()
    return text[:hard_limit]


def load_text_prompts(
    source: HubTextSource,
    *,
    count: int,
    seed: int,
    trust_remote_code: bool = False,
) -> list[str]:
    """Sample short prompt strings from a streamed Hub text corpus."""
    start = seed * 17
    stream = stream_hub_text(source, trust_remote_code=trust_remote_code)
    rows = itertools.islice(stream, start, start + count * 3)

    prompts: list[str] = []
    for row in rows:
        prompt = text_to_prompt(row[source.text_column])
        if prompt and prompt not in prompts:
            prompts.append(prompt)
        if len(prompts) >= count:
            break
    return prompts


def prepare_blocks(data: PretrainDataConfig, rows, tokenizer, *, evaluation=False):
    source = (data.eval_source or data.source) if evaluation else data.source
    return tokenize_and_chunk(
        rows,
        tokenizer,
        block_size=data.block_size,
        text_column=source.text_column,
        respect_document_boundaries=data.respect_document_boundaries,
        num_proc=data.tokenizer_num_proc,
    )


def prepare_lm_datasets(
    data: PretrainDataConfig,
    tokenizer,
    *,
    verbose: bool = True,
    add_special_tokens: bool = True,
):
    """Load/tokenize a Hub corpus into train and eval LM blocks.

    Train is an iterable stream when ``mode='stream'``, otherwise a
    materialized map-style dataset. Eval is always map-style.

    When ``data.completion_eval_path`` is set, train uses the full
    Hub split and eval is built from that JSON.
    """
    from alien_ink.hf.completion import build_completion_eval_dataset

    train_raw, eval_raw = load_train_eval(data, verbose=verbose)
    if verbose:
        blank(logger=log)
        if isinstance(train_raw, IterableDataset):
            step("Preprocessing datasets (train streams lazily)...", logger=log)
        else:
            step("Preprocessing datasets...", logger=log)
    train_dataset = prepare_blocks(data, train_raw, tokenizer)
    if uses_completion_eval(data):
        assert data.completion_eval_path is not None
        if verbose:
            step(
                f"Building completion eval from {data.completion_eval_path}...",
                logger=log,
            )
        eval_dataset = build_completion_eval_dataset(
            data.completion_eval_path,
            tokenizer,
            add_special_tokens=add_special_tokens,
            max_samples=data.max_eval_samples,
        )
        if verbose:
            if not isinstance(train_dataset, IterableDataset):
                detail(f"train blocks: {len(train_dataset):,}", logger=log)
            detail(f"eval examples: {len(eval_dataset):,} (completion JSON)", logger=log)
        return train_dataset, eval_dataset

    eval_dataset = prepare_blocks(data, eval_raw, tokenizer, evaluation=True)
    if verbose:
        if not isinstance(train_dataset, IterableDataset):
            detail(f"train blocks: {len(train_dataset):,}", logger=log)
        detail(f"eval blocks:  {len(eval_dataset):,}", logger=log)
    if len(eval_dataset) == 0:
        raise ValueError(
            "No eval blocks produced; increase max_eval_samples or lower block_size."
        )
    return train_dataset, eval_dataset
