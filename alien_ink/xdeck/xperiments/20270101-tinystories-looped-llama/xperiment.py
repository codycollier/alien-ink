from alien_ink.research import Xperiment

XPERIMENT = Xperiment(
    slug="20270101-tinystories-looped-llama",
    title="Eight passes through four shared Llama blocks on Mist",
    date="2027-01-01",
    series="tinystories-recurrence",
    tags=("tinystories", "pretraining", "llama", "recurrence", "mist"),
    description="Does deeper recurrence earn its extra training time at 1.48M parameters?",
    hypothesis="Eight passes lower held-out perplexity at fixed tokens versus four.",
    method=(
        "Run eight passes overnight. Run one and four separately as controls. "
        "Hold seed 101, tokenizer, 1.9M training stories, three epochs, batch 32 "
        "and cosine decay fixed. Compare validation perplexity at epoch boundaries "
        "and time to first evaluation below 8.81665. Start the clock at training "
        "and include validation time. Record peak CUDA memory reserved by PyTorch "
        "during training and validation. Reload the final and best numbered "
        "checkpoints on the same validation blocks, once if they coincide. "
        "The prior GPT-Neo run "
        "provides context only because both architecture and capacity changed."
    ),
    success_criteria=(
        "Finish three epochs without nonfinite loss or OOM, stay below 7 GiB "
        "reserved, and reproduce both validation losses within 1e-5 after reload. "
        "Target below 8.81665. Claim a recurrence gain only if eight passes "
        "beat both controls at epoch three. Report time cost separately."
    ),
    executor="tinystories",
    perplexity_target=8.81665,
    manifests=("pre_tinystories_looped_llama_3ep_mist",),
    references=("20261231-tinystories-batch",),
    architecture="(ABCD)x8",
)
