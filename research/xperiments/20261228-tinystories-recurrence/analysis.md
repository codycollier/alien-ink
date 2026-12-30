# Analysis

## Findings

Repeating two blocks lowered perplexity from 10.676 to 10.272. Repeating four
lowered it from 9.019 to 8.857. Both gains required additional compute.

## Limitations

One seed per architecture. The tokenizer was hashed retrospectively.

## Next experiments

Test whether keeping the first and last blocks independent improves sharing.
