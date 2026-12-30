# Mist Hardware Reference

`mist` is the primary local workstation used for Alien Ink development and
training runs.

## CPU

- **Model:** Intel Core i7-10700KF @ 3.80 GHz
- **Topology:** 1 socket, 8 physical cores, 16 threads
- **Clock range:** 0.80 GHz – 5.10 GHz

## Memory

- **System RAM:** 94 GiB usable (96 GB installed)
- **Swap:** 2.0 GiB
- **Practical note:** Ample host memory for dataset preprocessing, tokenization,
  and in-memory subsets without pressure.

## GPU

- **Model:** NVIDIA GeForce RTX 3070 (Ampere, compute capability 8.6)
- **VRAM:** 8,192 MiB (8 GB GDDR6)
- **Precision:** Native FP16, BF16, and TF32 Tensor Cores
- **Driver:** 580.196.11

## Training Constraints

- **Primary bottleneck:** 8 GB VRAM. Keep peak reserved memory comfortably under
  ~7 GiB to avoid OOMs.
- **Batching:** Prefer small micro-batches with gradient accumulation and
  BF16/FP16 mixed precision.
- **Manifest naming:** Manifests tuned for this machine use the `_mist` suffix
  in `alien_ink/zdeck/`.
