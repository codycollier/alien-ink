# Google Colab Runtime & CLI Reference

Reference for Google Colab runtimes, `google-colab-cli` (`colab`) setup, and
accelerators supported by `alien_ink/colab/`.

## Quick Reference

```text
# install google-colab-cli (once)
> uv tool install google-colab-cli

# initialize oauth2 auth (default, caches token in OS keyring)
> colab sessions
> colab whoami

# initialize adc auth (optional, headless / --colab-auth adc)
> gcloud auth application-default login \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory

# dry-run and launch a manifest on Colab
> uv run python bin/zdeck.py run <manifest> --colab --colab-accelerator L4 --dry-run
> uv run python bin/zdeck.py run <manifest> --colab --colab-accelerator L4
> uv run python bin/zdeck.py run <manifest> --colab --colab-accelerator TPU_V5E --colab-auth adc

# quick CLI + GPU smoke test (~15s)
> colab new -s smoke --gpu T4
> echo "import torch; print(torch.cuda.get_device_name(0))" | colab exec -s smoke
> colab stop -s smoke

# short end-to-end zdeck test run
> uv run python bin/zdeck.py run pre_tinystories_1m_5k_mist --colab --colab-accelerator T4 --no-wandb
```

## Runtime Options

- **Accelerator types:** `GPU`, `TPU`, `CPU`
- **Memory shape:** Standard or `high_ram=True` (`--high-mem`)
- **Hardware profiles:** `default_hardware_profile()` maps accelerators to
  `alien_ink.hf.manifest` presets (`colab_t4`, `colab_l4`, `colab_a100`,
  `colab_tpu_v5e`).

## CPU & System RAM (Typical)

| Runtime | vCPUs | Standard RAM | High-RAM (`--high-mem`) |
|---|---|---|---|
| `CPU` | 2 (up to 8 on High-RAM) | ~12.7 GB | ~51 GB |
| `T4` | 2 (up to 8 on High-RAM) | ~12.7 GB | ~51 GB |
| `L4` | 12 | ~53 GB | ~53–62 GB |
| `G4` | 12+ | ~53+ GB | — |
| `A100` | 12 | ~83.5 GB | ~83.5 GB |
| `H100` | 12–26 | ~83–167 GB | ~167+ GB |
| `TPU_V5E` / `TPU_V6E` | 24–44 | ~47–172 GB | — |

Exact vCPU and host RAM allocations are managed by Colab and can vary slightly
by tier and availability.

## GPU & TPU Accelerators

| Spec (`parse_accelerator`) | Architecture | VRAM / HBM | Precision | Relative Speed |
|---|---|---|---|---|
| `T4` | Turing (SM 7.5) | 16 GB GDDR6 | FP16 (no native BF16) | 1x baseline (~65 TFLOPS FP16) |
| `L4` | Ada Lovelace (SM 8.9) | 24 GB GDDR6 | BF16 / FP16 / TF32 | ~2–3x T4 (~242 TFLOPS BF16/FP16) |
| `G4` | Blackwell | 96 GB GDDR7 | BF16 / FP16 / FP8 | High-memory workstation GPU |
| `A100` | Ampere (SM 8.0) | 40 GB or 80 GB HBM2e | BF16 / FP16 / TF32 | ~4–5x T4 (~312 TFLOPS BF16/FP16) |
| `H100` | Hopper (SM 9.0) | 80 GB HBM3 | BF16 / FP16 / FP8 / TF32 | ~8–12x T4 (~989 TFLOPS BF16/FP16) |
| `TPU_V5E` (`V5E1`) | TPU v5e (1 chip) | 16 GB HBM | BF16 | ~3x T4 (~197 TFLOPS BF16) |
| `TPU_V6E` (`V6E1`) | TPU v6e Trillium (1 chip) | 32 GB HBM | BF16 | ~10x+ T4 (~918 TFLOPS BF16) |

## Practical Notes

- **T4 vs Mist (RTX 3070):** T4 has 2x the VRAM (16 GB vs 8 GB) but lacks
  native BF16 and is slower per step than Mist's RTX 3070.
- **L4:** Good value step-up — 24 GB VRAM with native BF16/TF32.
- **A100 / H100:** Best for larger models, larger micro-batches, or fast
  multi-epoch sweeps.
- **TPUs (`V5E1`, `V6E1`):** Require XLA/TPU-compatible training loops rather
  than CUDA kernels.
