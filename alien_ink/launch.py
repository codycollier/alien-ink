"""Shared single-manifest execution and stage-checked Mist entrypoint."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from alien_ink.zdeck import load_manifest


def add_run_arguments(parser):
    parser.add_argument("deck", help="Manifest name, module or Python file")
    parser.add_argument("--dry-run", action="store_true", help="Preview without training")
    parser.add_argument("--foreground", action="store_true", help="Train in this process")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B for this run")
    parser.add_argument(
        "--colab",
        action="store_true",
        help="Run training remotely on a Google Colab GPU/TPU runtime",
    )
    parser.add_argument(
        "--colab-accelerator",
        default="T4",
        help="Colab accelerator shorthand (T4, L4, G4, A100, H100, TPU_V5E, TPU_V6E, CPU)",
    )
    parser.add_argument(
        "--colab-auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Colab CLI auth strategy (default: colab CLI default oauth2)",
    )
    parser.add_argument(
        "--colab-git-ref",
        default="main",
        help="Git branch/tag/SHA of alien-ink to install on the Colab runtime",
    )
    parser.add_argument(
        "--colab-hardware",
        default=None,
        help="Optional HardwareConfig preset name (e.g. colab_l4, colab_tpu_v5e)",
    )
    parser.add_argument(
        "--colab-keep-alive",
        action="store_true",
        help="Leave the Colab runtime allocated after training finishes",
    )
    parser.add_argument(
        "--colab-no-download",
        action="store_true",
        help="Skip downloading output/train/<run_name>/ back from Colab",
    )


def launch(
    deck,
    *,
    stage=None,
    dry_run=False,
    foreground=False,
    no_wandb=False,
    colab=False,
    colab_accelerator="T4",
    colab_auth=None,
    colab_git_ref="main",
    colab_hardware=None,
    colab_keep_alive=False,
    colab_no_download=False,
):
    if colab:
        from alien_ink.colab import ColabJobConfig, parse_accelerator, run_manifest_on_colab

        job = ColabJobConfig(
            runtime=parse_accelerator(colab_accelerator),
            git_ref=colab_git_ref,
            hardware_profile=colab_hardware,
            teardown_on_exit=not colab_keep_alive,
            download_outputs=not colab_no_download,
            auth=colab_auth,
        )
        return run_manifest_on_colab(
            deck,
            job=job,
            stage=stage,
            dry_run=dry_run,
            no_wandb=no_wandb,
        )

    manifest, label = load_manifest(deck)
    if stage is not None and manifest.stage != stage:
        raise ValueError(f"{label} requires stage {manifest.stage}")
    if no_wandb:
        manifest = manifest.with_wandb(enabled=False)
    if (
        not manifest.run_name.strip()
        or Path(manifest.run_name).name != manifest.run_name
        or manifest.run_name == ".."
    ):
        raise ValueError(f"Invalid run name {manifest.run_name!r}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = Path("output/train") / f"{manifest.run_name}-{stamp}.log"
    if dry_run:
        mode = "foreground" if foreground else f"log {log}"
        print(
            f"dry run  {mode}  target {label}  stage {manifest.stage}  "
            f"output {manifest.output_dir()}  wandb {manifest.wandb.enabled}"
        )
        return

    manifest.validate()
    if foreground:
        manifest.train()
        return

    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "alien_ink.launch", manifest.stage, deck, "--foreground"]
    if no_wandb:
        command.append("--no-wandb")
    with log.open("x") as stream:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"pid {process.pid}  log {log}  target {label}")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("pre", "sft"))
    add_run_arguments(parser)
    try:
        launch(**vars(parser.parse_args()))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
