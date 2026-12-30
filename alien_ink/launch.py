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


def launch(deck, *, stage=None, dry_run=False, foreground=False, no_wandb=False):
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
