#!/usr/bin/env -S uv run --no-sync python
"""Train looped GPT-Neo 4x2 on TinyStories for about three hours on Mist."""

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]


def manifest(stamp, samples=1_900_000, wandb=True):
    from alien_ink.zdeck.pre_tinystories_looped_731k_1ep_mist import MANIFEST

    name = f"pre-tinystories-looped-4x2-extended-mist-{stamp}"
    run = (
        MANIFEST.variant(run_name=name, title="TinyStories looped GPT-Neo 4x2 (2 epochs)")
        .with_data(mode="subset", max_train_samples=samples)
        .with_schedule(num_train_epochs=2.0)
        .with_trainer_knobs(eval_perplexity=True)
        .with_wandb(name=name, enabled=wandb)
    )
    run.validate()
    return run


def report(path, history, summary, elapsed):
    if summary is None or summary.status != "completed":
        raise SystemExit(130 if summary and summary.status == "interrupted" else 1)
    rows = [
        dict(step=r["step"], epoch=r["epoch"], estimated_tokens=r["step"] * summary.tokens_per_step,
             eval_loss=r["eval_loss"], eval_perplexity=r["eval_perplexity"])
        for r in history if "eval_loss" in r
    ]
    if not rows or rows[-1]["step"] != summary.global_step:
        raise ValueError("Missing final validation metrics")
    if summary.train_loss is None or not math.isfinite(summary.train_loss) or any(
        not math.isfinite(r[key]) for r in rows for key in ("eval_loss", "eval_perplexity")
    ):
        raise ValueError("Missing or non-finite training or validation metrics")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation curve saved to {path}")
    print(f"Train loss {summary.train_loss:.6f}, ~{summary.tokens_trained:,} tokens, "
          f"{summary.tokens_per_sec:,.0f} tokens/s, elapsed {elapsed:.1f}s")
    for label, row in (("Final", rows[-1]), ("Best", min(rows, key=lambda r: r["eval_loss"]))):
        print(f"{label} validation at step {row['step']}: loss {row['eval_loss']:.6f}, "
              f"perplexity {row['eval_perplexity']:.6f}")


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--train-samples", type=int, default=1_900_000)
    parser.add_argument("--stamp", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_samples < 1:
        parser.error("--train-samples must be positive")
    stamp = args.stamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = Path("output/logs") / f"tinystories-looped-extended-mist-{stamp}.csv"
    if args.dry_run or args.foreground:
        start = monotonic()
        run = manifest(stamp, args.train_samples, not args.no_wandb)
        print(run.output_dir(), run.model.family, run.model.n_layer, "x", run.model.n_loops,
              "stories", run.data.max_train_samples, "epochs", run.schedule.num_train_epochs,
              "validation stories", run.data.max_eval_samples, "wandb", run.wandb.enabled)
        if args.dry_run:
            return
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        path.parent.mkdir(parents=True, exist_ok=True)
        trainer, summary = run.train()
        report(path, trainer.state.log_history, summary, monotonic() - start)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".log")
    with log.open("x") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", str(SCRIPT), *sys.argv[1:], "--foreground", "--stamp", stamp],
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        )
    print(f"PID {process.pid}  Log {log}  Results {path}")


if __name__ == "__main__":
    main()
