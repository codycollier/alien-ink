#!/usr/bin/env -S uv run --no-sync python
"""Compare three eight-block TinyStories models on Mist."""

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

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


def manifests(stamp, samples, wandb):
    from alien_ink.zdeck.pre_tinystories_1m_1ep_mist import MANIFEST

    base = MANIFEST.with_data(mode="subset", max_train_samples=samples)
    runs = []
    for layers, loops in ((8, 1), (4, 2), (2, 4)):
        family = "gpt-neo" if loops == 1 else "looped-gpt-neo"
        name = f"pre-tinystories-{family}-{layers}x{loops}-mist-{stamp}"
        run = (
            base.variant(run_name=name, title=f"TinyStories {family} {layers}x{loops}")
            .with_model(family=family, n_layer=layers, n_loops=loops)
            .with_wandb(name=name, enabled=wandb)
        )
        run.validate()
        runs.append(run)
    return runs


def result(run, trainer, summary, elapsed):
    if summary is None or summary.status != "completed":
        raise SystemExit(130 if summary and summary.status == "interrupted" else 1)
    losses = [r["eval_loss"] for r in trainer.state.log_history if "eval_loss" in r]
    if summary.train_loss is None or not losses or not all(math.isfinite(v) for v in [summary.train_loss, *losses]):
        raise ValueError("Missing or non-finite training or validation loss")
    return dict(
        run=run.run_name,
        params=summary.model["trainable_params"],
        depth=run.model.n_layer * run.model.n_loops,
        steps=summary.global_step,
        tokens=summary.tokens_trained,
        train_loss=summary.train_loss,
        final_eval=losses[-1],
        best_eval=min(losses),
        train_s=summary.train_runtime_sec,
        elapsed_s=elapsed,
        tokens_per_s=summary.tokens_per_sec,
    )


def compare(row, baseline):
    return dict(
        **row,
        eval_delta=row["final_eval"] - float(baseline["final_eval"]),
        reduction_pct=100 * (1 - row["params"] / int(baseline["params"])),
        time_ratio=row["train_s"] / float(baseline["train_s"]),
    )


def report(path, row):
    rows = []
    if path.exists():
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    rows.append(compare(row, rows[0] if rows else row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    print(f"\nComparison saved to {path}")
    print(*rows[0], sep="\t")
    for entry in rows:
        print(*(str(v) if k == "run" else f"{float(v):.7g}" for k, v in entry.items()), sep="\t")


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--train-samples", type=int, default=400_000)
    parser.add_argument("--stamp", help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=int, choices=range(3), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_samples < 1:
        parser.error("--train-samples must be positive")
    stamp = args.stamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = Path("output/logs") / f"tinystories-looped-mist-{stamp}.csv"
    command = [sys.executable, "-u", str(SCRIPT), *sys.argv[1:]]
    if not args.stamp:
        command.extend(["--stamp", stamp])
    start = monotonic()
    runs = manifests(stamp, args.train_samples, not args.no_wandb)
    if args.dry_run:
        for run in runs:
            print(run.output_dir(), run.model.family, run.model.n_layer, "x", run.model.n_loops,
                  "stories", run.data.max_train_samples, "wandb", run.wandb.enabled)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        run = runs[args.worker]
        print(f"Starting {run.run_name}")
        trainer, summary = run.train()
        report(path, result(run, trainer, summary, monotonic() - start))
    elif args.foreground:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        for index in range(len(runs)):
            child = subprocess.Popen([*command, "--worker", str(index)], process_group=0)
            try:
                code = child.wait()
            except KeyboardInterrupt:
                child.send_signal(signal.SIGINT)
                child.wait()
                raise SystemExit(130)
            if code:
                raise SystemExit(128 - code if code < 0 else code)
    else:
        log = path.with_suffix(".log")
        with log.open("x") as stream:
            process = subprocess.Popen(
                [*command, "--foreground"], start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            )
        print(f"PID {process.pid}  Log {log}  Results {path}")


if __name__ == "__main__":
    main()
