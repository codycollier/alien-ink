"""Shared launcher and validation reporting for extended TinyStories runs."""

import argparse
import csv
import math
import os
import signal
import subprocess
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alien_ink.research.cases import compose
from alien_ink.research.results import safe_name
from alien_ink.xdeck import load_cases, load_xperiment


def recipe(slug):
    """Preserve the original manifest call signatures for direct runner users."""
    x = load_xperiment(slug)
    cases = load_cases(x)
    if len(cases) == 1:
        return x, partial(compose, x, next(iter(cases.values())))

    def manifest(case, stamp, samples, wandb):
        return compose(x, cases[case], stamp, samples, wandb)

    return x, manifest


def report(path, history, summary, elapsed):
    if summary is None or summary.status != "completed":
        raise SystemExit(130 if summary and summary.status == "interrupted" else 1)
    rows = [
        dict(
            step=r["step"],
            epoch=r["epoch"],
            estimated_tokens=r["step"] * summary.tokens_per_step,
            eval_loss=r["eval_loss"],
            eval_perplexity=r["eval_perplexity"],
        )
        for r in history
        if "eval_loss" in r
    ]
    if not rows or rows[-1]["step"] != summary.global_step:
        raise ValueError("Missing final validation metrics")
    if (
        summary.train_loss is None
        or not math.isfinite(summary.train_loss)
        or any(not math.isfinite(r[key]) for r in rows for key in ("eval_loss", "eval_perplexity"))
    ):
        raise ValueError("Missing or non-finite training or validation metrics")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation curve saved to {path}")
    print(
        f"Train loss {summary.train_loss:.6f}, ~{summary.tokens_trained:,} tokens, "
        f"{summary.tokens_per_sec:,.0f} tokens/s, elapsed {elapsed:.1f}s"
    )
    for label, row in (("Final", rows[-1]), ("Best", min(rows, key=lambda r: r["eval_loss"]))):
        print(
            f"{label} validation at step {row['step']}: loss {row['eval_loss']:.6f}, "
            f"perplexity {row['eval_perplexity']:.6f}"
        )


def execute(x, argv=None, *, root=ROOT, run_worker=subprocess.run):
    cases = load_cases(x)
    parser = argparse.ArgumentParser(description=x.title)
    parser.add_argument("--case", choices=cases)
    parser.add_argument("--capture", metavar="XPERIMENT", nargs="?", const=x.slug)
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--train-samples", type=int, default=1_900_000)
    parser.add_argument("--stamp", help=argparse.SUPPRESS)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.train_samples < 1:
        parser.error("--train-samples must be positive")
    if args.capture:
        load_xperiment(args.capture)
    stamp = safe_name(args.worker or args.stamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    selected = [cases[args.case]] if args.case else [c for c in cases.values() if c.default]
    for case in selected:
        path = root / "output/logs" / f"{case.log_stem}-{stamp}.csv"
        if args.dry_run or args.foreground or args.worker:
            os.chdir(root)
            run = compose(x, case, stamp, args.train_samples, not args.no_wandb)
            train(run, case.name, args, path)
        else:
            dispatch(x, case, stamp, args, path, root, run_worker, wait=len(cases) > 1)


def dispatch(x, case, stamp, args, path, root, run_worker, *, wait):
    command = [
        sys.executable,
        "-u",
        str(root / "bin/xdeck.py"),
        "run",
        x.slug,
        "--foreground",
        "--stamp",
        stamp,
        "--case",
        case.name,
        "--train-samples",
        str(args.train_samples),
    ]
    if args.capture:
        command.extend(["--capture", args.capture])
    if args.no_wandb:
        command.append("--no-wandb")
    log = path.with_suffix(".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as stream:
        if wait:
            print(datetime.now(), case.name, log, flush=True)
            run_worker(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
            print(datetime.now(), "Completed", path, flush=True)
        else:
            process = subprocess.Popen(
                command,
                cwd=root,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            print(f"PID {process.pid}  Log {log}  Results {path}")


def train(run, case, args, path):
    start = monotonic()
    print(
        run.output_dir(),
        run.model.family,
        "layers",
        run.model.n_layer,
        "passes",
        run.model.n_loops,
        "single-use layers per edge",
        run.model.loop_edge_layers,
        "stories",
        run.data.max_train_samples,
        "epochs",
        run.schedule.num_train_epochs,
        "validation stories",
        run.data.max_eval_samples,
        "wandb",
        run.wandb.enabled,
    )
    if args.dry_run:
        return
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.capture:
        from alien_ink.research.results import git_state

        git = git_state(ROOT)
    trainer, summary = run.train()
    report(path, trainer.state.log_history, summary, monotonic() - start)
    if args.capture:
        from alien_ink.research import capture_run

        try:
            capture_run(
                args.capture, case, run.output_dir(), path, runner_args=sys.argv[1:], git=git
            )
        except Exception as error:
            import shlex

            retry = [
                "python",
                "bin/xdeck.py",
                "capture",
                args.capture,
                "--case",
                case,
                "--run-dir",
                str(run.output_dir()),
                "--validation",
                str(path),
            ]
            raise SystemExit(
                f"Training completed. Capture failed ({error}). Retry with {shlex.join(retry)}"
            ) from error
