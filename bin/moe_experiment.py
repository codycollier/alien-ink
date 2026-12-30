"""Sequential TinyStories comparisons, one fresh process per model."""

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import subprocess
import sys


def manifests(routing, stamp, smoke, wandb):
    from alien_ink.zdeck.pre_tinystories_3m_5k_mist import MANIFEST as dense
    from alien_ink.zdeck.pre_tinystories_moe_4x_5k_mist import MANIFEST as four
    from alien_ink.zdeck.pre_tinystories_moe_8x_5k_mist import MANIFEST as eight

    decks = [four, eight]
    if routing:
        decks = [deck.with_model(num_experts_per_tok=k) for deck in decks for k in (1, 2)]
    else:
        decks.insert(0, dense)
    for deck in decks:
        k = deck.model.num_experts_per_tok
        name = f"{deck.run_name}-top{k}-{stamp}" if k else f"{deck.run_name}-{stamp}"
        run = deck.variant(run_name=name).with_wandb(name=name, enabled=wandb)
        if smoke:
            run = run.with_data(max_eval_samples=32, stream_shuffle_buffer=128).with_schedule(
                max_steps=10, warmup_steps=1, logging_steps=1, eval_steps=10, save_steps=10,
            )
        run.validate()
        yield run


def execute(run, smoke):
    import torch
    from alien_ink.hf.model import load_pretrained_model

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer, summary = run.train()
    if not summary or summary.status != "completed":
        raise SystemExit(1)
    log = next(row for row in reversed(trainer.state.log_history) if "eval_loss" in row)
    if not all(math.isfinite(x) for x in (summary.train_loss, log["eval_loss"])):
        raise ValueError("Non-finite loss")
    if smoke:
        checkpoint = run.output_dir() / f"checkpoint-{summary.global_step}"
        load_pretrained_model(checkpoint, "cpu", family=run.model.family)
    total = summary.model["total_params"]
    return dict(
        run=run.run_name, params=total, active_params=summary.model.get("active_params", total),
        steps=summary.global_step, tokens=summary.tokens_trained, train_loss=summary.train_loss,
        eval_loss=log["eval_loss"], perplexity=math.exp(log["eval_loss"]),
        tokens_per_s=summary.tokens_per_sec,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        utilization=log.get("eval_expert_utilization"), imbalance=log.get("eval_expert_imbalance"),
    )


def main(routing=False):
    script = Path(sys.argv[0]).resolve()
    os.chdir(script.parents[1])
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stamp", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stamp = args.stamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = Path("output/logs") / f"{script.stem}-{stamp}.csv"
    runs = list(manifests(routing, stamp, args.smoke, args.wandb))
    if args.dry_run:
        for run in runs:
            print(run.output_dir(), run.schedule.max_steps, "steps")
    elif args.worker is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(path, flush=True)
        for i in range(len(runs)):
            subprocess.run([sys.executable, str(script), *sys.argv[1:], "--stamp", stamp,
                            "--worker", str(i)], check=True)
    else:
        row = execute(runs[args.worker], args.smoke)
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
