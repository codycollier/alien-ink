#!/usr/bin/env python3
"""Manage the repository-local research archive."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alien_ink.research import capture_run, load_results
from alien_ink.research.archive import ROOT, local, new
from alien_ink.research.report import build, render_board
from alien_ink.xdeck import available_xperiments, boards, load_xperiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in (
        "new",
        "list",
        "show",
        "run",
        "capture",
        "report",
        "leaderboard",
        "build",
        "check",
    ):
        cmd = commands.add_parser(action)
        if action not in ("list", "build", "check"):
            cmd.add_argument("slug")
        if action == "list":
            cmd.add_argument("--tag")
            cmd.add_argument("--series")
        if action == "run":
            cmd.add_argument("args", nargs=argparse.REMAINDER)
        if action == "capture":
            for flag in ("case", "run-dir", "validation", "gpu", "samples", "status"):
                cmd.add_argument("--" + flag, required=flag in ("case", "run-dir"))
            cmd.add_argument("--timezone", default="America/Chicago")
    args = vars(parser.parse_args())
    action = args.pop("action")
    slug = args.get("slug")
    if action == "new":
        print(new(slug))
    elif action == "list":
        for x in available_xperiments(**args):
            print(x.slug, x.title)
    elif action == "show":
        print(load_xperiment(slug))
    elif action == "run":
        x = load_xperiment(slug)
        if x.executor == "tinystories":
            from alien_ink.research.tinystories import execute

            return execute(x, args["args"])
        runner = x.runner
        if not runner:
            parser.error("No runner defined")
        path = local(ROOT.parent, runner)
        cmd = [sys.executable, str(path)] if path.suffix == ".py" else [str(path)]
        return subprocess.call([*cmd, *args["args"]], cwd=ROOT.parent)
    elif action == "capture":
        print(capture_run(**args).run_name)
    elif action == "leaderboard":
        for b in boards(ROOT):
            if b.slug == slug:
                print(render_board(b, load_results()))
                return
        parser.error("Unknown leaderboard")
    else:
        build(check=action == "check", only=slug)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as e:
        sys.exit(f"xdeck: {e}")
