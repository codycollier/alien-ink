"""Launch one Mist training manifest in a detached process."""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from alien_ink.zdeck import load_manifest


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=("pre", "sft"))
    parser.add_argument("deck")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest, label = load_manifest(args.deck)
    if manifest.stage != args.stage:
        parser.error(f"{label} requires stage {manifest.stage}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = Path("output/train") / f"{manifest.run_name}-{stamp}.log"
    if args.dry_run:
        print(f"dry run  log {log}  target {label}")
        return

    log.parent.mkdir(parents=True, exist_ok=True)
    train = "import sys; from alien_ink.zdeck import load_manifest; load_manifest(sys.argv[1])[0].train()"
    with log.open("x") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", train, args.deck],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"pid {process.pid}  log {log}  target {label}")


if __name__ == "__main__":
    main()
