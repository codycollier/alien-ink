#!/usr/bin/env python3
"""Discover, inspect, validate and train individual Alien Ink manifests."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from pprint import pprint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alien_ink.launch import add_run_arguments, launch
from alien_ink.zdeck import available_zdecks, load_manifest


def list_manifests(stage=None, family=None):
    for name in available_zdecks():
        if not stage and not family:
            print(name)
            continue
        manifest, _ = load_manifest(name)
        if stage and manifest.stage != stage:
            continue
        if family:
            if manifest.stage == "pre":
                matches = manifest.model.family == family
            else:
                # Pretrained manifests carry a checkpoint ID instead of a family.
                model = Path(manifest.model.model_name).name.lower()
                matches = model == family or model.startswith(family + "-")
            if not matches:
                continue
        print(name)


def check(names):
    failures = 0
    for name in names:
        try:
            manifest, _ = load_manifest(name)
            manifest.validate()
        except Exception as error:
            failures += 1
            print(f"{name}: {error}", file=sys.stderr)
    print(f"{len(names) - failures} valid, {failures} failed")
    return int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    listing = commands.add_parser("list", help="List manifest names")
    listing.add_argument("--stage", choices=("pre", "sft"))
    listing.add_argument(
        "--family", type=str.lower, help="Architecture or pretrained model ID prefix"
    )
    commands.add_parser("show", help="Print the full manifest").add_argument("deck")
    commands.add_parser(
        "check", help="Validate selected manifests or the entire archive"
    ).add_argument("decks", nargs="*")
    add_run_arguments(commands.add_parser("run", allow_abbrev=False, help="Launch one manifest"))

    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    try:
        if action == "list":
            list_manifests(**args)
        elif action == "show":
            manifest, label = load_manifest(args["deck"])
            print(label)
            pprint(asdict(manifest), sort_dicts=False)
        elif action == "check":
            return check(args["decks"] or available_zdecks())
        else:
            launch(**args)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
