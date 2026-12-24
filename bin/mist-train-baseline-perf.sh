#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    gpt-2|gpt-neox) deck="baseline_perf_${1}_mist" ;;
    pythia) deck=baseline_perf_pythia-160m_mist ;;
    *) echo "usage: $0 {gpt-2|gpt-neox|pythia} [--dry-run]" >&2; exit 2 ;;
esac
shift
exec python -m alien_ink.launch pre "$deck" "$@"
