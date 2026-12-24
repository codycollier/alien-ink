#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

deck=sft_pythia-410m_geo_sentence_memorize_mist
case "${1:-}" in
    --zdeck) deck="${2:?missing zdeck name}"; shift 2 ;;
esac
exec python -m alien_ink.launch sft "$deck" "$@"
