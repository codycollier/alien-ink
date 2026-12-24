#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

deck=baseline_perf_gemma_mist
case "${1:-}" in
    --tinystories-1m-1ep) deck=pre_tinystories_1m_1ep_mist; shift ;;
    --tinystories-looped-731k-1ep) deck=pre_tinystories_looped_731k_1ep_mist; shift ;;
    --zdeck) deck="${2:?missing zdeck name}"; shift 2 ;;
esac
exec python -m alien_ink.launch pre "$deck" "$@"
