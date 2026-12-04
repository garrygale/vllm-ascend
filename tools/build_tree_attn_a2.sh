#!/usr/bin/env bash
set -euo pipefail
if [[ -n "${TREE_ATTN_ROOT:-}" ]]; then
    exec bash "$TREE_ATTN_ROOT/scripts/build_vllm_bridge.sh"
fi
tools="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
archives="$(cd "$tools/../.." && pwd)/operator-src"
archive=tree-attn-a2-20261204.tar.gz
if [[ ! -f "$archives/$archive" ]]; then
    echo "Set TREE_ATTN_ROOT to the extracted Tree FA source or place $archive in $archives" >&2
    exit 1
fi
(cd "$archives" && grep -F "  $archive" "$tools/tree_operator_sources.sha256" | sha256sum -c -)
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
tar -xzf "$archives/$archive" -C "$work"
bash "$work/tree-attn-a2/scripts/build_vllm_bridge.sh"
