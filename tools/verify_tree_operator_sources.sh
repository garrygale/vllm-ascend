#!/usr/bin/env bash
set -euo pipefail
# Run with a separate Catlass checkout. Its examples directory is used for staging.
archives="$(cd "${1:?Pass the source archive directory}" && pwd)"
: "${CATLASS_ROOT:?Set CATLASS_ROOT to a separate Catlass checkout}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select a test NPU}"
: "${ASCEND_HOME_PATH:?Load the CANN environment}"
plugin="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
revision=41bf90da655bba3c66d0acd7e00abe33960ecfd6
[[ "$(git -C "$CATLASS_ROOT" rev-parse HEAD)" == "$revision" ]] || {
    echo "Expected Catlass $revision" >&2
    exit 1
}
(cd "$archives" && sha256sum -c "$plugin/tools/tree_operator_sources.sha256")
work="$(mktemp -d "$archives/tree-build-XXXXXX")"
tar -xzf "$archives/tree-attn-a2-20261204.tar.gz" -C "$work"
tar -xzf "$archives/ascend-topk-a2-20261204.tar.gz" -C "$work"
TREE_ATTN_ROOT="$work/tree-attn-a2" bash "$plugin/tools/build_tree_attn_a2.sh"
cmake -S "$work/ascend-topk-a2" -B "$work/topk-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/topk-build" --target tree_topk_a2 -j
fa="$CATLASS_ROOT/build/examples/tree_attn_a2_bridge/libtree_attn_a2.so"
topk="$work/topk-build/libtree_topk_a2.so"
export TASK_QUEUE_ENABLE=0
export PYTHONPATH="$plugin/../vllm:$plugin${PYTHONPATH:+:$PYTHONPATH}"
tests="$plugin/tests/ut/worker"
"${VLLM_PYTHON:-python3}" -B "$tests/test_native_tree_catlass_batch.py" --library "$fa" -v NPUTests
"${VLLM_PYTHON:-python3}" -B "$tests/test_native_tree_topk_a2.py" --library "$topk" -v NPUTests
printf 'catlass_library: %s\ncandidate_topk_library: %s\n' "$fa" "$topk"
