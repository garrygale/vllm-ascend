#!/usr/bin/env bash
set -euo pipefail
: "${CATLASS_ROOT:?Set CATLASS_ROOT to the Catlass checkout}"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${TREE_ATTN_ROOT:-}" ]]; then
    exec bash "$TREE_ATTN_ROOT/scripts/build_vllm_bridge.sh"
fi
DEST="$CATLASS_ROOT/examples/tree_attn_a2_bridge"
mkdir -p "$DEST"
cp "$ROOT"/csrc/tree_attn_a2/* "$DEST/"
python3 - "$CATLASS_ROOT/examples/CMakeLists.txt" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
text = p.read_text()
entry = '\nif(CATLASS_ARCH STREQUAL "2201")\n    add_subdirectory(tree_attn_a2_bridge)\nendif()\n'
if 'add_subdirectory(tree_attn_a2_bridge)' not in text:
    p.write_text(text + entry)
PY
cd "$CATLASS_ROOT"
bash scripts/build.sh -DCATLASS_ARCH=2201 tree_attn_a2
LIB="$CATLASS_ROOT/build/examples/tree_attn_a2_bridge/libtree_attn_a2.so"
test -f "$LIB"
echo "Set native_tree_config.catlass_library: $LIB"
