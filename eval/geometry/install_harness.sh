#!/usr/bin/env bash
# Install the G2VLM reconstruction-evaluation harness used for every Uspace geometry number, with the Uspace overlay.
#
#   bash eval/geometry/install_harness.sh [TARGET_DIR]        (default <repo>/third_party/G2VLM)
#
# Clones https://github.com/InternRobotics/G2VLM into TARGET_DIR and checks out the pinned commit (if TARGET_DIR is
# already a clone, only the checkout is done; on a machine without internet, copy a clone there first). Then copies
# the files of eval/geometry/g2vlm_overlay/ over TARGET_DIR/eval_code/recons (see its README.md: no metric changes).
# Afterwards: export G2VLM_RECONS_ROOT=<TARGET_DIR>/eval_code/recons and put the benchmark data under
# $G2VLM_RECONS_ROOT/datas (docs/EVAL.md), or point USPACE_GEO_DATA at a directory with that layout.
# Scorer dependencies: hydra-core omegaconf rootutils opencv-python pandas scipy, evo==1.31.0 (video pose) and
# open3d (point maps); the harness requirements.txt lists the versions it was developed with.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
TARGET="${1:-$REPO/third_party/G2VLM}"
COMMIT=bb3715316996421afcab9ece53a8df9b6d7423d5   # "update evaluation code for reconstruction", last change of eval_code/recons
if [ ! -d "$TARGET/.git" ]; then
    git clone https://github.com/InternRobotics/G2VLM.git "$TARGET"
fi
git -C "$TARGET" checkout -q "$COMMIT" -- eval_code/recons 2>/dev/null || git -C "$TARGET" checkout -q "$COMMIT"
R="$TARGET/eval_code/recons"
[ -d "$R/configs" ] || { echo "no eval_code/recons in $TARGET"; exit 2; }
O="$HERE/g2vlm_overlay"
(cd "$O" && find . -type f ! -name README.md ! -name LICENSE | sed 's|^\./||' | sort) | while read -r f; do
    mkdir -p "$(dirname "$R/$f")"
    cp "$O/$f" "$R/$f"
    echo "overlay  $f"
done
mkdir -p "$R/outputs"
[ -e "$R/data" ] || ln -s datas "$R/data"   # configs/data/relpose-distance.yaml reads data/, every other config datas/
echo "harness ready: export G2VLM_RECONS_ROOT=$R"
