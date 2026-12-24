#!/usr/bin/env bash
# Launch Uspace training (scene_recon/train_scene_recon.py) from a config in configs/train/ (docs/TRAINING.md).
#
#   bash scripts/train.sh configs/train/uspace_4b.yaml [extra trainer flags ...]
#
# Single node:  bash scripts/train.sh configs/train/uspace_4b.yaml            (all visible GPUs)
# Multi node:   run on every node, with the same OUT_DIR on shared storage:
#               NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<host of node 0> MASTER_PORT=29500 \
#               OUT_DIR=/shared/runs/uspace_4b bash scripts/train.sh configs/train/uspace_4b.yaml
# Resume:       RESUME_FROM=<OUT_DIR>/checkpoints/step_<N> (or <OUT_DIR>: its newest complete step), same config,
#               topology and OUT_DIR. Weights, optimizer, LR schedule, data order and RNG continue exactly.
# Dry run:      DRY_RUN=1 ... renders the config, prints the launch script and exits (no GPU, no data access);
#               KEEP_RENDERED=1 keeps the rendered files (their directory is printed).
#
# Environment:
#   USPACE_DATA_ROOT   data root (docs/DATA.md); required
#   OUT_DIR           run directory (default: <repo>/outputs/<config name>)
#   USPACE_BASE_CKPT   base weights, a local directory or HuggingFace id (default: the config's model.base)
#   NNODES (1)  NODE_RANK (0)  NPROC_PER_NODE (number of visible GPUs)  MASTER_ADDR  MASTER_PORT (29500)
#   RESUME_FROM       checkpoint step dir or run dir to resume from
#   USPACE_RECORD_INDEX_DIR  cache of the geometry-list indices (default: ~/.cache/uspace/record_index)
# Variables of the config's `env` block are exported unless already set in the environment.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONFIG="${1:?usage: scripts/train.sh <config.yaml> [extra trainer flags ...]}"
shift
[ -f "$CONFIG" ] || { echo "ERROR: no config $CONFIG" >&2; exit 2; }
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd -P)/$(basename "$CONFIG")"
NAME="$(basename "$CONFIG" .yaml)"

abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$PWD/$1" ;; esac; }

DRY_RUN="${DRY_RUN:-0}"
if [ -z "${USPACE_DATA_ROOT:-}" ]; then
    if [ "$DRY_RUN" = 1 ]; then USPACE_DATA_ROOT="/path/to/uspace_data"; else
        echo "ERROR: set USPACE_DATA_ROOT (docs/DATA.md)" >&2; exit 2; fi
fi
USPACE_DATA_ROOT="$(abspath "$USPACE_DATA_ROOT")"
export USPACE_DATA_ROOT
RESUME_FROM="${RESUME_FROM:-}"
[ -n "$RESUME_FROM" ] && RESUME_FROM="$(abspath "$RESUME_FROM")"
if [ -z "${OUT_DIR:-}" ] && [ -n "$RESUME_FROM" ]; then
    case "$RESUME_FROM" in   # continue in the resumed run's own directory
        */checkpoints/step_*) OUT_DIR="${RESUME_FROM%/checkpoints/step_*}" ;;
        *) OUT_DIR="${RESUME_FROM%/}" ;;
    esac
fi
OUT_DIR="$(abspath "${OUT_DIR:-$REPO/outputs/$NAME}")"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
if [ -z "${NPROC_PER_NODE:-}" ]; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
    [ "${NPROC_PER_NODE:-0}" -gt 0 ] 2>/dev/null || NPROC_PER_NODE=1
fi
MASTER_PORT="${MASTER_PORT:-29500}"
export USPACE_RECORD_INDEX_DIR="${USPACE_RECORD_INDEX_DIR:-${HOME:-/tmp}/.cache/uspace/record_index}"

NSFX=""
[ "$NNODES" -gt 1 ] && NSFX=".node$NODE_RANK"
if [ "$DRY_RUN" = 1 ]; then
    CFG_OUT="$(mktemp -d "${TMPDIR:-/tmp}/uspace_train_cfg.XXXXXX")"
else
    CFG_OUT="$OUT_DIR/config"
fi
mkdir -p "$CFG_OUT"
LAUNCH="$CFG_OUT/launch$NSFX.sh"

# Render the config: merge the `base:` chain, substitute ${USPACE_DATA_ROOT} in the data files (copies under
# $OUT_DIR/config/, written atomically: every node of a multi-node run renders the same files), write the launch script.
python3 - "$CONFIG" "$CFG_OUT" "$LAUNCH" "$REPO" "$OUT_DIR" "$NNODES" "$NODE_RANK" "$NPROC_PER_NODE" \
        "${MASTER_ADDR:-}" "$MASTER_PORT" "$RESUME_FROM" "$@" <<'PY'
import os, shlex, sys, tempfile

import yaml

cfg_path, cfg_out, launch, repo, out_dir, nnodes, node_rank, nproc, maddr, mport, resume = sys.argv[1:12]
extra = sys.argv[12:]
nnodes, node_rank, nproc = int(nnodes), int(node_rank), int(nproc)
root = os.environ["USPACE_DATA_ROOT"]


def load(path):
    with open(path) as f:
        c = yaml.safe_load(f) or {}
    for k, v in (c.get("data") or {}).items():   # data files are relative to the config that names them
        if isinstance(v, str) and not os.path.isabs(v):
            c["data"][k] = os.path.join(os.path.dirname(path), v)
    base = c.pop("base", None)
    return merge(load(os.path.join(os.path.dirname(path), base)), c) if base else c


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def render(text):
    return text.replace("${USPACE_DATA_ROOT}", root).replace("$USPACE_DATA_ROOT", root)


def write_atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_" + os.path.basename(path))
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


cfg = load(cfg_path)
data = cfg.get("data") or {}
args = dict(cfg.get("args") or {})
argv = []
if "geometry" in data:   # one "<jsonl>@<weight>" per line -> --jsonl a@w,b@w,...  (order kept)
    entries = [l.split("#", 1)[0].strip() for l in render(open(data["geometry"]).read()).splitlines()]
    entries = [e for e in entries if e]
    write_atomic(os.path.join(cfg_out, "geometry_mix.rendered.txt"), "\n".join(entries) + "\n")
    argv += ["--jsonl", ",".join(entries)]
for key, flag in (("source_sampling", "--source_sampling"), ("semantic", "--semantic_cfg")):
    if key in data:
        dst = os.path.join(cfg_out, os.path.basename(data[key]))
        write_atomic(dst, render(open(data[key]).read()))
        argv += [flag, dst]
argv += ["--output_dir", out_dir]
for k, v in args.items():   # true = bare flag, false = "--flag False", list = several values
    if v is None:
        continue
    if v is True:
        argv.append("--" + k)
    elif v is False:
        argv += ["--" + k, "False"]
    elif isinstance(v, (list, tuple)):
        argv += ["--" + k] + [str(x) for x in v]
    else:
        argv += ["--" + k, str(v)]
if resume:
    argv += ["--resume_from", resume]
argv += extra

env = {k: str(v) for k, v in (cfg.get("env") or {}).items() if v is not None}
if (cfg.get("model") or {}).get("base"):
    env["USPACE_BASE_CKPT"] = str(cfg["model"]["base"])
env.setdefault("TENSORBOARD_LOG_PATH", out_dir)
write_atomic(os.path.join(cfg_out, "config.merged.yaml"), yaml.safe_dump(cfg, sort_keys=False))

if nnodes > 1:
    if not maddr:
        raise SystemExit("ERROR: MASTER_ADDR is required for NNODES > 1")
    trun = ["torchrun", "--nnodes", str(nnodes), "--node_rank", str(node_rank), "--nproc_per_node", str(nproc),
            "--master_addr", maddr, "--master_port", mport, "--rdzv_backend", "static"]
else:
    trun = ["torchrun", "--standalone", "--nproc_per_node", str(nproc)]
cmd = trun + ["train_scene_recon.py"] + argv
log = os.path.join(out_dir, f"train.node{node_rank}.log")
lines = ["#!/usr/bin/env bash", f"# rendered by scripts/train.sh from {cfg_path}", "set -eo pipefail"]
for k, v in env.items():   # the caller's environment wins over the config
    lines.append(f"export {k}=\"${{{k}:-{v}}}\"" if not any(c in v for c in "'\"$`\\")
                 else f"[ -n \"${{{k}:-}}\" ] || export {k}={shlex.quote(v)}")
lines.append(f"export USPACE_DATA_ROOT={shlex.quote(root)}")
lines.append(f"cd {shlex.quote(os.path.join(repo, 'scene_recon'))}")
lines.append(" ".join(shlex.quote(x) for x in cmd) + f" 2>&1 | tee -a {shlex.quote(log)}")
write_atomic(launch, "\n".join(lines) + "\n")
PY

echo "[train] config $CONFIG -> $LAUNCH"
echo "[train] out $OUT_DIR | nodes $NNODES (rank $NODE_RANK) x $NPROC_PER_NODE GPUs | resume ${RESUME_FROM:-<none>}"
if [ "$DRY_RUN" = 1 ]; then
    cat "$LAUNCH"
    if [ "${KEEP_RENDERED:-0}" = 1 ]; then echo "[train] rendered files kept in $CFG_OUT"; else rm -rf "$CFG_OUT"; fi
    exit 0
fi
cp "$CONFIG" "$CFG_OUT/"
exec bash "$LAUNCH"
