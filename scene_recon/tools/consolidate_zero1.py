"""Consolidate the ZeRO-1 optimizer shards of a checkpoint step (train_scene_recon.py --zero1) into one full
optimizer state, so the step can be resumed at ANY world size (with or without --zero1).

    python3 scene_recon/tools/consolidate_zero1.py <run>/checkpoints/step_<N> [--dry_run]

Reads trainer_state.pt ("zero1": world size + global param groups) and optim_rank<r>.pt (local AdamW state + the
global index of every local parameter); writes trainer_state.pt with "optimizer" = the standard Optimizer
state_dict (the original is kept as trainer_state.zero1.pt; the shards stay). CPU only, no model needed.
"""
import argparse
import os
import shutil

import torch


def consolidate(step_dir):
    st = torch.load(os.path.join(step_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
    z = st.get("zero1")
    if not z or st.get("optimizer") is not None:
        raise SystemExit(f"{step_dir}: not a sharded --zero1 trainer state (nothing to consolidate)")
    ws = int(z["world_size"])
    state, seen = {}, set()
    for r in range(ws):
        p = os.path.join(step_dir, f"optim_rank{r}.pt")
        if not os.path.isfile(p):
            raise SystemExit(f"missing shard {p} (world size {ws})")
        sh = torch.load(p, map_location="cpu", weights_only=False)
        local = [g for grp in sh["gids"] for g in grp]       # local index -> global index
        for li, v in sh["state"]["state"].items():
            gi = local[int(li)]
            if gi in seen:
                raise SystemExit(f"global param {gi} in two shards")
            seen.add(gi)
            state[gi] = v
    groups = [dict(g) for g in z["param_groups"]]
    n = sum(len(g["params"]) for g in groups)
    st["optimizer"] = {"state": state, "param_groups": groups}
    st["zero1_consolidated"] = {"world_size": ws, "params": n, "with_state": len(state)}
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step_dir")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    st = consolidate(a.step_dir)
    print(f"[consolidate_zero1] {a.step_dir}: {st['zero1_consolidated']}")
    if not a.dry_run:
        src = os.path.join(a.step_dir, "trainer_state.pt")
        bak = os.path.join(a.step_dir, "trainer_state.zero1.pt")
        if not os.path.exists(bak):
            shutil.copy2(src, bak)
        tmp = src + f".tmp{os.getpid()}"
        torch.save(st, tmp)
        os.replace(tmp, src)
        print(f"[consolidate_zero1] wrote {src} (original: {bak})")


if __name__ == "__main__":
    main()
