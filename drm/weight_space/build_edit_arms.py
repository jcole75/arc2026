"""Build gradient-free weight edits of the width-2048 DRM (no training).

Arms are written in the same checkpoint format as the TTT-5k source so that
evaluate_checkpoint.py loads them unchanged.
"""
import copy, sys
from pathlib import Path
import torch

BASE = "/media/jcole75/8T/arc2026-models/drm/w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt"
TTT = "/media/jcole75/8T/arc2026-models/drm_w2048_ttt5k_20260808/step_5000"
MC = "/media/jcole75/8T/arc2026-models/drm/w2048_post_ttt_20260810/matched_control/step_6250"
OUT = Path("/media/jcole75/8T/arc2026-runs/wsp_weight_space_20261103/ckpts")


def load_sd(path):
    p = torch.load(path, map_location="cpu", weights_only=False)
    sd = p["model_state_dict"]
    return p, {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def low_rank(d, r):
    u, s, vh = torch.linalg.svd(d.cuda().float(), full_matrices=False)
    return ((u[:, :r] * s[:r]) @ vh[:r]).cpu()


def is_block_matrix(k, v):
    return v.ndim == 2 and "recurrent_block" in k


def build(name, fn, ttt_payload, keys):
    out = OUT / name
    if out.exists():
        print("exists", out); return
    sd = {k: fn(k).to(ttt_payload["model_state_dict"][k].dtype) for k in keys}
    payload = copy.copy(ttt_payload)
    payload["model_state_dict"] = sd
    payload["weight_space_edit"] = name
    torch.save(payload, out)
    print("wrote", out)


def main(arms):
    ttt_payload, t = load_sd(TTT)
    _, b = load_sd(BASE)
    keys = list(t)
    delta = {k: t[k].float() - b[k].float() for k in keys}
    recipes = {}
    for a in (0.5, 1.25, 1.5):
        recipes[f"alpha{int(a*100):03d}"] = lambda k, a=a: b[k].float() + a * delta[k]
    for r in (64, 256):
        recipes[f"deltarank{r}"] = lambda k, r=r: b[k].float() + (
            low_rank(delta[k], r) if is_block_matrix(k, delta[k]) else delta[k])
    def sparse(k, keep=0.2):
        d = delta[k]
        if d.numel() < 1000: return t[k].float()
        thr = d.abs().flatten().kthvalue(int(d.numel() * (1 - keep))).values
        return b[k].float() + d * (d.abs() >= thr)
    recipes["deltatop20"] = sparse
    def laser(k, r=256):
        w = t[k].float()
        return low_rank(w, r) if k.endswith("layers.1.mlp.down_proj.weight") else w
    recipes["laser_l1down_r256"] = laser
    if any(a.startswith("soup") for a in arms):
        _, m = load_sd(MC)
        recipes["soup_mc50"] = lambda k: 0.5 * t[k].float() + 0.5 * m[k].float()
    for name in arms:
        build(name, recipes[name], ttt_payload, keys)


if __name__ == "__main__":
    main(sys.argv[1:])
