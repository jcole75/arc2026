# Author: Claude Opus 5.5 (Bubba sub-agent, two-spark-full-flashnext-expert-count)
# Date: 28-September-2026
# PURPOSE: Build the stats-hook copy of the Flash-Next nvidia model file for the FULL 512-expert
#   checkpoint. Unlike make_patch.py (pruned model, original router replayed on pruned hidden states),
#   here the served router is the original one, so every count is a real measurement. Adds the other
#   half of REAP saliency: on a token subsample it re-runs the model's own fused NVFP4 expert kernel
#   once per routing slot with a one-hot routing weight, giving each routed expert's own output E_j(x)
#   and its norm. Saliency_j = mean over routed tokens of (router weight x ||E_j(x)||) (REAP, arXiv
#   2510.13999). A reconstruction check (sum of slot outputs x weights vs the kernel's normal output)
#   proves the per-expert outputs are the real ones. Model output is never changed.
#   Usage: python3 make_patch_full.py IMAGE_MODEL_PY OUT_PY
# SRP/DRY check: Pass - same anchor and arming protocol as make_patch.py; only the statistics differ.
import sys

src = open(sys.argv[1]).read()
anchor = '''        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
'''
assert src.count(anchor) == 1
hook = '''        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        # ARC expert-usage measurement hook, full model (Bubba, 28-Sep-2026). Stats only.
        self._eu_layer = None
        self._eu_topk = int(config.num_experts_per_tok)
        self._eu_renorm = bool(getattr(config, "norm_topk_prob", True))
        import re as _eu_re
        _m = _eu_re.search(r"layers\\.(\\d+)\\.mlp", prefix)
        if _m and "mtp" not in prefix:
            self._eu_layer = int(_m.group(1))
            _EU.register(self._eu_layer, self)

    def forward(self, hidden_states, already_sequence_parallel: bool = False):
        out = super().forward(hidden_states, already_sequence_parallel)
        if self._eu_layer is not None and _EU.armed():
            with torch.no_grad():
                _EU.observe(self, hidden_states, out)
        return out
'''
src = src.replace(anchor, hook)
eu = '''

# ---------------- ARC expert-usage measurement, full model (Bubba, 28-Sep-2026) ----------------
import os as _eu_os, time as _eu_time


class _ExpertUsageFull:
    """Per-layer routing + REAP saliency counters, accumulated on the GPU during prefill.

    Arm by writing a tag into /stats/ARM (a new tag zeroes the counters). Counters are saved to
    /stats/stats_<tag>.pt every few seconds. Never stores hidden states. SUB = token stride for the
    per-expert output pass (env ARC3_EU_SUB, default 8).
    """

    def __init__(self):
        self.layers = {}
        self.tag = None
        self.t_check = 0.0
        self.t_save = 0.0
        self.acc = None
        self.sub = int(_eu_os.environ.get("ARC3_EU_SUB", "8"))
        self.mode_logged = False

    def register(self, layer, mod):
        self.layers[layer] = mod

    def armed(self):
        now = _eu_time.time()
        if now - self.t_check > 2.0:
            self.t_check = now
            try:
                tag = open("/stats/ARM").read().strip() or None
            except OSError:
                tag = None
            if tag != self.tag:
                self.tag = tag
                self.acc = None
        return self.tag is not None

    def _init(self, dev):
        L, E = 48, 512
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
        self.acc = dict(
            tokens=z(L), count=z(L, E), wsum=z(L, E), wmax=z(L, E), psum=z(L, E), top1=z(L, E),
            sal_tokens=z(L), sal_n=z(L, E), sal_sum=z(L, E), norm_sum=z(L, E), norm_max=z(L, E),
            recon_err_sum=z(L), recon_ref_sum=z(L), recon_n=z(L),
            out_amax=z(L, E), out_outlier=z(L, E), layer_out_amax=z(L), layer_outlier_tokens=z(L),
        )

    def _expert_outputs(self, mod, xs, w, ids):
        """Per-slot expert outputs [k, T, H] via the served fused kernel, plus the kernel's own mix."""
        re_ = mod.experts.routed_experts
        qm = re_.quant_method
        k = ids.shape[1]
        outs = []
        if not qm.is_monolithic:
            dt = getattr(qm, "topk_indices_dtype", None) or torch.int32
            ids_k = ids.to(dt).contiguous()
            ref = re_.forward_modular(x=xs, topk_weights=w.float().contiguous(), topk_ids=ids_k)
            for s in range(k):
                oh = torch.zeros_like(w, dtype=torch.float32)
                oh[:, s] = 1.0
                outs.append(re_.forward_modular(x=xs, topk_weights=oh, topk_ids=ids_k))
            mode = "modular"
        else:
            logits = mod.gate(xs)[0]
            ref = re_.forward_monolithic(x=xs, router_logits=logits)
            for s in range(k):
                lg = torch.full_like(logits, -30000.0)
                lg.scatter_(1, ids[:, s:s + 1], 0.0)  # only this expert survives softmax + renorm
                outs.append(re_.forward_monolithic(x=xs, router_logits=lg))
            mode = "monolithic"
        if not self.mode_logged:
            print("[expert-usage-full] expert kernel path:", mode, type(qm).__name__, flush=True)
            self.mode_logged = True
        return torch.stack(outs, 0), ref

    def observe(self, mod, x, out):
        L = mod._eu_layer
        if self.acc is None:
            self._init(x.device)
        a = self.acc
        x2 = x.reshape(-1, x.shape[-1])
        T = x2.shape[0]
        if T == 0:
            return
        k = mod._eu_topk
        logits = mod.gate(x2)[0].float()
        p = torch.softmax(logits, dim=-1)
        w, ids = torch.topk(p, k, dim=-1)
        if mod._eu_renorm:
            w = w / w.sum(-1, keepdim=True)
        fi = ids.reshape(-1)
        fw = w.reshape(-1).double()
        a["count"][L].index_add_(0, fi, torch.ones_like(fw))
        a["wsum"][L].index_add_(0, fi, fw)
        a["wmax"][L].scatter_reduce_(0, fi, fw, reduce="amax")
        a["psum"][L] += p.double().sum(0)
        a["top1"][L].index_add_(0, ids[:, 0], torch.ones(T, dtype=torch.float64, device=x.device))
        # Outlier signal (super-expert hunting), as in the pruned-model pass.
        v = out.reshape(T, -1).float().abs().amax(-1)
        a["out_amax"][L].scatter_reduce_(0, fi, v.unsqueeze(1).expand(T, k).reshape(-1).double(), reduce="amax")
        hot = v > 20.0 * v.median()
        if bool(hot.any()):
            hid = ids[hot].reshape(-1)
            a["out_outlier"][L].index_add_(0, hid, torch.ones(hid.numel(), dtype=torch.float64, device=x.device))
            a["layer_outlier_tokens"][L] += float(hot.sum())
        a["layer_out_amax"][L] = torch.maximum(a["layer_out_amax"][L], v.max().double())
        a["tokens"][L] += T
        # REAP half two: each routed expert's own output norm, on every SUB-th token.
        sel = torch.arange(0, T, self.sub, device=x.device)
        xs = x2.index_select(0, sel).contiguous()
        ws, idss = w.index_select(0, sel), ids.index_select(0, sel)
        ys, ref = self._expert_outputs(mod, xs, ws.to(x.dtype), idss)   # ys: [k, t, H]
        nrm = ys.float().norm(dim=-1).t()                                # [t, k]
        mix = (ys.float() * ws.t().unsqueeze(-1)).sum(0)                 # [t, H]
        a["recon_err_sum"][L] += float((mix - ref.float()).norm(dim=-1).sum())
        a["recon_ref_sum"][L] += float(ref.float().norm(dim=-1).sum())
        a["recon_n"][L] += xs.shape[0]
        si, sn = idss.reshape(-1), nrm.reshape(-1).double()
        a["sal_n"][L].index_add_(0, si, torch.ones_like(sn))
        a["norm_sum"][L].index_add_(0, si, sn)
        a["norm_max"][L].scatter_reduce_(0, si, sn, reduce="amax")
        a["sal_sum"][L].index_add_(0, si, sn * ws.reshape(-1).double())
        a["sal_tokens"][L] += xs.shape[0]
        now = _eu_time.time()
        if L == max(self.layers) and now - self.t_save > 5.0:
            self.t_save = now
            tmp = "/stats/.stats_%s.pt.tmp" % self.tag
            torch.save({kk: vv.cpu() for kk, vv in a.items()}, tmp)
            _eu_os.replace(tmp, "/stats/stats_%s.pt" % self.tag)


_EU = _ExpertUsageFull()
'''
open(sys.argv[2], "w").write(src + eu)
print("patched")
