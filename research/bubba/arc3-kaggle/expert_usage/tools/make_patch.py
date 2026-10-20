# Build the stats-hook copy of the Flash-Next nvidia model file.
import sys
src=open(sys.argv[1]).read()
anchor='''        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
'''
assert src.count(anchor)==1
hook='''        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        # ARC expert-usage measurement hook (Bubba, 28-Sep-2026). Stats only; output unchanged.
        self._eu_layer = None
        import re as _eu_re
        _m = _eu_re.search(r"layers\\.(\\d+)\\.mlp", prefix)
        if _m and "mtp" not in prefix:
            self._eu_layer = int(_m.group(1))
            _EU.register(self._eu_layer, self)
        print("[expert-usage] moe block", prefix, "->", self._eu_layer, flush=True)

    def forward(self, hidden_states, already_sequence_parallel: bool = False):
        out = super().forward(hidden_states, already_sequence_parallel)
        if self._eu_layer is not None and _EU.armed():
            with torch.no_grad():
                _EU.observe(self, hidden_states, out)
        return out
'''
src=src.replace(anchor,hook)
eu='''

# ---------------- ARC expert-usage measurement (Bubba, 28-Sep-2026) ----------------
import json as _eu_json, os as _eu_os, time as _eu_time


class _ExpertUsage:
    """Per-layer router statistics accumulated on the GPU during prefill.

    Arm by writing a tag into /stats/ARM; a new tag zeroes the counters. Counters are written to
    /stats/stats_<tag>.pt every few seconds. Never stores hidden states.
    """

    def __init__(self):
        self.layers = {}
        self.tag = None
        self.t_check = 0.0
        self.t_save = 0.0
        self.acc = None
        self.W = None
        self.kept = None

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
        L = 48
        raw = torch.from_file("/eu/orig_routers_bf16.bin", shared=False, size=L * 512 * 2560, dtype=torch.bfloat16)
        self.W = raw.view(L, 512, 2560).to(dev)
        kept = _eu_json.load(open("/eu/son_prune384_kept.json"))["kept"]
        self.kept = torch.tensor([kept[str(i)] for i in range(L)], dtype=torch.long, device=dev)
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
        self.acc = dict(
            tokens=z(L),
            act_count=z(L, 512), act_wsum=z(L, 512), act_wmax=z(L, 512), act_psum=z(L, 512),
            full_count=z(L, 512), full_wsum=z(L, 512), full_psum=z(L, 512),
            full_top1=z(L, 512),
            out_amax=z(L, 512), out_outlier=z(L, 512), layer_out_amax=z(L), layer_outlier_tokens=z(L),
            gate_mismatch=z(L),
        )

    def observe(self, mod, x, out):
        L = mod._eu_layer
        if self.acc is None:
            self._init(x.device)
        a = self.acc
        x2 = x.reshape(-1, x.shape[-1])
        T = x2.shape[0]
        if T == 0:
            return
        k = 10
        W = self.W[L]
        # Full 512-expert router (original weights) on the same hidden states.
        lf = torch.matmul(x2, W.t()).float()
        pf = torch.softmax(lf, dim=-1)
        wf, idf = torch.topk(pf, k, dim=-1)
        wf = wf / wf.sum(-1, keepdim=True)
        a["full_count"][L].index_add_(0, idf.reshape(-1), torch.ones_like(wf).reshape(-1).double())
        a["full_wsum"][L].index_add_(0, idf.reshape(-1), wf.reshape(-1).double())
        a["full_psum"][L] += pf.double().sum(0)
        a["full_top1"][L].index_add_(0, idf[:, 0], torch.ones(T, dtype=torch.float64, device=x.device))
        # Actual routing of the served (pruned) model: the kept rows of the same router.
        kept = self.kept[L]
        lp = lf[:, kept]
        pp = torch.softmax(lp, dim=-1)
        wp, ip = torch.topk(pp, k, dim=-1)
        wp = wp / wp.sum(-1, keepdim=True)
        ids = kept[ip].reshape(-1)
        a["act_count"][L].index_add_(0, ids, torch.ones_like(wp).reshape(-1).double())
        a["act_wsum"][L].index_add_(0, ids, wp.reshape(-1).double())
        a["act_wmax"][L].scatter_reduce_(0, ids, wp.reshape(-1).double(), reduce="amax")
        a["act_psum"][L].index_add_(0, kept, pp.double().sum(0))
        # Outlier signal (super-expert hunting): per-token max |MoE output|, credited to routed experts.
        v = out.reshape(T, -1).float().abs().amax(-1)
        vk = v.unsqueeze(1).expand(T, k).reshape(-1).double()
        a["out_amax"][L].scatter_reduce_(0, ids, vk, reduce="amax")
        thr = 20.0 * v.median()
        hot = (v > thr)
        if bool(hot.any()):
            hid = kept[ip[hot]].reshape(-1)
            a["out_outlier"][L].index_add_(0, hid, torch.ones(hid.numel(), dtype=torch.float64, device=x.device))
            a["layer_outlier_tokens"][L] += float(hot.sum())
        a["layer_out_amax"][L] = torch.maximum(a["layer_out_amax"][L], v.max().double())
        a["tokens"][L] += T
        # Sanity: our recomputed pruned routing must equal the served gate's routing.
        lg = mod.gate(x2)[0].float()
        a["gate_mismatch"][L] += float((torch.topk(lg, k, dim=-1).indices.sort(-1).values != ip.sort(-1).values).any(-1).sum())
        now = _eu_time.time()
        if L == max(self.layers) and now - self.t_save > 5.0:
            self.t_save = now
            tmp = "/stats/.stats_%s.pt.tmp" % self.tag
            torch.save({kk: vv.cpu() for kk, vv in a.items()}, tmp)
            _eu_os.replace(tmp, "/stats/stats_%s.pt" % self.tag)


_EU = _ExpertUsage()
'''
src=src+eu
open(sys.argv[2],"w").write(src)
print("patched")
