"""Small, hash-checked corrections to the pinned offline serving wheel."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


GPTQ_SOURCE_SHA256 = '375085abdd2f4abca3d5831045d5f11d012c1877e0a19f79ebe89593b5568370'
GPTQ_EP_OLD = '''            weight_bits=self.quant_config.weight_bits,
            is_k_full=self.is_k_full,
'''
GPTQ_EP_NEW = GPTQ_EP_OLD + '''            # StandardDispatcher has already translated global expert IDs.
            # Its -1 entries require Marlin's EP masking and output clearing.
            expert_map=getattr(layer.dispatcher, "local_expert_mapping", None),
'''

QSA_SOURCE_SHA256 = '2ce24d66d6a0bff0e22ff0819291649a4169937f32c5c28241215c6eb119ad54'
EAGLE_SOURCE_SHA256 = '1aa7c90b0af517a7bd20c447b679e36e8334e07e220be79cc8d50c682c13e545'
QSA_OLD = '''        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        if not q.is_cuda:
'''
QSA_NEW = '''        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 9:
            from sglang.srt.layers.attention.qsa.arc_l4_decode import physical_slots, sparse_decode
            metadata = self._resolve_metadata(forward_batch)
            lengths = metadata.sequence_lengths
            row_requests = (metadata.row_req_pool_indices
                            if metadata.row_req_pool_indices is not None
                            else forward_batch.req_pool_indices)
            slots = physical_slots(topk_indices, self.req_to_token_pool.req_to_token,
                                   row_requests, lengths)
            output = sparse_decode(q, k_buffer, v_buffer, slots, lengths, layer.scaling)
            return output.reshape(q.shape[0], -1)
        if not q.is_cuda:
'''


def patch_marlin_ep(site: Path, work: Path):
    """Preserve the dispatcher mask when GPTQ/AutoRound calls Marlin MoE.

    Pennyroyal d00d88ef's dispatcher produces local expert IDs and -1 for
    nonlocal experts. Without expert_map, fused_marlin_moe selects kIsEP=false
    and can read expert weights at index -1. Keeping the dispatcher's mapping
    enables both negative-ID skipping and clearing the shared output buffer.
    The map is a flag here; IDs have already been translated exactly once.
    """
    path = site/'sglang/srt/hardware_backend/gpu/quantization/gptq_kernels.py'
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    if digest != GPTQ_SOURCE_SHA256:
        raise RuntimeError('Unexpected GPTQ serving source; refusing to apply the pinned EP patch: '+digest)
    source = original.decode()
    if source.count(GPTQ_EP_OLD) != 1:
        raise RuntimeError('The pinned Marlin EP patch does not have a unique insertion point')
    patched = source.replace(GPTQ_EP_OLD, GPTQ_EP_NEW)
    compile(patched, str(path), 'exec')
    path.write_text(patched)
    report = {
        'patch': 'gptq_marlin_dispatcher_ep_mask',
        'source_commit': 'd00d88efc8d6281b12be4f4073126aec95038c55',
        'file': 'sglang/srt/hardware_backend/gpu/quantization/gptq_kernels.py',
        'before_sha256': digest,
        'after_sha256': hashlib.sha256(patched.encode()).hexdigest(),
        'reason': 'Pass the already-localized dispatcher mask so Marlin skips -1 expert IDs '
                  'and clears nonlocal output rows.',
    }
    (work/'serving-patches.json').write_text(json.dumps([report], indent=2))
    print('Applied pinned GPTQ Marlin expert-parallel mask correction.', flush=True)
    return report


def patch_l4_attention(site: Path, work: Path):
    path = site/'sglang/srt/layers/attention/qwen_sparse_attn_backend.py'
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    if digest != QSA_SOURCE_SHA256:
        raise RuntimeError('Unexpected QSA source; refusing the pinned L4 adaptation: '+digest)
    source = original.decode()
    if source.count(QSA_OLD) != 1:
        raise RuntimeError('The L4 attention patch has no unique insertion point')
    patched = source.replace(QSA_OLD, QSA_NEW)
    compile(patched, str(path), 'exec')
    path.write_text(patched)
    helper = Path(__file__).with_name('l4_attention.py').read_bytes()
    (site/'sglang/srt/layers/attention/qsa/arc_l4_decode.py').write_bytes(helper)
    split_helper = Path(__file__).with_name('l4_split.py').read_bytes()
    (site/'sglang/srt/layers/attention/qsa/arc_l4_split.py').write_bytes(split_helper)
    record = dict(patch='ada_qsa_triton_decode', before_sha256=digest,
                  after_sha256=hashlib.sha256(patched.encode()).hexdigest(),
                  helper_sha256=hashlib.sha256(helper).hexdigest(),
                  split_helper_sha256=hashlib.sha256(split_helper).hexdigest())
    report_path = work/'serving-patches.json'
    reports = json.loads(report_path.read_text()) if report_path.exists() else []
    reports.append(record)
    report_path.write_text(json.dumps(reports, indent=2))
    print('Applied pinned QSA Triton decode adaptation for Ada.', flush=True)
    return record


def patch_mtp_shared_weights(site: Path, work: Path):
    """Release duplicate draft embedding/head weights before cache profiling.

    The scheduler loads both models, sizes the target pool from free memory,
    then allocates the draft pool. The pinned draft worker only shares weights in
    that last step. Move its unchanged sharing hooks to the end of construction,
    before the scheduler profiles the pool. No inference arithmetic changes.
    """
    path=site/'sglang/srt/speculative/eagle_worker_v2.py'
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if digest!=EAGLE_SOURCE_SHA256:
        raise RuntimeError('Unexpected speculative worker source: '+digest)
    source=raw.decode()
    hooks='        self.init_token_map()\n        self.init_lm_head()\n'
    line='        self.plan_stream, self.plan_stream_ctx = get_plan_stream(self.device)\n'
    anchor=line+'\n    def alloc_memory_pool('
    assert source.count(hooks)==1 and source.count(anchor)==1
    source=source.replace(hooks,'',1).replace(anchor,line+'''
        # Share resident target weights before the scheduler profiles KV space.
'''+hooks+'\n    def alloc_memory_pool(',1)
    compile(source,str(path),'exec');path.write_text(source)
    record=dict(patch='mtp_share_weights_before_cache_profiling',before_sha256=digest,
                after_sha256=hashlib.sha256(source.encode()).hexdigest())
    report_path=work/'serving-patches.json'
    reports=json.loads(report_path.read_text());reports.append(record)
    report_path.write_text(json.dumps(reports,indent=2))
    print('Moved draft weight sharing before cache memory profiling.',flush=True)
    return record


QWEN4_SOURCE_SHA256 = '35a1785ce4c287821f00f1518b3880ab6838ef58d42fd51ece86d8098b2ed666'
QWEN4_LOAD_OLD = '''    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
'''
QWEN4_LOAD_NEW = '''    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        weights = _arc_expert_keep(weights, self.config)
        stacked_params_mapping = [
'''
QWEN4_HELPER = '''

def _arc_expert_keep(weights, config):
    """Load a per-layer subset of routed experts (ARC notebook expert pruning).

    Active only when ARC_EXPERT_KEEP names a keep map whose expert count equals
    this model's configured count (the draft model keeps all of its experts).
    Unlisted experts are skipped; kept experts are renumbered in ascending
    original order; the router keeps the matching rows, so top-k selection
    and renormalization run over the kept experts only.
    """
    import json as _json
    import os as _os
    import re as _re

    path = _os.environ.get("ARC_EXPERT_KEEP")
    text = getattr(config, "text_config", config)
    count = getattr(text, "num_experts", None) or getattr(config, "num_experts", None)
    keep = _json.loads(open(path).read()) if path else None
    if not keep or count != keep["num_experts"]:
        yield from weights
        return
    layers = {int(k): v for k, v in keep["layers"].items()}
    renumber = {k: {old: new for new, old in enumerate(v)} for k, v in layers.items()}
    rows = {k: torch.tensor(v, dtype=torch.long) for k, v in layers.items()}
    expert = _re.compile(r"^(.*\\.layers\\.(\\d+)\\.mlp\\.experts\\.)(\\d+)(\\..*)$")
    gate = _re.compile(r"^.*\\.layers\\.(\\d+)\\.mlp\\.gate\\.weight$")
    stats = {"kept": 0, "dropped": 0, "gates": 0}
    for name, tensor in weights:
        if not name.startswith("mtp"):
            match = expert.match(name)
            if match:
                new = renumber[int(match.group(2))].get(int(match.group(3)))
                if new is None:
                    stats["dropped"] += 1
                    continue
                name = match.group(1) + str(new) + match.group(4)
                stats["kept"] += 1
            else:
                match = gate.match(name)
                if match:
                    index = rows[int(match.group(1))]
                    if tensor.shape[0] != keep["original_experts"]:
                        raise RuntimeError("Unexpected router shape for expert pruning: " + str(tuple(tensor.shape)))
                    tensor = tensor.index_select(0, index.to(tensor.device))
                    stats["gates"] += 1
        yield name, tensor
    logger.info("ARC expert keep map applied: %s", stats)
    if stats["dropped"] == 0 or stats["gates"] != len(layers):
        raise RuntimeError("ARC expert keep map matched no checkpoint experts or routers: " + str(stats))
'''


def patch_expert_prune(site: Path, work: Path):
    """Insert the keep-map hook at the start of Qwen4Exp's checkpoint loader."""
    path = site/'sglang/srt/models/qwen4_exp.py'
    raw = path.read_bytes();digest = hashlib.sha256(raw).hexdigest()
    if b'_arc_expert_keep' in raw and hashlib.sha256(raw.decode().replace(QWEN4_LOAD_NEW, QWEN4_LOAD_OLD).replace(
            QWEN4_HELPER+'\n\nEntryClass = ', '\nEntryClass = ').encode()).hexdigest() == QWEN4_SOURCE_SHA256:
        patch_expert_location(site, work)
        return {'patch': 'qwen4_expert_keep_hook', 'already_applied': True}
    if digest != QWEN4_SOURCE_SHA256:
        raise RuntimeError('Unexpected Qwen4Exp source; refusing the expert keep hook: '+digest)
    source = raw.decode()
    if source.count(QWEN4_LOAD_OLD) != 1 or source.count('\nEntryClass = ') != 1:
        raise RuntimeError('The expert keep hook has no unique insertion point')
    source = source.replace(QWEN4_LOAD_OLD, QWEN4_LOAD_NEW)
    source = source.replace('\nEntryClass = ', QWEN4_HELPER+'\n\nEntryClass = ')
    compile(source, str(path), 'exec')
    path.write_text(source)
    record = dict(patch='qwen4_expert_keep_hook', before_sha256=digest,
                  after_sha256=hashlib.sha256(source.encode()).hexdigest())
    report_path = work/'serving-patches.json'
    reports = json.loads(report_path.read_text()) if report_path.exists() else []
    reports.append(record)
    report_path.write_text(json.dumps(reports, indent=2))
    print('Applied expert keep-map loader hook.', flush=True)
    patch_expert_location(site, work)
    return record


EXPERT_LOCATION_SHA256 = 'b59e98a7eafc9a040e0626aff3e422b036ef1c18b8a67383e546f52868cb7d09'
EXPERT_LOCATION_OLD = """        if layer_id >= cpu_map.shape[0]:
            if require_global_experts:"""
EXPERT_LOCATION_NEW = """        if layer_id >= cpu_map.shape[0] or logical_expert_id >= cpu_map.shape[1]:
            # ARC expert pruning: the unpruned MTP draft has more experts than
            # the pruned target's map; it uses the same identity layout.
            if require_global_experts and logical_expert_id < cpu_map.shape[-1]:"""


def patch_expert_location(site: Path, work: Path):
    """Identity expert placement for a draft layer with more experts than the pruned target."""
    path = site/'sglang/srt/eplb/expert_location.py'
    raw = path.read_bytes();digest = hashlib.sha256(raw).hexdigest()
    source = raw.decode()
    if EXPERT_LOCATION_NEW in source and hashlib.sha256(source.replace(EXPERT_LOCATION_NEW, EXPERT_LOCATION_OLD).encode()).hexdigest() == EXPERT_LOCATION_SHA256:
        return {'patch': 'expert_location_draft_identity', 'already_applied': True}
    if digest != EXPERT_LOCATION_SHA256:
        raise RuntimeError('Unexpected expert location source; refusing the draft identity patch: '+digest)
    if source.count(EXPERT_LOCATION_OLD) != 1:
        raise RuntimeError('The expert location patch has no unique insertion point')
    source = source.replace(EXPERT_LOCATION_OLD, EXPERT_LOCATION_NEW)
    compile(source, str(path), 'exec')
    path.write_text(source)
    record = dict(patch='expert_location_draft_identity', before_sha256=digest,
                  after_sha256=hashlib.sha256(source.encode()).hexdigest())
    report_path = work/'serving-patches.json'
    reports = json.loads(report_path.read_text()) if report_path.exists() else []
    reports.append(record)
    report_path.write_text(json.dumps(reports, indent=2))
    print('Applied draft expert-location identity fallback.', flush=True)
    return record


SERVING_CHAT_SHA256 = 'f52ae6d856cf407ba40840f71c8de641ba6bffc1b4732d80ef38bc6bd4a51cf7'
FORCED_TOOL_OLD = '''            if not isinstance(request.tool_choice, str):
                tools = [
                    item.model_dump()
                    for item in request.tools or []
                    if item.function.name == request.tool_choice.function.name
                ] or None
            elif request.tools:'''
FORCED_TOOL_NEW = '''            if not isinstance(request.tool_choice, str) and request.tools:
                # ARC prefix reuse: render every tool the client sent, as on
                # its ordinary turns. Dropping the unchosen tools rewrote the
                # system prompt on each forced-submit turn, so the radix cache
                # missed the whole conversation on that turn and the next one.
                # The forced tool is still enforced by the call constraint below.
                tools = [item.model_dump() for item in request.tools]
            elif request.tools:'''


def patch_forced_tool_prompt(site: Path, work: Path):
    """Keep the system prompt identical on forced-tool turns (prefix cache reuse)."""
    path = site/'sglang/srt/entrypoints/openai/serving_chat.py'
    raw = path.read_bytes();digest = hashlib.sha256(raw).hexdigest()
    source = raw.decode()
    if FORCED_TOOL_NEW in source:
        return {'patch': 'forced_tool_full_tool_list', 'already_applied': True}
    if digest != SERVING_CHAT_SHA256:
        raise RuntimeError('Unexpected chat serving source; refusing the forced-tool prompt patch: '+digest)
    if source.count(FORCED_TOOL_OLD) != 1:
        raise RuntimeError('The forced-tool prompt patch has no unique insertion point')
    source = source.replace(FORCED_TOOL_OLD, FORCED_TOOL_NEW)
    compile(source, str(path), 'exec')
    path.write_text(source)
    record = dict(patch='forced_tool_full_tool_list', before_sha256=digest,
                  after_sha256=hashlib.sha256(source.encode()).hexdigest())
    report_path = work/'serving-patches.json'
    reports = json.loads(report_path.read_text()) if report_path.exists() else []
    reports.append(record)
    report_path.write_text(json.dumps(reports, indent=2))
    print('Applied forced-tool full tool-list rendering (prefix reuse).', flush=True)
    return record
