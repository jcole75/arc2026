#!/usr/bin/env python3
"""One group-relative LoRA policy-gradient update from native ARC trajectories."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import math
import sys
import time
from pathlib import Path

def reward_advantages(group: dict) -> tuple[list[float], list[float]]:
    episodes = [episode for episode in group.get("episodes", []) if episode.get("valid")]
    if len(episodes) < 2:
        raise ValueError("at least two valid sibling trajectories are required")
    rewards = [float(episode["reward"]) for episode in episodes]
    if not all(math.isfinite(value) for value in rewards):
        raise ValueError("all rewards must be finite")
    center = sum(rewards) / len(rewards)
    return rewards, [value - center for value in rewards]


def backend_audit_usable(audit: dict) -> bool:
    """Accept small numerical drift while bounding corrected tail mass."""
    if not all(math.isfinite(float(value)) for value in audit.values()
               if isinstance(value, (int, float))):
        return False
    return bool(
        audit["mean_abs"] <= 0.05
        and audit["p99_abs"] <= 0.30
        # Positive drift can amplify an off-policy token and is the dangerous
        # tail. Negative drift only downweights it after exp(delta), while the
        # total negative-tail mass remains bounded below.
        and audit.get("max_positive", audit["max_abs"]) <= 2.0
        and audit["fraction_upper_capped"] <= 0.001
        and audit["fraction_abs_gt_one"] <= 0.001
    )


def selected_generation_tokens(request: dict, max_sequence_tokens: int) -> int:
    """Return the causally exact response prefix that fits the sequence bound."""
    if max_sequence_tokens <= 0:
        raise ValueError("max_sequence_tokens must be positive")
    available = max_sequence_tokens - len(request["prompt_token_ids"])
    return max(0, min(len(request["gen_token_ids"]), available))


def gradient_preflight(episodes, max_sequence_tokens, allow_prefix=False):
    """Fail before loading weights if any action would silently lose gradients."""
    rows = []
    for episode in episodes:
        for index, request in enumerate(episode["requests"]):
            generated = len(request["gen_token_ids"])
            if not request["prompt_token_ids"] or not generated:
                raise ValueError("empty prompt or generated action")
            if generated != len(request["gen_logprobs"]):
                raise ValueError("capture cardinality mismatch")
            selected = selected_generation_tokens(request, max_sequence_tokens)
            rows.append({"episode": episode["episode_id"], "request": index,
                         "prompt_tokens": len(request["prompt_token_ids"]),
                         "generated_tokens": generated, "selected_tokens": selected})
    if not rows:
        raise ValueError("no captured actions")
    dropped = sum(row["generated_tokens"] - row["selected_tokens"] for row in rows)
    if dropped and not allow_prefix:
        longest = max(row["prompt_tokens"] + row["generated_tokens"] for row in rows)
        raise ValueError(f"full gradient coverage required: bound {max_sequence_tokens} "
                         f"would discard {dropped} tokens; longest request {longest}")
    return {"mode": "legacy_prefix" if allow_prefix else "full_actions",
            "max_sequence_tokens": max_sequence_tokens,
            "rollout_tokens": sum(row["generated_tokens"] for row in rows),
            "dropped_tokens": dropped, "requests": rows}


def training_runtime(require_fast=False):
    import torch
    from packaging.version import Version
    from transformers.models.qwen3_5 import modeling_qwen3_5 as implementation

    fast = bool(implementation.is_fast_path_available)
    if require_fast and not fast:
        raise RuntimeError("fast training kernels required; refusing Torch fallback")
    packages = {}
    for name in ("torch", "transformers", "peft", "triton", "flash-linear-attention",
                 "fla-core", "causal-conv1d"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    capability = torch.cuda.get_device_capability()
    if fast and capability[0] == 9 and Version("3.4") <= Version(packages["triton"]) < Version("3.7.1"):
        raise RuntimeError("Hopper gated-delta backward requires Triton >=3.7.1; known incorrect-gradient compiler range")
    return {"python": sys.executable, "packages": packages, "fast_path": fast,
            "device_capability": capability,
            "implementation": implementation.__file__}


def response_logprobs(model, request, gradients=False, generated_limit=None, reference=False):
    import torch
    from torch.utils.checkpoint import checkpoint
    if __package__:
        from .rlvr_sampling import sampled_logprobs
    else:
        from rlvr_sampling import sampled_logprobs

    prompt, generated = request["prompt_token_ids"], request["gen_token_ids"]
    if generated_limit is not None:
        generated = generated[:generated_limit]
    if not generated:
        raise ValueError("at least one generated token is required")
    ids = torch.tensor([prompt + generated], device="cuda", dtype=torch.long)
    core = model.get_base_model()
    hidden = core.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    selected = hidden[len(prompt) - 1:len(prompt) + len(generated) - 1]
    target = ids[0, len(prompt):]

    def head(states, targets):
        logits = core.lm_head(states).float()
        return sampled_logprobs(logits, targets, request.get('sampling'), reference=reference)

    parts = []
    for start in range(0, len(generated), 128):
        states, targets = selected[start:start + 128], target[start:start + 128]
        parts.append(
            checkpoint(head, states, targets, use_reentrant=False)
            if gradients else head(states, targets)
        )
    return torch.cat(parts)


def cpu_tree(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def require_finite_tree(value, label="checkpoint"):
    """Reject corrupted optimizer moments/parameters before marking PASS."""
    import torch

    if torch.is_tensor(value):
        if not torch.isfinite(value).all():
            raise ValueError(f"nonfinite {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite_tree(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"nonfinite {label}")


def validate_optimizer_receipt(state, *, adapter_sha, receipt=None):
    """Bind the resumed Adam state to its adapter, including legacy results."""
    expected = state.get("adapter_sha256") or (receipt or {}).get("adapter_sha256")
    if expected != adapter_sha:
        raise ValueError("optimizer/adapter identity mismatch or missing receipt")
    updates = state.get("updates")
    if type(updates) is not int or updates < 1:
        raise ValueError("invalid optimizer update count")
    if receipt and receipt.get("optimizer_updates") != updates:
        raise ValueError("optimizer/result update count mismatch")


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from rlvr_core import MODEL, digest, read_json, write_json
    from rlvr_harness_reward import REWARD_V2, has_learning_signal
    from rlvr_training_kernels import configure_kernel_environment, configure_training_kernels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimizer", type=Path)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--max-sequence-tokens", type=int, default=65_536)
    parser.add_argument("--allow-prefix-gradient", action="store_true",
                        help="Explicit legacy comparison only; permits incomplete gradients")
    parser.add_argument("--require-fast-kernels", action="store_true")
    parser.add_argument("--kernel-profile", choices=['native','torch_full','torch_segmented','delta_fp32_tf32x3'], default='native')
    args = parser.parse_args()
    group = read_json(args.group)
    episodes = [episode for episode in group.get("episodes", []) if episode.get("valid")]
    if group['identity'].get('reward_version') != REWARD_V2:
        raise ValueError('new training requires audited host-prediction rewards; preserve legacy groups separately')
    if not has_learning_signal(episodes):
        raise ValueError('no verified quality or successful-efficiency contrast')
    if any(episode.get('training_metrics', {}).get('reward_receipt_version') != 'host_predictions_v1'
           for episode in episodes):
        raise ValueError('missing independent training prediction receipt')
    if any(episode.get('protocol_isolation_verified') is not True for episode in episodes):
        raise ValueError('missing label-isolation/protocol acceptance')
    if any(not request.get('tool_integrity', {}).get('valid')
           for episode in episodes for request in episode.get('requests', [])):
        raise ValueError('missing or invalid parser integrity receipt')
    rewards, advantages = reward_advantages(group)
    if max(rewards) - min(rewards) < 0.02:
        raise ValueError("insufficient dense reward contrast")
    if digest(args.adapter / "adapter_model.safetensors") != group["identity"]["policy_sha256"]:
        raise ValueError("rollout/update policy identity mismatch")
    preflight = gradient_preflight(episodes, args.max_sequence_tokens, args.allow_prefix_gradient)
    configure_kernel_environment(args.kernel_profile)
    runtime = training_runtime(args.require_fast_kernels)
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "PREFLIGHT.json", {**preflight, "runtime": runtime})
    started = time.time()
    torch.set_num_threads(4)
    torch.manual_seed(group["identity"]["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda:0",
        local_files_only=True, trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    runtime['kernel_profile'] = configure_training_kernels(model, args.kernel_profile)
    # Sampling and replay must use the same policy even if future adapters
    # introduce dropout. Gradient checkpointing still requires train() below.
    disabled_dropout = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p:
            disabled_dropout.append({"name": name, "old_p": module.p})
            module.p = 0.0
    runtime["disabled_dropout"] = disabled_dropout
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not named or any("lora_" not in name for name, _ in named):
        raise RuntimeError("base weights must remain frozen")
    parameters = [value for _, value in named]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    prior_updates = 0
    if args.optimizer:
        state = torch.load(args.optimizer, map_location="cpu", weights_only=True)
        receipt_path = args.optimizer.parent / "RESULT.json"
        receipt = read_json(receipt_path) if receipt_path.exists() else None
        validate_optimizer_receipt(state, adapter_sha=digest(args.adapter / "adapter_model.safetensors"),
                                   receipt=receipt)
        if receipt and receipt.get("optimizer_sha256") and digest(args.optimizer) != receipt["optimizer_sha256"]:
            raise ValueError("optimizer checksum mismatch")
        require_finite_tree(state["optimizer"], "loaded_optimizer")
        if state["parameter_names"] != [name for name, _ in named]:
            raise RuntimeError("optimizer parameter ordering mismatch")
        optimizer.load_state_dict(state["optimizer"])
        # load_state_dict otherwise silently overrides the requested LR.
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = args.lr
        prior_updates = state["updates"]
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    prepared, differences = [], []
    selected_by_episode = []
    selection = {
        "method": preflight["mode"],
        "max_sequence_tokens": args.max_sequence_tokens,
        "total_requests": 0,
        "selected_requests": 0,
        "skipped_requests": 0,
        "rollout_tokens": 0,
        "selected_tokens": 0,
    }
    model.eval()
    for episode, advantage in zip(episodes, advantages, strict=True):
        episode_prepared = []
        episode_selected_tokens = 0
        for request in episode["requests"]:
            if len(request["gen_token_ids"]) != len(request["gen_logprobs"]):
                raise ValueError("capture cardinality mismatch")
            selection["total_requests"] += 1
            selection["rollout_tokens"] += len(request["gen_token_ids"])
            write_json(args.output / "PROGRESS.json", {
                "phase": "probability_audit", "request": selection["total_requests"],
                "requests": len(preflight["requests"]), "observed_unix": time.time(),
                "elapsed_seconds": time.time() - started})
            with torch.no_grad():
                old = response_logprobs(model, request).detach().cpu()
                with model.disable_adapter():
                    reference = response_logprobs(model, request, reference=True).detach().cpu()
            rollout = torch.tensor(request["gen_logprobs"], dtype=torch.float32)
            delta = old - rollout
            differences.extend(delta.tolist())
            selected_tokens = selected_generation_tokens(request, args.max_sequence_tokens)
            if selected_tokens:
                selection["selected_requests"] += 1
                selection["selected_tokens"] += selected_tokens
                episode_selected_tokens += selected_tokens
                episode_prepared.append((request, old, reference, advantage, selected_tokens))
            else:
                selection["skipped_requests"] += 1
        if episode_selected_tokens <= 0:
            raise RuntimeError("sequence bound selected no gradient tokens for an episode")
        selected_by_episode.append(episode_selected_tokens)
        prepared.extend(
            (*item, episode_selected_tokens) for item in episode_prepared
        )
    delta = torch.tensor(differences)
    absolute = delta.abs()
    audit = {
        "tokens": len(delta),
        "mean_abs": float(absolute.mean()),
        "p99_abs": float(absolute.quantile(0.99)),
        "max_abs": float(absolute.max()),
        "max_positive": float(delta.max()),
        "min_signed": float(delta.min()),
        "signed_mean": float(delta.mean()),
        "fraction_upper_capped": float((delta > math.log(2)).float().mean()),
        "fraction_abs_gt_one": float((absolute > 1.0).float().mean()),
        "correction": "token importance sampling, upper cap 2",
        "gradient_selection": {
            **selection,
            "selected_fraction": selection["selected_tokens"] / selection["rollout_tokens"],
            "selected_tokens_by_episode": selected_by_episode,
        },
    }
    audit["usable_with_correction"] = backend_audit_usable(audit)
    write_json(args.output / "BACKEND_AUDIT.json", audit)
    if not audit["usable_with_correction"]:
        raise RuntimeError("backend mismatch exceeds bounded-correction gate")
    gc.collect()
    torch.cuda.empty_cache()
    model.train()
    total_loss = 0.0
    before = {name: parameter.detach().cpu().clone() for name, parameter in named}
    sibling_count = len(episodes)
    for request_index, (request, old_cpu, ref_cpu, advantage, selected_tokens, episode_tokens) in enumerate(prepared):
        write_json(args.output / "PROGRESS.json", {
            "phase": "backpropagation", "request": request_index + 1,
            "requests": len(prepared), "observed_unix": time.time(),
            "elapsed_seconds": time.time() - started})
        old = old_cpu[:selected_tokens].cuda()
        reference = ref_cpu[:selected_tokens].cuda()
        rollout = torch.tensor(request["gen_logprobs"][:selected_tokens], device="cuda")
        correction = (old - rollout).exp().clamp(max=2.0).detach()
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            new = response_logprobs(
                model, request, gradients=True, generated_limit=selected_tokens
            )
            ratio = (new - old).exp()
            policy_loss = -torch.minimum(
                ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
            ) * correction
            ref_delta = (reference - new).clamp(-20, 20)
            kl = ref_delta.exp() - ref_delta - 1
            loss = (policy_loss + 0.001 * kl * correction).sum() / (
                sibling_count * episode_tokens
            )
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite policy loss")
        loss.backward()
        total_loss += float(loss.detach())
        del new, loss, old, reference, rollout, ratio, policy_loss, kl, ref_delta
        gc.collect()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not torch.isfinite(norm) or float(norm) <= 0:
        raise RuntimeError("no finite nonzero gradient")
    optimizer.step()
    torch.cuda.synchronize()
    require_finite_tree(dict(named), "updated_adapter")
    require_finite_tree(optimizer.state_dict(), "updated_optimizer")
    changed = sum(
        not torch.equal(before[name], parameter.detach().cpu())
        for name, parameter in named
    )
    if not changed:
        raise RuntimeError("adapter tensors did not change")
    optimizer.zero_grad(set_to_none=True)
    model.save_pretrained(args.output / "policy_adapter")
    adapter_sha = digest(args.output / "policy_adapter/adapter_model.safetensors")
    torch.save({
        "optimizer": cpu_tree(optimizer.state_dict()),
        "updates": prior_updates + 1,
        "parameter_names": [name for name, _ in named],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "adapter_sha256": adapter_sha,
    }, args.output / "optimizer.pt.tmp")
    (args.output / "optimizer.pt.tmp").replace(args.output / "optimizer.pt")
    result = {
        "status": "PASS",
        "native_rl_update": True,
        "algorithm": "single-step group-relative policy gradient with token IS and reference KL",
        "optimizer_updates": prior_updates + 1,
        "optimizer_state_preserved": args.optimizer is not None,
        "optimizer_sha256": digest(args.output / "optimizer.pt"),
        "learning_rate": args.lr,
        "training_runtime": runtime,
        "full_gradient_coverage": preflight["dropped_tokens"] == 0,
        "source_group": str(args.group.resolve()),
        "rewards": rewards,
        "advantages": advantages,
        "loss": total_loss,
        "gradient_norm": float(norm),
        "changed_adapter_tensors": changed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "elapsed_seconds": time.time() - started,
        "adapter_sha256": adapter_sha,
        "backend_audit": audit,
        "group_sha256": digest(args.group),
        "accuracy_improvement_claimed": False,
        "reference_distribution": "unfiltered frozen base; optimized policy replays captured sampling",
        "sampling_contracts": [episode['requests'][0].get('sampling') for episode in episodes],
    }
    write_json(args.output / "RESULT.json", result)
    print(result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
