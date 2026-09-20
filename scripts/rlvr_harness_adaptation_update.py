#!/usr/bin/env python3
"""One LoRA PPO update from harness-native ARC trajectories and dense rewards."""

from __future__ import annotations

import argparse
import gc
import math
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
    return bool(
        audit["mean_abs"] <= 0.05
        and audit["p99_abs"] <= 0.30
        and audit["max_abs"] <= 2.0
        and audit["fraction_upper_capped"] <= 0.001
        and audit["fraction_abs_gt_one"] <= 0.001
    )


def selected_generation_tokens(request: dict, max_sequence_tokens: int) -> int:
    """Return the causally exact response prefix that fits the sequence bound."""
    if max_sequence_tokens <= 0:
        raise ValueError("max_sequence_tokens must be positive")
    available = max_sequence_tokens - len(request["prompt_token_ids"])
    return max(0, min(len(request["gen_token_ids"]), available))


def response_logprobs(model, request, gradients=False, generated_limit=None):
    import torch
    from torch.utils.checkpoint import checkpoint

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
        return logits.gather(-1, targets[:, None]).squeeze(-1) - logits.logsumexp(-1)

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


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from rlvr_core import MODEL, digest, read_json, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimizer", type=Path)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--max-sequence-tokens", type=int, default=20_000)
    args = parser.parse_args()
    group = read_json(args.group)
    episodes = [episode for episode in group.get("episodes", []) if episode.get("valid")]
    rewards, advantages = reward_advantages(group)
    if max(rewards) - min(rewards) < 0.02:
        raise ValueError("insufficient dense reward contrast")
    if digest(args.adapter / "adapter_model.safetensors") != group["identity"]["policy_sha256"]:
        raise ValueError("rollout/update policy identity mismatch")
    args.output.mkdir(exist_ok=False)
    started = time.time()
    torch.set_num_threads(4)
    torch.manual_seed(group["identity"]["seed"])
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda:0",
        local_files_only=True, trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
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
        if state["parameter_names"] != [name for name, _ in named]:
            raise RuntimeError("optimizer parameter ordering mismatch")
        optimizer.load_state_dict(state["optimizer"])
        prior_updates = state["updates"]
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    prepared, differences = [], []
    selected_by_episode = []
    selection = {
        "method": "causally exact generated-prefix gradient bound",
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
            with torch.no_grad():
                old = response_logprobs(model, request).detach().cpu()
                with model.disable_adapter():
                    reference = response_logprobs(model, request).detach().cpu()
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
    for request, old_cpu, ref_cpu, advantage, selected_tokens, episode_tokens in prepared:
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
    changed = sum(
        not torch.equal(before[name], parameter.detach().cpu())
        for name, parameter in named
    )
    if not changed:
        raise RuntimeError("adapter tensors did not change")
    optimizer.zero_grad(set_to_none=True)
    model.save_pretrained(args.output / "policy_adapter")
    torch.save({
        "optimizer": cpu_tree(optimizer.state_dict()),
        "updates": prior_updates + 1,
        "parameter_names": [name for name, _ in named],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }, args.output / "optimizer.pt")
    result = {
        "status": "PASS",
        "native_rl_update": True,
        "algorithm": "group-relative PPO with dense harness reward, token IS, and reference KL",
        "optimizer_updates": prior_updates + 1,
        "optimizer_state_preserved": True,
        "rewards": rewards,
        "advantages": advantages,
        "loss": total_loss,
        "gradient_norm": float(norm),
        "changed_adapter_tensors": changed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "elapsed_seconds": time.time() - started,
        "adapter_sha256": digest(args.output / "policy_adapter/adapter_model.safetensors"),
        "backend_audit": audit,
        "group_sha256": digest(args.group),
        "accuracy_improvement_claimed": False,
    }
    write_json(args.output / "RESULT.json", result)
    print(result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
