"""Label-free routing helpers for a Qwen3.8 OpenCode compaction alias.

The production vLLM server exposes one served model ID.  OpenCode may still
have two local model aliases that point at that same remote ID: the solver
alias keeps thinking enabled, while the hidden compaction agent supplies an
explicit ``enable_thinking=false`` template kwarg and a smaller output cap.
This module builds and validates that boundary without contacting a server.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from typing import Any, Mapping


SERVED_MODEL_ID = os.environ.get("ARC2_RLVR_HARNESS_MODEL_ID", "qwen38-nvfp4")
SOLVER_ALIAS = SERVED_MODEL_ID
COMPACTION_ALIAS = SOLVER_ALIAS + "-compact"
MODEL_DISPLAY_NAME = os.environ.get("ARC2_RLVR_MODEL_DISPLAY_NAME", "Qwen3.8-27B")
SOLVER_VARIANT = "xhigh"
COMPACTION_VARIANT = "none"
SOLVER_MAX_TOKENS = 32768
COMPACTION_MAX_TOKENS = 8192
# Keep the matched ARC experiment's context budget.  The saved vLLM teacher
# can advertise a larger native context, but changing this value would change
# the experiment rather than isolate compaction routing.
CONTEXT_LIMIT = 65536


class RoutingIdentityError(ValueError):
    """Raised when an alias or response cannot be bound to the served model."""


@dataclass(frozen=True)
class AliasRoute:
    role: str
    alias: str
    model_ref: str
    served_model_id: str
    variant: str
    reasoning_effort: str
    enable_thinking: bool
    max_tokens: int

    @property
    def chat_template_kwargs(self) -> dict[str, bool]:
        return {"enable_thinking": self.enable_thinking}

    @property
    def agent_options(self) -> dict[str, Any]:
        # OpenCode's provider adapter consumes camelCase generation options.
        # The nested vLLM kwarg is the authoritative template switch.
        return {
            "reasoningEffort": self.reasoning_effort,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": self.chat_template_kwargs,
        }


def routes(provider_id: str = "vllm", served_model_id: str = SERVED_MODEL_ID) -> tuple[AliasRoute, AliasRoute]:
    return (
        AliasRoute(
            role="solver",
            alias=SOLVER_ALIAS,
            model_ref=f"{provider_id}/{SOLVER_ALIAS}",
            served_model_id=served_model_id,
            variant=SOLVER_VARIANT,
            reasoning_effort="xhigh",
            enable_thinking=True,
            max_tokens=SOLVER_MAX_TOKENS,
        ),
        AliasRoute(
            role="compaction",
            alias=COMPACTION_ALIAS,
            model_ref=f"{provider_id}/{COMPACTION_ALIAS}",
            served_model_id=served_model_id,
            variant=COMPACTION_VARIANT,
            reasoning_effort="none",
            enable_thinking=False,
            max_tokens=COMPACTION_MAX_TOKENS,
        ),
    )


def build_opencode_config(base_url: str, provider_id: str = "vllm", served_model_id: str = SERVED_MODEL_ID) -> dict[str, Any]:
    solver, compact = routes(provider_id, served_model_id)
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": solver.model_ref,
        "small_model": compact.model_ref,
        "provider": {
            provider_id: {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": base_url.rstrip("/") + "/v1"},
                "models": {
                    solver.alias: {
                        "id": solver.served_model_id,
                        "name": MODEL_DISPLAY_NAME + " solver",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": True,
                        "limit": {"context": CONTEXT_LIMIT, "output": SOLVER_MAX_TOKENS},
                        "variants": {SOLVER_VARIANT: {"reasoningEffort": solver.reasoning_effort}},
                    },
                    compact.alias: {
                        "id": compact.served_model_id,
                        "name": MODEL_DISPLAY_NAME + " compaction alias",
                        "reasoning": True,
                        "temperature": True,
                        "tool_call": True,
                        "limit": {"context": CONTEXT_LIMIT, "output": COMPACTION_MAX_TOKENS},
                        "variants": {COMPACTION_VARIANT: {"reasoningEffort": compact.reasoning_effort}},
                    },
                },
            }
        },
        "agent": {
            "build": {
                "model": solver.model_ref,
                "variant": solver.variant,
                "options": solver.agent_options,
            },
            "compaction": {
                "model": compact.model_ref,
                "variant": compact.variant,
                "options": compact.agent_options,
            },
        },
        "compaction": {"auto": True, "reserved": 256},
    }


def apply_compaction_policy(
    existing_config: Mapping[str, Any],
    *,
    provider_id: str = "vllm",
    served_model_id: str = SERVED_MODEL_ID,
) -> dict[str, Any]:
    """Add the compact alias/agent while preserving the existing config.

    This is the integration interface for the production runner.  It copies
    the caller's JSON-like config and changes only the provider model map's
    new compact alias and the hidden ``agent.compaction`` route.  The root
    model, provider options, permissions, and top-level compaction settings
    are left untouched.  An existing compact alias with a different served
    ID is rejected rather than silently redirected.
    """
    if not isinstance(existing_config, Mapping):
        raise RoutingIdentityError("OpenCode config must be an object")
    result = copy.deepcopy(dict(existing_config))
    providers = result.get("provider")
    if not isinstance(providers, Mapping):
        raise RoutingIdentityError("OpenCode config has no provider map")
    provider = providers.get(provider_id)
    if not isinstance(provider, Mapping):
        raise RoutingIdentityError(f"provider {provider_id!r} is absent")
    models = provider.get("models")
    if not isinstance(models, Mapping):
        raise RoutingIdentityError(f"provider {provider_id!r} has no models map")
    root_ref = result.get("model")
    expected_prefix = provider_id + "/"
    if not isinstance(root_ref, str) or not root_ref.startswith(expected_prefix):
        raise RoutingIdentityError(f"root model must be a {expected_prefix}<alias> reference")
    root_alias = root_ref[len(expected_prefix) :]
    root_model = models.get(root_alias)
    # OpenCode permits a model key to stand in for its remote ID when ``id``
    # is omitted.  Accept that exact implicit binding, but reject every other
    # missing or mismatched identity without rewriting the root model.
    if not isinstance(root_model, Mapping) or root_model.get("id", root_alias) != served_model_id:
        raise RoutingIdentityError(f"root alias {root_ref!r} is not bound to {served_model_id!r}")

    compact_existing = models.get(COMPACTION_ALIAS)
    if compact_existing is not None and (
        not isinstance(compact_existing, Mapping) or compact_existing.get("id") != served_model_id
    ):
        raise RoutingIdentityError(f"existing compact alias {COMPACTION_ALIAS!r} is bound to another model")
    compact_model = copy.deepcopy(dict(root_model))
    compact_model["id"] = served_model_id
    compact_model["name"] = MODEL_DISPLAY_NAME + " compaction alias"
    limits = compact_model.get("limit")
    if isinstance(limits, Mapping):
        compact_limits = copy.deepcopy(dict(limits))
    else:
        compact_limits = {"context": CONTEXT_LIMIT}
    compact_limits["output"] = COMPACTION_MAX_TOKENS
    compact_model["limit"] = compact_limits
    compact_model["variants"] = {COMPACTION_VARIANT: {"reasoningEffort": COMPACTION_VARIANT}}
    # Assigning this one new key is the only provider-model mutation.
    provider["models"] = dict(models)
    provider["models"][COMPACTION_ALIAS] = compact_model

    agents = result.get("agent")
    if not isinstance(agents, Mapping):
        agents = {}
        result["agent"] = agents
    else:
        result["agent"] = dict(agents)
    existing_compaction = agents.get("compaction")
    compact_agent = copy.deepcopy(dict(existing_compaction)) if isinstance(existing_compaction, Mapping) else {}
    compact_agent["model"] = f"{provider_id}/{COMPACTION_ALIAS}"
    compact_agent["variant"] = COMPACTION_VARIANT
    options = compact_agent.get("options")
    compact_options = copy.deepcopy(dict(options)) if isinstance(options, Mapping) else {}
    compact_options.update(
        {
            "reasoningEffort": COMPACTION_VARIANT,
            "max_tokens": COMPACTION_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    compact_agent["options"] = compact_options
    result["agent"]["compaction"] = compact_agent
    return result


def apply_compaction_thinking_only_policy(
    existing_config: Mapping[str, Any],
    *,
    provider_id: str = "vllm",
    served_model_id: str = SERVED_MODEL_ID,
) -> dict[str, Any]:
    """Add a same-limit compaction route with only thinking disabled.

    This is the matched one-factor policy for the production Qwen experiment.
    The root model's limit, variants, provider options, and agent settings are
    copied unchanged into a second local alias bound to the same served model.
    The hidden compaction agent receives no ``reasoningEffort`` or token-cap
    override; its sole generation change is
    ``chat_template_kwargs.enable_thinking=False``.  Removing stale routing
    keys from a pre-existing compaction agent prevents an earlier compact
    policy from silently confounding the comparison.

    The caller's config is deep-copied.  Identity is checked before the alias
    is admitted, and an existing alias bound to another served ID fails closed.
    """
    if not isinstance(existing_config, Mapping):
        raise RoutingIdentityError("OpenCode config must be an object")
    result = copy.deepcopy(dict(existing_config))
    providers = result.get("provider")
    if not isinstance(providers, Mapping):
        raise RoutingIdentityError("OpenCode config has no provider map")
    provider = providers.get(provider_id)
    if not isinstance(provider, Mapping):
        raise RoutingIdentityError(f"provider {provider_id!r} is absent")
    models = provider.get("models")
    if not isinstance(models, Mapping):
        raise RoutingIdentityError(f"provider {provider_id!r} has no models map")
    root_ref = result.get("model")
    expected_prefix = provider_id + "/"
    if not isinstance(root_ref, str) or not root_ref.startswith(expected_prefix):
        raise RoutingIdentityError(f"root model must be a {expected_prefix}<alias> reference")
    root_alias = root_ref[len(expected_prefix) :]
    root_model = models.get(root_alias)
    if not isinstance(root_model, Mapping) or root_model.get("id", root_alias) != served_model_id:
        raise RoutingIdentityError(f"root alias {root_ref!r} is not bound to {served_model_id!r}")

    compact_existing = models.get(COMPACTION_ALIAS)
    if compact_existing is not None and (
        not isinstance(compact_existing, Mapping) or compact_existing.get("id") != served_model_id
    ):
        raise RoutingIdentityError(f"existing compact alias {COMPACTION_ALIAS!r} is bound to another model")

    # The second key is local metadata only.  Copying the entire root model
    # keeps the context/output limits and provider capabilities matched; the
    # explicit ID is necessary when the root uses OpenCode's implicit ID rule.
    compact_model = copy.deepcopy(dict(root_model))
    compact_model["id"] = served_model_id
    provider["models"] = dict(models)
    provider["models"][COMPACTION_ALIAS] = compact_model

    agents = result.get("agent")
    if not isinstance(agents, Mapping):
        agents = {}
        result["agent"] = agents
    else:
        result["agent"] = dict(agents)
    existing_compaction = agents.get("compaction")
    compact_agent = copy.deepcopy(dict(existing_compaction)) if isinstance(existing_compaction, Mapping) else {}
    compact_agent["model"] = f"{provider_id}/{COMPACTION_ALIAS}"
    # A variant can inject reasoning_effort through the provider adapter.  The
    # one-factor route deliberately leaves it absent and relies on the model's
    # normal default plus the explicit template kwarg below.
    compact_agent.pop("variant", None)
    options = compact_agent.get("options")
    compact_options = copy.deepcopy(dict(options)) if isinstance(options, Mapping) else {}
    for stale_key in (
        "reasoningEffort",
        "reasoning_effort",
        "max_tokens",
        "max_completion_tokens",
        "maxCompletionTokens",
    ):
        compact_options.pop(stale_key, None)
    template_kwargs = compact_options.get("chat_template_kwargs")
    merged_template_kwargs = copy.deepcopy(dict(template_kwargs)) if isinstance(template_kwargs, Mapping) else {}
    merged_template_kwargs["enable_thinking"] = False
    compact_options["chat_template_kwargs"] = merged_template_kwargs
    compact_agent["options"] = compact_options
    result["agent"]["compaction"] = compact_agent
    return result


def build_vllm_payload(route: AliasRoute, messages: list[dict[str, Any]], *, seed: int = 0, temperature: float = 0.6) -> dict[str, Any]:
    """Build the body expected at the vLLM OpenAI-compatible boundary."""
    if route.served_model_id != SERVED_MODEL_ID:
        raise RoutingIdentityError("route is not bound to the pinned served model")
    return {
        "model": route.served_model_id,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": route.max_tokens,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": route.reasoning_effort,
        "chat_template_kwargs": route.chat_template_kwargs,
    }


def effective_vllm_template_kwargs(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the vLLM request rule: an explicit kwarg wins over auto mode."""
    effort = payload.get("reasoning_effort")
    result: dict[str, Any] = {}
    user = payload.get("chat_template_kwargs") or {}
    if effort is not None and "enable_thinking" not in user:
        result["enable_thinking"] = effort != "none"
    if not isinstance(user, Mapping):
        raise ValueError("chat_template_kwargs must be an object")
    result.update(user)
    return result


def validate_served_model_ids(models_payload: Mapping[str, Any], expected: str = SERVED_MODEL_ID) -> None:
    """Fail closed unless the server advertises the exact required model ID."""
    data = models_payload.get("data")
    if not isinstance(data, list):
        raise RoutingIdentityError("/v1/models response has no model list")
    ids = [item.get("id") for item in data if isinstance(item, Mapping)]
    if expected not in ids:
        raise RoutingIdentityError(f"required served model {expected!r} is absent")


def validate_completion_model(response_payload: Mapping[str, Any], expected: str = SERVED_MODEL_ID) -> None:
    """Fail closed if a completion identifies a different served model."""
    if response_payload.get("model") != expected:
        raise RoutingIdentityError(
            f"completion model {response_payload.get('model')!r} does not equal {expected!r}"
        )


def validate_opencode_alias_config(config: Mapping[str, Any], provider_id: str = "vllm", served_model_id: str = SERVED_MODEL_ID) -> None:
    """Check both aliases before any generation is admitted."""
    solver, compact = routes(provider_id, served_model_id)
    provider = (config.get("provider") or {}).get(provider_id)
    models = (provider or {}).get("models") if isinstance(provider, Mapping) else None
    agents = config.get("agent")
    if not isinstance(models, Mapping) or not isinstance(agents, Mapping):
        raise RoutingIdentityError("OpenCode config is missing provider models or agents")
    for route in (solver, compact):
        model = models.get(route.alias)
        if not isinstance(model, Mapping) or model.get("id", route.alias) != served_model_id:
            raise RoutingIdentityError(f"alias {route.alias!r} is not bound to {served_model_id!r}")
        agent_name = "build" if route.role == "solver" else "compaction"
        agent = agents.get(agent_name)
        if not isinstance(agent, Mapping) or agent.get("model") != route.model_ref:
            raise RoutingIdentityError(f"agent {agent_name!r} is not bound to alias {route.model_ref!r}")
        options = agent.get("options")
        if not isinstance(options, Mapping) or options.get("chat_template_kwargs") != route.chat_template_kwargs:
            raise RoutingIdentityError(f"agent {agent_name!r} lacks the explicit thinking switch")
        if options.get("max_tokens") != route.max_tokens:
            raise RoutingIdentityError(f"agent {agent_name!r} has an unexpected output ceiling")


__all__ = [
    "AliasRoute",
    "COMPACTION_ALIAS",
    "COMPACTION_MAX_TOKENS",
    "CONTEXT_LIMIT",
    "RoutingIdentityError",
    "SERVED_MODEL_ID",
    "SOLVER_ALIAS",
    "SOLVER_MAX_TOKENS",
    "build_opencode_config",
    "apply_compaction_policy",
    "apply_compaction_thinking_only_policy",
    "build_vllm_payload",
    "effective_vllm_template_kwargs",
    "routes",
    "validate_completion_model",
    "validate_opencode_alias_config",
    "validate_served_model_ids",
]
