from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRoute:
    purpose: str
    model: str
    provider_env: str
    configured: bool


@dataclass(frozen=True)
class GatewayStatus:
    routes: list[ModelRoute]
    primary_provider: str
    langfuse_configured: bool
    mem0_configured: bool


def gateway_status() -> GatewayStatus:
    router_model = os.getenv("HCM_ROUTER_MODEL", "groq/llama-3.1-8b-instant")
    reasoning_model = os.getenv("HCM_REASONING_MODEL", "openrouter/openai/gpt-4o-mini")
    embedding_model = os.getenv("HCM_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    routes = [
        ModelRoute("routing_slot_filling_verifier", router_model, "GROQ_API_KEY", bool(os.getenv("GROQ_API_KEY"))),
        ModelRoute("reasoning_final_answer", reasoning_model, "OPENROUTER_API_KEY", bool(os.getenv("OPENROUTER_API_KEY"))),
        ModelRoute("embeddings", embedding_model, "local", True),
    ]
    if os.getenv("OPENROUTER_API_KEY"):
        primary = "openrouter"
    elif os.getenv("GROQ_API_KEY"):
        primary = "groq"
    else:
        primary = "deterministic_local_fallback"
    return GatewayStatus(
        routes=routes,
        primary_provider=primary,
        langfuse_configured=bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")),
        mem0_configured=bool(os.getenv("MEM0_API_KEY")),
    )


def synthesize_text(prompt: str, fallback: str, *, purpose: str = "reasoning_final_answer") -> str:
    """Use LiteLLM when configured, otherwise return deterministic fallback.

    The harness stays runnable for reviewers without provider keys, but this is the live model
    boundary when `OPENROUTER_API_KEY` or `GROQ_API_KEY` is configured.
    """

    status = gateway_status()
    route = next((item for item in status.routes if item.purpose == purpose and item.configured), None)
    fallback_routes = [
        item
        for item in status.routes
        if item.configured and item.purpose != "embeddings" and (not route or item.model != route.model)
    ]
    candidate_routes = ([route] if route else []) + fallback_routes
    if not candidate_routes:
        return fallback

    for candidate in candidate_routes:
        try:
            import litellm

            response = litellm.completion(
                model=candidate.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an HR operations assistant. Use only provided evidence.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=220,
            )
            return response["choices"][0]["message"]["content"]
        except Exception:
            continue
    return fallback
