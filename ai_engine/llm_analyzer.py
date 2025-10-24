from __future__ import annotations

"""
Optional LLM-powered analyzer for richer tags from descriptions.

Usage:
- Set OPENAI_API_KEY and LLM_MODEL env vars
- Install `openai` python package: pip install openai
- Fallbacks gracefully if not available
"""

import os
from typing import Dict, List

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")  # configurable


def analyze_description_with_llm(description: str, api_key: Optional[str] = None, model: Optional[str] = None) -> Dict[str, List[str]]:
    try:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {"tags": [], "risk_flags": []}
        use_model = model or os.getenv("LLM_MODEL", LLM_MODEL)

        prompt = (
            "You are a study-planning assistant. Extract concise tags and risk flags from this academic task "
            "description. Return JSON with keys 'tags' and 'risk_flags'. "
            "Tags: 1-2 words. Risk flags can include: high complexity, unclear scope, group work, "
            "external dependencies, long reading.\n\n"
            f"Description:\n{description}"
        )

        # Prefer new SDK if available
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=use_model,
                messages=[
                    {"role": "system", "content": "You produce short JSON outputs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            content = resp.choices[0].message.content
        except Exception:
            import openai  # type: ignore
            openai.api_key = api_key
            resp = openai.ChatCompletion.create(
                model=use_model,
                messages=[
                    {"role": "system", "content": "You produce short JSON outputs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            content = resp["choices"][0]["message"]["content"]

        import json
        try:
            data = json.loads(content)
            tags = data.get("tags", []) or []
            risk_flags = data.get("risk_flags", []) or []
        except Exception:
            tags, risk_flags = [], []

        return {"tags": tags, "risk_flags": risk_flags}
    except Exception:
        return {"tags": [], "risk_flags": []}