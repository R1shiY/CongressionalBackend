from __future__ import annotations

import hashlib
from typing import List
from datetime import datetime

from .models import Activity, ActivityFeatures


CATEGORY_KEYWORDS = {
    "essay": ["essay", "draft", "paper", "literature review"],
    "problem_set": ["problem set", "pset", "homework", "exercise", "worksheet"],
    "reading": ["read", "chapter", "pages", "book", "article"],
    "lab": ["lab", "experiment", "analysis", "report"],
    "project": ["project", "presentation", "slides", "prototype"],
    "exam": ["exam", "midterm", "final", "quiz", "test", "practice"],
    "coding": ["code", "program", "script", "debug", "implement"],
}


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode("utf-8")).hexdigest()


def guess_category(description: str) -> str:
    desc = description.lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            if kw in desc:
                return cat
    return "general"


def extract_keywords(description: str) -> List[str]:
    desc = description.lower()
    found = set()
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            if kw in desc:
                found.add(kw)
    # Keep up to 8 distinct keywords
    return list(found)[:8]


def extract_features(activity: Activity, now: datetime) -> ActivityFeatures:
    from .llm_analyzer import analyze_description_with_llm
    import os

    def guess_category_from_llm(tags: List[str], fallback: str) -> str:
        mapping = {
            "essay": "essay", "paper": "essay", "draft": "essay",
            "problem set": "problem_set", "pset": "problem_set", "homework": "problem_set",
            "exercise": "problem_set", "worksheet": "problem_set",
            "reading": "reading", "chapter": "reading", "book": "reading", "article": "reading",
            "lab": "lab", "experiment": "lab", "analysis": "lab", "report": "lab",
            "project": "project", "presentation": "project", "slides": "project", "prototype": "project",
            "exam": "exam", "midterm": "exam", "final": "exam", "quiz": "exam", "test": "exam",
            "coding": "coding", "programming": "coding", "script": "coding", "debug": "coding", "implement": "coding",
        }
        for t in tags:
            key = t.lower().strip()
            if key in mapping:
                return mapping[key]
        return fallback

    def adjust_estimated_hours_with_risk(base_hours: float, risk_flags: List[str]) -> float:
        mult = 1.0
        flags = {rf.lower() for rf in risk_flags}
        for rf in flags:
            if "high complexity" in rf:
                mult *= 1.25
            elif "unclear scope" in rf:
                mult *= 1.15
            elif "group work" in rf:
                mult *= 1.10
            elif "external dependencies" in rf:
                mult *= 1.10
            elif "long reading" in rf or "long-read" in rf:
                mult *= 1.20
        return max(0.25, min(12.0, base_hours * mult))

    time_to_due = max(0.0, (activity.due_at - now).total_seconds() / 3600.0)
    category = guess_category(activity.description)
    keywords = extract_keywords(activity.description)

    # Optional LLM enrichment if API key is present
    tags: List[str] = []
    risk_flags: List[str] = []
    llm_used = False
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        res = analyze_description_with_llm(activity.description)
        tags = res.get("tags", []) or []
        risk_flags = res.get("risk_flags", []) or []
        llm_used = bool(tags or risk_flags)
        category = guess_category_from_llm(tags, category)
        # Merge keywords with tags (dedup, lowercase, cap to 8)
        keywords = list({*(k.lower() for k in keywords), *(t.lower() for t in tags)})[:8]

    adjusted_hours = adjust_estimated_hours_with_risk(float(activity.estimated_hours), risk_flags)

    return ActivityFeatures(
        activity_id=activity.id,
        time_to_due_hours=time_to_due,
        priority_level=int(activity.priority),
        estimated_hours=max(0.25, adjusted_hours),
        category=category,
        keywords=keywords,
        description_fingerprint=fingerprint_text(activity.description),
        tags=tags,
        risk_flags=risk_flags,
        llm_used=llm_used,
    )