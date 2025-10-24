from __future__ import annotations

import json
import os
from typing import Any, Dict
from dataclasses import asdict
from datetime import datetime

from .models import StudentStats


class LocalStore:
    def __init__(self, path: str = "ai_data.json"):
        # Store only derived features and stats (no raw descriptions)
        self.path = path

    def load_stats(self) -> StudentStats:
        if not os.path.exists(self.path):
            return StudentStats()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            stats = StudentStats(
                base_completion_rate=data.get("base_completion_rate", 0.5),
                total_records=data.get("total_records", 0),
                total_completed=data.get("total_completed", 0),
                category_counts={k: tuple(v) for k, v in data.get("category_counts", {}).items()},
                hour_success={int(k): tuple(v) for k, v in data.get("hour_success", {}).items()},
                dow_success={int(k): tuple(v) for k, v in data.get("dow_success", {}).items()},
                urgency_success={k: tuple(v) for k, v in data.get("urgency_success", {}).items()},
                priority_success={int(k): tuple(v) for k, v in data.get("priority_success", {}).items()},
                effort_success={k: tuple(v) for k, v in data.get("effort_success", {}).items()},
            )
            return stats
        except Exception:
            # Corrupted file fallback
            return StudentStats()

    def save_stats(self, stats: StudentStats) -> None:
        data = {
            "base_completion_rate": stats.base_completion_rate,
            "total_records": stats.total_records,
            "total_completed": stats.total_completed,
            "category_counts": {k: list(v) for k, v in stats.category_counts.items()},
            "hour_success": {str(k): list(v) for k, v in stats.hour_success.items()},
            "dow_success": {str(k): list(v) for k, v in stats.dow_success.items()},
            "urgency_success": {k: list(v) for k, v in stats.urgency_success.items()},
            "priority_success": {str(k): list(v) for k, v in stats.priority_success.items()},
            "effort_success": {k: list(v) for k, v in stats.effort_success.items()},
            "last_saved_at": datetime.utcnow().isoformat(),
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)