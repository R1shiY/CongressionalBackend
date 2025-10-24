from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta


class Priority(int, Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class CompletionStatus(str, Enum):
    NOT_FINISHED = "not_finished"
    FINISHED = "finished"


@dataclass
class Activity:
    id: str
    title: str
    description: str
    due_at: datetime
    priority: Priority
    estimated_hours: float
    status: CompletionStatus = CompletionStatus.NOT_FINISHED
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class FreeSlot:
    start: datetime
    end: datetime

    @property
    def duration_hours(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds() / 3600.0)


@dataclass
class ActivityFeatures:
    activity_id: str
    time_to_due_hours: float
    priority_level: int
    estimated_hours: float
    category: str
    keywords: List[str]
    description_fingerprint: str  # Privacy-preserving hash of description
    tags: List[str] = field(default_factory=list)
    risk_flags: List[str] = field(default_factory=list)
    llm_used: bool = False


@dataclass
class OutcomeRecord:
    activity_id: str
    completed: bool
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
    scheduled_slot: Optional[Tuple[datetime, datetime]]
    features: ActivityFeatures


@dataclass
class StudentStats:
    # Global
    base_completion_rate: float = 0.5
    total_records: int = 0
    total_completed: int = 0

    # Category-level completion rates: category -> (completed, total)
    category_counts: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    # Time-of-day success, hour -> (completed, total)
    hour_success: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    # Day-of-week success, dow (0=Mon) -> (completed, total)
    dow_success: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    # Urgency vs completion (bucketed time_to_due), bucket -> (completed, total)
    urgency_success: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    # Priority success, level -> (completed, total)
    priority_success: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    # Estimated-hours adjustment: bucket -> (completed, total)
    effort_success: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    def update_rate(self, key_map: Dict, key, completed: bool):
        c, t = key_map.get(key, (0, 0))
        key_map[key] = (c + (1 if completed else 0), t + 1)

    def safe_rate(self, key_map: Dict, key, default: float = 0.5) -> float:
        c, t = key_map.get(key, (0, 0))
        if t == 0:
            return default
        return c / t

    def recalc_base(self):
        if self.total_records > 0:
            self.base_completion_rate = self.total_completed / self.total_records
        else:
            self.base_completion_rate = 0.5


def bucketize_time_to_due(hours: float) -> str:
    if hours <= 24:
        return "<=1d"
    elif hours <= 72:
        return "1-3d"
    elif hours <= 168:
        return "3-7d"
    elif hours <= 336:
        return "7-14d"
    else:
        return ">14d"


def bucketize_effort(estimated_hours: float) -> str:
    if estimated_hours <= 1:
        return "<=1h"
    elif estimated_hours <= 3:
        return "1-3h"
    elif estimated_hours <= 6:
        return "3-6h"
    else:
        return ">6h"