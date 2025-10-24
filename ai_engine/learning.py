from __future__ import annotations

from typing import List, Optional, Tuple, Dict
from datetime import datetime, timedelta

from .models import (
    Activity,
    ActivityFeatures,
    OutcomeRecord,
    StudentStats,
    FreeSlot,
    bucketize_time_to_due,
    bucketize_effort,
)
from .feature_extraction import extract_features
from .persistence import LocalStore


def _hour(dt: Optional[datetime]) -> Optional[int]:
    return dt.hour if dt else None


def _dow(dt: Optional[datetime]) -> Optional[int]:
    return dt.weekday() if dt else None


class AILearningSystem:
    def __init__(self, store: Optional[LocalStore] = None):
        self.store = store or LocalStore()
        self.stats: StudentStats = self.store.load_stats()

    def _update_stats(self, outcome: OutcomeRecord) -> None:
        s = self.stats
        s.total_records += 1
        s.total_completed += (1 if outcome.completed else 0)
        s.recalc_base()

        # Category
        s.update_rate(s.category_counts, outcome.features.category, outcome.completed)

        # Hour of day (from scheduled slot or finished time fallback)
        ref_time = None
        if outcome.scheduled_slot:
            ref_time = outcome.scheduled_slot[0]
        elif outcome.finished_at:
            ref_time = outcome.finished_at
        elif outcome.started_at:
            ref_time = outcome.started_at
        h = _hour(ref_time)
        if h is not None:
            s.update_rate(s.hour_success, h, outcome.completed)

        # Day of week
        d = _dow(ref_time)
        if d is not None:
            s.update_rate(s.dow_success, d, outcome.completed)

        # Urgency bucket
        s.update_rate(
            s.urgency_success,
            bucketize_time_to_due(outcome.features.time_to_due_hours),
            outcome.completed,
        )

        # Priority
        s.update_rate(s.priority_success, outcome.features.priority_level, outcome.completed)

        # Effort bucket
        s.update_rate(s.effort_success, bucketize_effort(outcome.features.estimated_hours), outcome.completed)

    def record_outcome(
        self,
        activity: Activity,
        completed: bool,
        started_at: Optional[datetime],
        finished_at: Optional[datetime],
        scheduled_slot: Optional[Tuple[datetime, datetime]],
        now: Optional[datetime] = None,
    ) -> OutcomeRecord:
        now = now or datetime.utcnow()
        feats = extract_features(activity, now)
        outcome = OutcomeRecord(
            activity_id=activity.id,
            completed=completed,
            started_at=started_at,
            finished_at=finished_at,
            scheduled_slot=scheduled_slot,
            features=feats,
        )
        self._update_stats(outcome)
        self.store.save_stats(self.stats)
        return outcome

    def estimate_completion_probability(
        self,
        activity: Activity,
        slot: Optional[FreeSlot],
        now: Optional[datetime] = None,
    ) -> float:
        """
        Heuristic probability based on learned stats:
        - start from global base rate
        - multiply with category, hour, day-of-week, urgency, priority, and effort adjustments
        - clamp to [0.05, 0.98]
        """
        now = now or datetime.utcnow()
        feats = extract_features(activity, now)
        s = self.stats

        prob = max(0.05, min(0.98, s.base_completion_rate or 0.5))

        # Category
        prob *= 0.8 + 0.4 * s.safe_rate(s.category_counts, feats.category, default=0.5)

        # Hour (if known)
        if slot:
            prob *= 0.8 + 0.4 * s.safe_rate(s.hour_success, slot.start.hour, default=0.5)

            # Day-of-week
            prob *= 0.85 + 0.3 * s.safe_rate(s.dow_success, slot.start.weekday(), default=0.5)

        # Urgency
        prob *= 0.8 + 0.5 * s.safe_rate(s.urgency_success, bucketize_time_to_due(feats.time_to_due_hours), default=0.5)

        # Priority
        prob *= 0.85 + 0.3 * s.safe_rate(s.priority_success, feats.priority_level, default=0.5)

        # Effort
        prob *= 0.85 + 0.3 * s.safe_rate(s.effort_success, bucketize_effort(feats.estimated_hours), default=0.5)

        # Short tasks near deadline get a small extra boost
        if feats.estimated_hours <= 1 and feats.time_to_due_hours <= 24:
            prob *= 1.05

        return float(max(0.05, min(0.98, prob)))

    def score_for_ordering(self, activity: Activity, now: Optional[datetime] = None) -> float:
        """
        Higher score means schedule earlier.
        Combine urgency, priority, predicted difficulty, and completion probability.
        """
        now = now or datetime.utcnow()
        f = extract_features(activity, now)

        # Base urgency: inverse of time-to-due
        urgency = 1.0 / max(6.0, f.time_to_due_hours)  # dampen

        # Priority weight
        priority_w = {1: 0.9, 2: 1.0, 3: 1.15}[f.priority_level]

        # Effort penalty
        effort_penalty = {">6h": 0.85, "3-6h": 0.92, "1-3h": 0.98, "<=1h": 1.05}[bucketize_effort(f.estimated_hours)]

        # Completion probability without slot context
        p = self.estimate_completion_probability(activity, slot=None, now=now)

        # Final score: urgency * priority * completion-prob * effort adjustment
        score = urgency * priority_w * p * effort_penalty

        # If due within 24h, strong boost
        if f.time_to_due_hours <= 24:
            score *= 1.3
        return score

    def suggest_ordering(self, activities: List[Activity], now: Optional[datetime] = None) -> List[Activity]:
        scored = [(self.score_for_ordering(a, now=now), a) for a in activities]
        # Higher score first
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored]

    def recommend_schedule(
        self,
        activities: List[Activity],
        free_slots: List[FreeSlot],
        now: Optional[datetime] = None,
    ) -> List[Tuple[Activity, FreeSlot, float, float]]:
        """
        Greedy allocation of activities into free slots.
        Returns list of tuples: (activity, slot, assigned_hours, completion_probability)

        Strategy:
        - Sort activities by suggest_ordering
        - For each slot, try to assign top remaining activity needing time
        - Split activities across multiple slots if needed
        - Use predicted completion probability to inform slot choice preference
        """
        now = now or datetime.utcnow()
        ordered = self.suggest_ordering(activities, now=now)

        # Remaining effort per activity
        remaining = {a.id: max(0.25, float(a.estimated_hours)) for a in ordered}
        assignments: List[Tuple[Activity, FreeSlot, float, float]] = []

        # Sort slots by predicted productivity (historical hour + dow success)
        slot_scores: List[Tuple[float, FreeSlot]] = []
        for slot in free_slots:
            # Use base stats to score slot itself
            s = self.stats
            hour_rate = s.safe_rate(s.hour_success, slot.start.hour, default=0.5)
            dow_rate = s.safe_rate(s.dow_success, slot.start.weekday(), default=0.5)
            slot_score = 0.5 * hour_rate + 0.5 * dow_rate
            slot_scores.append((slot_score, slot))
        slot_scores.sort(key=lambda x: x[0], reverse=True)

        for _, slot in slot_scores:
            capacity = slot.duration_hours
            if capacity <= 0:
                continue

            # Try to assign best activity for this slot by completion probability
            best_candidates: List[Tuple[float, Activity]] = []
            for a in ordered:
                if remaining[a.id] <= 0.01:
                    continue
                p = self.estimate_completion_probability(a, slot, now=now)
                # Combine with ordering score so urgent tasks are favored
                order_score = self.score_for_ordering(a, now=now)
                combined = 0.6 * p + 0.4 * order_score
                best_candidates.append((combined, a))

            if not best_candidates:
                break

            # Choose highest combined candidate
            best_candidates.sort(key=lambda x: x[0], reverse=True)
            chosen = best_candidates[0][1]

            assign_hours = min(remaining[chosen.id], capacity)
            remaining[chosen.id] -= assign_hours
            capacity -= assign_hours

            p = self.estimate_completion_probability(chosen, slot, now=now)
            assignments.append((chosen, slot, assign_hours, p))

            # If capacity left, continue assigning more tasks greedily
            if capacity > 0.25:
                # Assign next best candidates while capacity remains
                for _, a in best_candidates[1:]:
                    if capacity <= 0.25:
                        break
                    if remaining[a.id] <= 0.01:
                        continue
                    assign_hours2 = min(remaining[a.id], capacity)
                    remaining[a.id] -= assign_hours2
                    capacity -= assign_hours2
                    p2 = self.estimate_completion_probability(a, slot, now=now)
                    assignments.append((a, slot, assign_hours2, p2))

        return assignments

    def save(self) -> None:
        self.store.save_stats(self.stats)