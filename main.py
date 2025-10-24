from __future__ import annotations

from datetime import datetime, timedelta

from ai_engine import Activity, FreeSlot, Priority, CompletionStatus, AILearningSystem


def demo():
    now = datetime.utcnow()

    # Sample activities
    activities = [
        Activity(
            id="A1",
            title="Essay draft on Renaissance",
            description="Write 1200-word essay draft and literature review",
            due_at=now + timedelta(hours=36),
            priority=Priority.HIGH,
            estimated_hours=4.0,
        ),
        Activity(
            id="A2",
            title="Math problem set 5",
            description="Complete problem set with 10 exercises on integrals",
            due_at=now + timedelta(hours=60),
            priority=Priority.MEDIUM,
            estimated_hours=3.0,
        ),
        Activity(
            id="A3",
            title="Chem Lab report",
            description="Lab analysis and report write-up",
            due_at=now + timedelta(hours=20),
            priority=Priority.HIGH,
            estimated_hours=2.0,
        ),
        Activity(
            id="A4",
            title="History reading",
            description="Read chapters 3-5 and take notes",
            due_at=now + timedelta(hours=72),
            priority=Priority.LOW,
            estimated_hours=2.5,
        ),
    ]

    # Example free slots (pulled from calendar elsewhere)
    free_slots = [
        FreeSlot(start=now + timedelta(hours=2), end=now + timedelta(hours=4)),
        FreeSlot(start=now + timedelta(hours=8), end=now + timedelta(hours=11)),
        FreeSlot(start=now + timedelta(hours=26), end=now + timedelta(hours=28)),
    ]

    engine = AILearningSystem()

    print("Suggested ordering:")
    for a in engine.suggest_ordering(activities, now=now):
        print(f"- {a.title} (due in {(a.due_at - now).total_seconds() / 3600:.1f}h)")

    print("\nSchedule recommendations:")
    schedule = engine.recommend_schedule(activities, free_slots, now=now)
    for act, slot, hours, prob in schedule:
        print(
            f"- {act.title}: assign {hours:.2f}h "
            f"@ {slot.start.isoformat()}–{slot.end.isoformat()} "
            f"(completion prob ~{prob:.2f})"
        )

    # Simulate recording an outcome to update learning
    finished_act = activities[2]  # Chem Lab report
    outcome = engine.record_outcome(
        finished_act,
        completed=True,
        started_at=now + timedelta(hours=8),
        finished_at=now + timedelta(hours=10),
        scheduled_slot=(free_slots[1].start, free_slots[1].end),
        now=now,
    )

    print("\nRecorded outcome:")
    print(f"Completed: {outcome.completed}, Category: {outcome.features.category}")
    print("Stats updated. Future recommendations will adapt.")


if __name__ == "__main__":
    demo()