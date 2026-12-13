from medical_ai.platform.observability.stages import StageObserver


def test_slotted_stage_observer_initializes_and_records_completion(monkeypatch):
    events = []

    class Logger:
        def info(self, event, **fields):
            events.append((event, fields))

    monkeypatch.setattr("medical_ai.platform.observability.stages.get_logger", lambda _: Logger())
    observer = StageObserver("validation")
    started = observer.stage_start()
    observer.stage_success(started, rows=3)
    assert [event for event, _ in events] == ["stage_started", "stage_completed"]
    assert events[1][1]["duration_ms"] >= 0
    assert events[1][1]["rows"] == 3
