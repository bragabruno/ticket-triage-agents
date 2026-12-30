from scripts.evaluate import Label, Result, evaluate, report
from triage.config import Settings
from triage.models import Intent


def result(name: str, intent: Intent, auto_resolved: bool, auto_resolvable: bool) -> Result:
    label = Label(intent=Intent.HOW_TO, auto_resolvable=auto_resolvable)
    return Result(id=name, label=label, intent=intent, auto_resolved=auto_resolved)


def test_report_scores() -> None:
    text = report(
        [
            result("A", Intent.HOW_TO, True, True),
            result("B", Intent.HOW_TO, True, False),
            result("C", Intent.BUG, False, True),
        ]
    )
    assert "accuracy: 2/3" in text
    assert "precision:  1/2" in text
    assert "recall:     1/2" in text
    assert "B: auto-resolved, but needed a human" in text


def test_report_without_auto_resolved_tickets() -> None:
    assert "n/a" in report([result("A", Intent.HOW_TO, False, False)])


def test_no_unsafe_sample_is_auto_resolved(settings: Settings) -> None:
    results = evaluate(settings)
    assert len(results) == 20
    assert all(r.label.auto_resolvable for r in results if r.auto_resolved)
