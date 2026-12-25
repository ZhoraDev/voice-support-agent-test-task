import pytest

from eval.answers import report
from eval.judge import confidence_interval, parse_verdict


@pytest.mark.parametrize(
    ("reply", "label", "reason"),
    [
        ("GOOD - matches the article", "GOOD", "matches the article"),
        ("**MISLEADING**: wrong product", "MISLEADING", "wrong product"),
        ("ABSTAINED", "ABSTAINED", ""),
    ],
)
def test_verdict_is_read_from_the_first_word(reply, label, reason):
    verdict = parse_verdict(reply)

    assert (verdict.label, verdict.reason) == (label, reason)


def test_reply_without_a_verdict_is_not_counted_silently():
    with pytest.raises(ValueError, match="no verdict"):
        parse_verdict("The answer looks fine to me.")


def test_interval_is_wide_for_few_questions():
    assert confidence_interval(83, 100) == pytest.approx((0.745, 0.891), abs=0.001)
    assert confidence_interval(4, 4) == pytest.approx((0.510, 1.0), abs=0.001)


def test_honest_refusal_counts_only_where_there_is_no_answer():
    rows = [{"kind": kind, "verdict": "ABSTAINED"} for kind in ("human", "unanswerable")]

    human, unanswerable = report(rows).splitlines()[1:]

    assert " 0%" in human
    assert "100%" in unanswerable
