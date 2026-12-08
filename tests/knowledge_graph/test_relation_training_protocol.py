"""Selection protocol fixtures; these are not medical gold annotations."""

from scripts.train_relation_encoder import select_threshold


def test_relation_threshold_selection_keeps_uncued_pairs_ineligible():
    rows = [{"target": True, "eligible_span": True}, {"target": False, "eligible_span": False}]
    selected, trials = select_threshold(rows, [0.8, 0.99])
    assert selected["tp"] == 1 and selected["fp"] == 0
    assert all(row["fp"] == 0 for row in trials)


def test_relation_experiment_does_not_turn_no_true_positives_into_success():
    selected, _ = select_threshold([{"target": True, "eligible_span": False}], [1.0])
    assert selected["f1"] == 0 and selected["recall"] == 0
