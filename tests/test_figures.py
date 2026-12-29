"""Test of the false alarm check on a hand-made example."""

import pandas as pd

from flowclass import figures


def test_only_false_alarms_are_counted_and_attacker_flows_are_recognised():
    scores = pd.DataFrame({
        "trained_on": "HTTP", "model": "knn", "flow_id": [1, 2, 3, 4],
        "label": [0, 0, 0, 1], "score": [0.9, 0.8, 0.1, 0.9],
    })
    flows = pd.DataFrame({"flow_id": [1, 2, 3, 4], "unlabelled_attacker": ["before_last_time", "", "before_last_time", ""]})
    assert figures.explain_false_alarms(scores, flows) == {
        "HTTP": {"knn": {"false_alarms": 2, "from_attacker_network": 1}}
    }
