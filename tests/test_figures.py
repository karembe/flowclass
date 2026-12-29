"""Test of the error study on a hand-made example."""

import pandas as pd

from flowclass import figures


def test_errors_are_separated_by_type_of_machine():
    scores = pd.DataFrame({
        "trained_on": "HTTP", "model": "knn", "flow_id": [1, 2, 3, 4],
        "label": [0, 0, 0, 1], "score": [0.8, 0.7, 0.1, 0.9],
    })
    flows = pd.DataFrame({"flow_id": [1, 2, 3, 4], "unlabelled_attacker": ["before_last_time", "", "", ""]})
    assert figures.explain_errors(scores, flows)["HTTP"]["knn"] == {
        "normal_machine_flows": 2,
        "normal_machine_false_alarms": 1,
        "unlisted_attacker_flows": 1,
        "unlisted_attacker_false_alarms": 1,
        "attacker_roc_auc": 1.0,
    }
