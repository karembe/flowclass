"""Tests of the detector."""

import json

import numpy as np
import pandas as pd
import pytest

from flowclass import config, convert, dataset, detect, fan, label, models
from tests.pcap_writer import EXPECTED_FLOW_COUNT, EXPECTED_PACKET_COUNT
from tests.test_convert import frames_for, write_frames


@pytest.fixture
def small_model(tmp_path):
    """A model that calls every flow with many packets an attack."""
    features = pd.DataFrame(0.0, index=range(40), columns=list(dataset.FEATURE_COLUMNS))
    features["bidirectional_packets"] = np.r_[np.full(20, 2.0), np.full(20, 3.0)]
    labels = np.r_[np.zeros(20), np.ones(20)].astype(int)
    model = models.make_model(models.RANDOM_FOREST, {"max_features": None}).fit(features, labels)
    path = tmp_path / "model.joblib"
    detect.save_model(model, {"model": models.RANDOM_FOREST}, path)
    return path


def test_scan_reports_the_alert(classic_capture, small_model, capsys):
    detect.main(["scan", str(classic_capture), "--model", str(small_model), "--format", "json"])
    output = capsys.readouterr()
    alerts = json.loads(output.out)
    assert [(a["src_ip"], a["dst_port"], a["packets"], a["score"]) for a in alerts] == [("10.0.0.1", 80, 3, 1.0)]
    assert "2 flows, 1 alerts" in output.err


def test_scan_can_write_every_flow(classic_capture, small_model, tmp_path):
    target = tmp_path / "flows.csv"
    options = ["--all", "--format", "csv", "--output", str(target)]
    detect.main(["scan", str(classic_capture), "--model", str(small_model), *options])
    assert len(pd.read_csv(target)) == EXPECTED_FLOW_COUNT


def test_ethernet_gives_the_same_features_as_the_training_format(classic_capture, tmp_path):
    ethernet = tmp_path / "ethernet.pcap"
    write_frames(ethernet, frames_for(convert.LINKTYPE_ETHERNET), convert.LINKTYPE_ETHERNET)
    sizes = [f"bidirectional_{stat}_ps" for stat in ("min", "mean", "max")]
    tables = [detect.capture_flows(path).sort_values("protocol")[sizes] for path in (classic_capture, ethernet)]
    np.testing.assert_array_equal(*tables)


def test_every_packet_is_in_a_flow(pcapng_capture):
    assert detect.capture_flows(pcapng_capture)["bidirectional_packets"].sum() == EXPECTED_PACKET_COUNT


def test_changed_model_is_refused(small_model):
    small_model.write_bytes(small_model.read_bytes() + b"x")
    with pytest.raises(detect.ModelError, match="checksum"):
        detect.load_model(small_model)


def test_model_of_another_library_version_is_refused(small_model):
    card = small_model.with_suffix(".json")
    card.write_text(json.dumps(json.loads(card.read_text()) | {"scikit_learn_version": "0.1"}))
    with pytest.raises(detect.ModelError, match="scikit-learn 0.1"):
        detect.load_model(small_model)


def test_errors_are_short(tmp_path, small_model):
    with pytest.raises(SystemExit, match="flowclass: "):
        detect.main(["scan", str(tmp_path / "absent.pcap"), "--model", str(small_model)])


def test_capture_fan_counts_every_flow():
    flows = pd.DataFrame({
        "src_ip": ["a", "a", "b"], "dst_ip": ["b", "c", "c"], label.FLOW_TIMES[0]: [0, 1000, 2000],
    })
    assert fan.capture_fan(flows)["src_fan_out"].tolist() == [1, 2, 1]
    assert fan.capture_fan(flows)["dst_fan_in"].tolist() == [1, 1, 2]


def test_published_model_matches_the_published_results():
    card = json.loads(config.MODEL_FILE.with_suffix(".json").read_text())
    results = json.loads((config.RESULTS_DIR / "test_results.json").read_text())
    assert card["test_measures"] == results["covered"]["pooled"]["random_forest"]["measures"]
    assert detect.load_model().named_steps["classifier"].n_estimators == 200
