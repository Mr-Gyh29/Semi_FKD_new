import json
from pathlib import Path

import numpy as np
import yaml

from src.config.loader import load_yaml
from src.experiments.resource_replay import replay_resource_schedulers


def test_resource_replay_uses_one_shared_trajectory_for_all_methods(tmp_path):
    config = load_yaml("configs/smoke.yaml")
    config["runtime"]["device"] = "cpu"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    num_clients = config["data"]["num_clients"]
    num_classes = config["data"]["num_classes"]
    (run_dir / "architecture_mapping.json").write_text(
        json.dumps(
            {
                "client_architectures": {
                    "0": "small_cnn",
                    "1": "small_cnn",
                    "2": "tiny_cnn",
                    "3": "tiny_cnn",
                }
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "partition.json").write_text(
        json.dumps(
            {
                "class_present": np.ones((num_clients, num_classes), dtype=int).tolist(),
                "train_class_counts": np.full(
                    (num_clients, num_classes), 10, dtype=int
                ).tolist(),
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        run_dir / "teacher_assignments.npz",
        xi_proxy=np.asarray([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]),
    )
    average = np.full((2, num_clients), 0.8)
    channel = np.asarray([[0.3, 0.5, 0.8, 1.0], [1.0, 0.8, 0.5, 0.3]])
    np.savez_compressed(
        run_dir / "resource_decisions.npz",
        average_channel_gain=average,
        channel_gain=channel,
    )

    result = replay_resource_schedulers(
        run_dir,
        config_path,
        [
            "proposed_instantaneous",
            "instantaneous_channel_greedy",
            "instantaneous_equal_bandwidth",
            "instantaneous_random_bandwidth",
        ],
    )
    assert result["num_rounds"] == 2
    assert result["num_clients"] == 4
    assert len(result["methods"]) == 4
    assert set(result["comparison_to_proposed"]) == {
        "instantaneous_channel_greedy",
        "instantaneous_equal_bandwidth",
        "instantaneous_random_bandwidth",
    }
    assert (run_dir / "resource_replay.json").exists()
    replay = np.load(run_dir / "resource_replay.npz")
    assert replay["proposed_instantaneous__scheduled"].shape == (2, 4)
