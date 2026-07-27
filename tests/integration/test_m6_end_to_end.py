import copy
import json
import csv

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config.loader import load_yaml
from src.config.validation import validate_config
from src.data.datasets import DatasetBundle
from src.federation.server import run_synchronous_experiment
from src.resource_allocation.base import ResourceProblem
from src.resource_allocation.registry import build_resource_strategy
from src.wireless.channel import InstantaneousCSI
from src.wireless.computation import generate_computation_profile
from src.wireless.payload import compute_logit_payload_bits


class _Images(Dataset):
    def __init__(self, targets, seed):
        self.targets = [int(value) for value in targets]
        rng = np.random.default_rng(seed)
        self.images = rng.integers(
            0, 256, size=(len(self.targets), 32, 32, 3), dtype=np.uint8
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return Image.fromarray(self.images[index]), self.targets[index]


def _bundle():
    train_targets = np.repeat(np.arange(2), 20)
    test_targets = np.repeat(np.arange(2), 8)
    return DatasetBundle(
        train=_Images(train_targets, 1),
        test=_Images(test_targets, 2),
        train_targets=train_targets,
        test_targets=test_targets,
        num_classes=2,
        input_shape=(3, 32, 32),
        name="M6_TEST",
    )


def _config(method):
    config = copy.deepcopy(load_yaml("configs/smoke.yaml"))
    config["experiment"]["name"] = f"m6_{method}"
    config["data"].update(
        {
            "num_classes": 2,
            "clients_per_class": 4,
            "clients_per_class_per_domain": [2, 2],
            "classes_per_client_range": [2, 2],
            "min_train_samples_per_client": 4,
            "min_test_samples_per_client": 2,
            "debug_subset": False,
        }
    )
    config["models"].update(
        {
            "architectures": ["small_cnn"],
            "num_architectures": 1,
        }
    )
    config["training"].update(
        {
            "rounds": 1,
            "warmup_rounds": 1,
            "batch_size": 8,
        }
    )
    config["teacher_selection"]["method"] = method
    config["wireless"].update(
        {
            "total_bandwidth_hz": 1.0e9,
            "latency_threshold_s": 10.0,
        }
    )
    config["runtime"]["device"] = "cpu"
    return config


@pytest.mark.parametrize(
    "method",
    [
        "independent_local",
        "random_teacher",
        "average_logits",
        "shared_teacher_per_class",
        "proposed",
    ],
)
def test_all_teacher_methods_complete_m6_state_machine(tmp_path, method):
    config = _config(method)
    validate_config(config)
    run_dir = tmp_path / method
    result = run_synchronous_experiment(
        config,
        run_dir=run_dir,
        dataset_bundle=_bundle(),
    )

    assert len(result.round_records) == 1
    record = result.round_records[0]
    assert np.isfinite(record["xi_proxy_sum"])
    assert record["xi_proxy_sum"] >= 0
    assert record["num_successful"] == 4
    assert len(result.client_records) == 4
    assert np.all(result.final_cache.updated_round.numpy() == 0)

    expected_files = {
        "metrics_round.csv",
        "metrics_client_round.csv",
        "teacher_assignments.npz",
        "resource_decisions.npz",
        "checkpoint_last.pt",
        "partition.json",
        "architecture_mapping.json",
    }
    assert expected_files <= {path.name for path in run_dir.iterdir()}

    teacher = np.load(run_dir / "teacher_assignments.npz")
    resource = np.load(run_dir / "resource_decisions.npz")
    assert teacher["xi_proxy"].shape == (1, 4)
    assert resource["success"].shape == (1, 4)
    assert np.isfinite(teacher["xi_proxy"]).all()
    assert np.isfinite(teacher["teacher_logits"]).all()
    assert np.isfinite(teacher["teacher_weights"]).all()
    assert all(
        np.isfinite(float(value))
        for key, value in record.items()
        if key != "round_idx"
    )


def test_saved_inputs_reconstruct_instantaneous_resource_decision(tmp_path):
    config = _config("proposed")
    run_dir = tmp_path / "reconstruct"
    run_synchronous_experiment(config, run_dir=run_dir, dataset_bundle=_bundle())

    partition = json.loads((run_dir / "partition.json").read_text(encoding="utf-8"))
    architecture_artifact = json.loads(
        (run_dir / "architecture_mapping.json").read_text(encoding="utf-8")
    )
    architectures = [
        architecture_artifact["client_architectures"][str(client_id)]
        for client_id in range(config["data"]["num_clients"])
    ]
    computation = generate_computation_profile(
        architectures,
        config["computation"],
        config["randomness"]["seed_channel"],
    )
    present = np.asarray(partition["class_present"], dtype=bool)
    payload = compute_logit_payload_bits(
        present,
        config["data"]["num_classes"],
        config["distillation"]["quantization_bits"],
        config["distillation"]["protocol_overhead_bits"],
    )
    teacher = np.load(run_dir / "teacher_assignments.npz")
    resource = np.load(run_dir / "resource_decisions.npz")
    problem = ResourceProblem(
        num_samples=np.asarray(partition["train_class_counts"]).sum(axis=1),
        cycles_per_sample=computation.cycles_per_sample,
        cpu_frequency_hz=computation.cpu_frequency_hz,
        logit_payload_bits=payload,
        utility=teacher["xi_proxy"][0],
        candidate_mask=np.ones(config["data"]["num_clients"], dtype=bool),
        local_epochs=config["training"]["local_epochs"],
        total_bandwidth_hz=config["wireless"]["total_bandwidth_hz"],
        latency_threshold_s=config["wireless"]["latency_threshold_s"],
        normalized_transmit_power=config["wireless"]["normalized_transmit_power"],
        normalized_noise_variance=config["wireless"]["normalized_noise_variance"],
        downlink_latency_s=config["wireless"]["downlink_latency_s"],
    )
    csi = InstantaneousCSI(
        resource["average_channel_gain"][0], resource["channel_gain"][0]
    )
    reconstructed = build_resource_strategy(config).allocate(problem, csi, 0)
    np.testing.assert_allclose(
        reconstructed.bandwidth_ratio, resource["bandwidth_ratio"][0]
    )
    np.testing.assert_array_equal(reconstructed.scheduled, resource["scheduled"][0])


def _load_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_resume_matches_uninterrupted_training_exactly(tmp_path):
    full_config = _config("proposed")
    full_config["training"]["rounds"] = 2
    full_dir = tmp_path / "full"
    run_synchronous_experiment(
        full_config, run_dir=full_dir, dataset_bundle=_bundle()
    )

    resumed_dir = tmp_path / "resumed"
    partial_config = copy.deepcopy(full_config)
    partial_config["training"]["rounds"] = 1
    run_synchronous_experiment(
        partial_config, run_dir=resumed_dir, dataset_bundle=_bundle()
    )
    run_synchronous_experiment(
        full_config,
        run_dir=resumed_dir,
        dataset_bundle=_bundle(),
        resume=True,
    )

    assert _load_csv(full_dir / "metrics_round.csv") == _load_csv(
        resumed_dir / "metrics_round.csv"
    )
    assert _load_csv(full_dir / "metrics_client_round.csv") == _load_csv(
        resumed_dir / "metrics_client_round.csv"
    )
    for filename in ("teacher_assignments.npz", "resource_decisions.npz"):
        full = np.load(full_dir / filename)
        resumed = np.load(resumed_dir / filename)
        assert set(full.files) == set(resumed.files)
        for key in full.files:
            if key == "solver_diagnostics_json":
                full_diagnostics = [json.loads(str(value)) for value in full[key]]
                resumed_diagnostics = [
                    json.loads(str(value)) for value in resumed[key]
                ]
                for diagnostics in full_diagnostics + resumed_diagnostics:
                    diagnostics.pop("elapsed_s", None)
                assert full_diagnostics == resumed_diagnostics
            else:
                np.testing.assert_array_equal(full[key], resumed[key])

    full_checkpoint = torch.load(full_dir / "checkpoint_last.pt", map_location="cpu")
    resumed_checkpoint = torch.load(
        resumed_dir / "checkpoint_last.pt", map_location="cpu"
    )
    assert full_checkpoint["completed_rounds"] == 2
    assert resumed_checkpoint["completed_rounds"] == 2
    for client_id, state in full_checkpoint["client_models"].items():
        for key, tensor in state.items():
            torch.testing.assert_close(
                tensor, resumed_checkpoint["client_models"][client_id][key]
            )


def test_teacher_methods_can_reuse_one_zero_round_warmup_checkpoint(
    tmp_path, monkeypatch
):
    warmup_checkpoint = tmp_path / "warmup" / "checkpoint_last.pt"
    first = _config("proposed")
    run_synchronous_experiment(
        first,
        run_dir=tmp_path / "proposed",
        dataset_bundle=_bundle(),
        warmup_checkpoint=warmup_checkpoint,
    )
    assert warmup_checkpoint.exists()
    payload = torch.load(warmup_checkpoint, map_location="cpu")
    assert payload["completed_rounds"] == 0
    assert payload["tracker"]["round_records"] == []

    def fail_if_warmup_repeats(*args, **kwargs):
        raise AssertionError("warm-up should have been restored from the snapshot")

    monkeypatch.setattr(
        "src.federation.server._initialize_cache", fail_if_warmup_repeats
    )
    second = _config("independent_local")
    result = run_synchronous_experiment(
        second,
        run_dir=tmp_path / "independent",
        dataset_bundle=_bundle(),
        warmup_checkpoint=warmup_checkpoint,
    )
    assert len(result.round_records) == 1


def test_statistical_csi_uses_hidden_realization_and_saves_solver_diagnostics(
    tmp_path,
):
    config = _config("proposed")
    config["wireless"]["csi_mode"] = "statistical"
    config["resource_allocation"]["method"] = "proposed_statistical"
    validate_config(config)
    run_dir = tmp_path / "proposed_statistical"

    result = run_synchronous_experiment(
        config,
        run_dir=run_dir,
        dataset_bundle=_bundle(),
    )

    assert len(result.round_records) == 1
    resource = np.load(run_dir / "resource_decisions.npz")
    assert resource["success_probability"].shape == (1, 4)
    assert np.all((resource["success_probability"] >= 0) & (resource["success_probability"] <= 1))
    assert resource["channel_gain"].shape == (1, 4)
    diagnostics = json.loads(str(resource["solver_diagnostics_json"][0]))
    assert diagnostics["solver"] == "sca_cvxpy_backtracking"
    assert diagnostics["solver_status"] in {
        "converged",
        "stationary",
        "max_iterations",
    }
    assert isinstance(diagnostics["iteration_trace"], list)
