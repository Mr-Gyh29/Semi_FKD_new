import copy
import json
from pathlib import Path

import torch
import yaml

from src.config.loader import load_yaml
from src.experiments.checkpoint_seed import seed_sweep_checkpoints


def test_seed_longer_sweep_from_compatible_checkpoint(tmp_path):
    source_config = load_yaml("configs/default.yaml")
    source_config["experiment"]["seeds"] = [2026]
    source_config["training"]["rounds"] = 5
    target_config = copy.deepcopy(source_config)
    target_config["training"]["rounds"] = 20
    source_config_path = tmp_path / "source.yaml"
    target_config_path = tmp_path / "target.yaml"
    source_config_path.write_text(yaml.safe_dump(source_config), encoding="utf-8")
    target_config_path.write_text(yaml.safe_dump(target_config), encoding="utf-8")

    source_run = tmp_path / "source_run"
    target_run = tmp_path / "target_run"
    source_run.mkdir()
    torch.save({"completed_rounds": 5}, source_run / "checkpoint_last.pt")
    common = {
        "method_id": "proposed_teacher",
        "case_id": "default",
        "seed": 2026,
    }
    source_manifest = tmp_path / "source_manifest.json"
    target_manifest = tmp_path / "target_manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        **common,
                        "config_path": str(source_config_path),
                        "expected_run_dir": str(source_run),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    target_manifest.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        **common,
                        "config_path": str(target_config_path),
                        "expected_run_dir": str(target_run),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = seed_sweep_checkpoints(source_manifest, target_manifest)
    assert result["jobs"][0]["status"] == "seeded"
    assert (target_run / "checkpoint_last.pt").exists()
    repeated = seed_sweep_checkpoints(source_manifest, target_manifest)
    assert repeated["jobs"][0]["status"] == "already_seeded"
