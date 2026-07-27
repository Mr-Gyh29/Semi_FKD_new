import numpy as np
from PIL import Image

from src.data.datasets import load_datasets


class FakeCIFAR10:
    def __init__(self, root, train, transform, download):
        samples_per_class = 100 if train else 20
        self.targets = np.repeat(np.arange(10), samples_per_class).tolist()
        self.image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.image, self.targets[index]


def test_debug_subset_is_stratified_and_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr("torchvision.datasets.CIFAR10", FakeCIFAR10)
    first = load_datasets(
        "CIFAR10",
        tmp_path,
        debug_subset=True,
        debug_train_samples=100,
        debug_test_samples=50,
        seed_data=2026,
    )
    second = load_datasets(
        "CIFAR10",
        tmp_path,
        debug_subset=True,
        debug_train_samples=100,
        debug_test_samples=50,
        seed_data=2026,
    )

    assert len(first.train) == 100
    assert len(first.test) == 50
    np.testing.assert_array_equal(np.bincount(first.train_targets), np.full(10, 10))
    np.testing.assert_array_equal(np.bincount(first.test_targets), np.full(10, 5))
    assert first.train.indices == second.train.indices
    assert first.test.indices == second.test.indices
