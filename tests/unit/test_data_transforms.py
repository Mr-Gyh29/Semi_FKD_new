import numpy as np
import torch
from PIL import Image

from src.data.datasets import IndexedTransformDataset, build_client_dataset
from src.data.transforms import build_cifar_client_transform


DOMAIN_SPECS = [
    {"name": "clean"},
    {
        "name": "low_contrast_gaussian_noise",
        "contrast": 0.65,
        "noise_std": 0.08,
    },
]


class ToyDataset:
    def __init__(self):
        self.images = [Image.fromarray(np.full((32, 32, 3), value, dtype=np.uint8)) for value in (32, 96, 160)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], index


def test_client_transform_returns_normalized_tensor():
    transform = build_cifar_client_transform(0, DOMAIN_SPECS, train=False)
    output = transform(ToyDataset()[0][0])
    assert output.shape == (3, 32, 32)
    assert output.dtype == torch.float32


def test_shifted_domain_changes_input_distribution():
    clean = build_cifar_client_transform(0, DOMAIN_SPECS, train=False)
    shifted = build_cifar_client_transform(1, DOMAIN_SPECS, train=False)
    image = ToyDataset()[1][0]
    torch.manual_seed(2026)
    clean_output = clean(image)
    torch.manual_seed(2026)
    shifted_output = shifted(image)
    assert not torch.allclose(clean_output, shifted_output)


def test_indexed_dataset_preserves_source_indices_and_applies_transform():
    dataset = IndexedTransformDataset(
        ToyDataset(),
        indices=[2, 0],
        transform=build_cifar_client_transform(0, DOMAIN_SPECS, train=False),
    )
    image, target = dataset[0]
    assert len(dataset) == 2
    assert image.shape == (3, 32, 32)
    assert target == 2


def test_client_test_transform_is_stable_across_repeated_evaluation():
    dataset = build_client_dataset(
        ToyDataset(),
        indices=[1],
        domain_group=1,
        domain_specs=DOMAIN_SPECS,
        train=False,
        seed_data=2026,
    )
    first, _ = dataset[0]
    second, _ = dataset[0]
    torch.testing.assert_allclose(first, second)
