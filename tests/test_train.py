from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
import torch
import torch.distributed as dist
from torch import nn

from unit_hifigan.data import AudioItem
from unit_hifigan.model import UnitDiscriminator, UnitVocoder
from unit_hifigan.train import TrainConfig, validate


@pytest.fixture
def manifests(tmp_path: Path) -> tuple[Path, Path]:
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.touch()
    val.touch()
    return train, val


def test_train_config(tmp_path: Path, manifests: tuple[Path, Path]) -> None:
    train, val = manifests
    cfg = TrainConfig(str(tmp_path), str(train), str(val), n_units=100)
    assert cfg.n_units == 100
    assert cfg.segment_size % cfg.units_hop_size == 0


def test_train_config_betas_from_json(tmp_path: Path, manifests: tuple[Path, Path]) -> None:
    train, val = manifests
    cfg = TrainConfig(str(tmp_path), str(train), str(val), n_units=100, betas=[0.5, 0.9])  # ty: ignore[invalid-argument-type]
    assert cfg.betas == (0.5, 0.9)  # A JSON config provides a list, AdamW expects a tuple


def test_train_config_validation(tmp_path: Path, manifests: tuple[Path, Path]) -> None:
    train, val = manifests
    with pytest.raises(ValueError, match="Invalid dtype"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, dtype="float64")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="n_units must be positive"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=0)
    with pytest.raises(FileNotFoundError, match="Train manifest not found"):
        TrainConfig(str(tmp_path), str(tmp_path / "missing.jsonl"), str(val), n_units=100)
    with pytest.raises(FileNotFoundError, match="Validation manifest not found"):
        TrainConfig(str(tmp_path), str(train), str(tmp_path / "missing.jsonl"), n_units=100)
    with pytest.raises(ValueError, match="batch_size, val_interval must be positive"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, batch_size=0, val_interval=-1)
    with pytest.raises(ValueError, match="multiple of units_hop_size"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, segment_size=1000)
    with pytest.raises(ValueError, match="betas"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, betas=(0.8, 1.0))
    with pytest.raises(ValueError, match="gamma"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, gamma=0.0)
    with pytest.raises(ValueError, match="num_workers"):
        TrainConfig(str(tmp_path), str(train), str(val), n_units=100, num_workers=-1)


@pytest.fixture
def process_group(tmp_path: Path) -> Iterator[None]:
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.mark.usefixtures("process_group")
def test_validate_full_files_eager() -> None:
    torch._dynamo.reset()  # ruff: ignore[private-member-access]
    vocoder, discriminator = UnitVocoder(10), UnitDiscriminator()
    compiled_vocoder = cast("nn.Module", torch.compile(vocoder, fullgraph=True, dynamic=False))
    compiled_discriminator = cast("nn.Module", torch.compile(discriminator, dynamic=False))
    batches = [  # Full files: one length per batch
        AudioItem(torch.randint(0, 10, (1, n)), torch.rand(1, 1, n * 320) * 2 - 1, None, None, None) for n in (3, 5, 4)
    ]
    frame_counts = torch._dynamo.utils.counters["frames"].copy()  # ruff: ignore[private-member-access]
    val = validate(
        compiled_vocoder,
        compiled_discriminator,
        batches,
        torch.device("cpu"),
        torch.float32,
        with_autocast=False,
        eager=True,
    )
    # Nothing was compiled
    assert torch._dynamo.utils.counters["frames"] == frame_counts  # ruff: ignore[private-member-access]
    assert set(val) == {"val/loss_mel", "val/loss_g", "val/loss_d"}
    assert all(torch.isfinite(torch.tensor(value)) for value in val.values())
    assert vocoder.training  # Back in training mode
    assert discriminator.training
    # Same averages as computing the losses batch by batch
    expected = [
        validate(vocoder, discriminator, [batch], torch.device("cpu"), torch.float32, with_autocast=False)
        for batch in batches
    ]
    for key, value in val.items():
        assert value == pytest.approx(sum(e[key] for e in expected) / len(expected), rel=1e-4)
