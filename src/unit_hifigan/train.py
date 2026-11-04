import json
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import ExponentialLR
from tqdm import tqdm

from unit_hifigan.data import AudioItem, build_dataloader
from unit_hifigan.loss import discriminator_loss, generator_loss
from unit_hifigan.model import UnitDiscriminator, UnitVocoder
from unit_hifigan.utils import (
    AverageMeters,
    MetricsLogger,
    init_distributed,
    latest_checkpoint,
    match_correct_dtype,
    set_pytorch_flags,
    set_seed,
    torch_profiler,
)


@dataclass(frozen=True)
class TrainConfig:
    workdir: str
    train_manifest: str
    val_manifest: str
    n_units: int
    max_steps: int = 500_000
    max_epochs: int = 2_000
    seed: int = 1234
    lr: float = 2e-4
    betas: tuple[float, float] = (0.8, 0.99)
    gamma: float = 0.999
    batch_size: int = 64
    segment_size: int = 8_960
    units_hop_size: int = 320  # Downsampling ratio of the encoder; SAMPLE_RATE / units frequency
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    log_interval: int = 100
    val_interval: int = 5_000
    num_workers: int | None = None
    val_full_files: bool = False  # Validate on full files (batch size 1, eager) instead of compiled segments

    def __post_init__(self) -> None:
        object.__setattr__(self, "betas", tuple(self.betas))  # A JSON config provides a list
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Invalid dtype: {self.dtype}")
        if not Path(self.train_manifest).is_file():
            raise FileNotFoundError(f"Train manifest not found: {self.train_manifest}")
        if not Path(self.val_manifest).is_file():
            raise FileNotFoundError(f"Validation manifest not found: {self.val_manifest}")
        positive = {
            "n_units": self.n_units,
            "max_steps": self.max_steps,
            "max_epochs": self.max_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "segment_size": self.segment_size,
            "units_hop_size": self.units_hop_size,
            "log_interval": self.log_interval,
            "val_interval": self.val_interval,
        }
        if non_positive := [name for name, value in positive.items() if value <= 0]:
            raise ValueError(f"{', '.join(non_positive)} must be positive")
        if self.segment_size % self.units_hop_size != 0:
            raise ValueError("segment_size must be a multiple of units_hop_size")
        if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
            raise ValueError("betas must be two values in [0, 1)")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if self.num_workers is not None and self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")


@torch.no_grad()
def validate(  # ruff: ignore[too-many-arguments]
    vocoder: nn.Module,
    discriminator: nn.Module,
    loader: Iterable[AudioItem],
    device: torch.device,
    dtype: torch.dtype,
    *,
    with_autocast: bool,
    eager: bool = False,
) -> dict[str, float]:
    """Average validation losses over all batches of all ranks.

    Pass the models without their DDP wrapper: no gradient is synchronized here. With `eager`, every compiled
    model and loss runs in eager mode, so that variable lengths do not trigger recompilations.
    """
    vocoder.eval()
    discriminator.eval()
    totals = torch.zeros(4, device=device)  # Sums of mel loss, generator loss, discriminator loss, and batch count
    with torch.compiler.set_stance("force_eager" if eager else "default"):
        for batch in loader:
            batch = batch.to(device)  # ruff: ignore[redefined-loop-name]
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=with_autocast):
                real = discriminator(batch.audio)
                generated = discriminator(vocoder(batch.units, speaker=batch.speaker, style=batch.style, f0=batch.f0))
                loss_g, losses_g = generator_loss(real, generated)
                loss_d = discriminator_loss(real, generated)[0]
            totals += torch.stack([losses_g["mel"], loss_g, loss_d, totals.new_ones(())])
    vocoder.train()
    discriminator.train()
    dist.all_reduce(totals)
    loss_mel, loss_g, loss_d = (totals[:3] / totals[3].clamp(min=1)).tolist()
    return {"val/loss_mel": loss_mel, "val/loss_g": loss_g, "val/loss_d": loss_d}


def train(cfg: TrainConfig) -> None:  # ruff: ignore[too-many-locals, too-many-statements]
    with ExitStack() as stack:  # ruff: ignore[too-many-nested-blocks]
        # Setup training and utilities
        workdir = Path(cfg.workdir)
        set_seed(cfg.seed)
        set_pytorch_flags()
        device = init_distributed()
        stack.callback(dist.destroy_process_group)
        dtype = match_correct_dtype(cfg.dtype, device)
        global_rank = dist.get_rank()
        is_main, with_autocast = global_rank == 0, dtype != torch.float32
        workdir.mkdir(parents=True, exist_ok=True)
        if is_main:
            (workdir / "config.json").write_text(json.dumps(asdict(cfg), indent=4))
        logger = stack.enter_context(MetricsLogger(workdir / f"metrics-{global_rank}.jsonl"))
        profiler = stack.enter_context(torch_profiler(workdir / f"profiler-{global_rank}.html"))
        meters = AverageMeters()

        # Dataloaders, models, and optimizers
        loader = build_dataloader(
            cfg.train_manifest,
            cfg.batch_size,
            cfg.segment_size,
            cfg.units_hop_size,
            cfg.seed,
            num_workers=cfg.num_workers,
        )
        val_loader = build_dataloader(
            cfg.val_manifest,
            1 if cfg.val_full_files else cfg.batch_size,
            None if cfg.val_full_files else cfg.segment_size,
            cfg.units_hop_size,
            cfg.seed,
            is_train=False,
            num_workers=cfg.num_workers,
        )
        val_loader.set_metadata(speakers=loader.speakers, styles=loader.styles, f0_bins=loader.f0_bins)
        vocoder = UnitVocoder(cfg.n_units, speakers=loader.speakers, styles=loader.styles, f0_bins=loader.f0_bins)
        vocoder = vocoder.train().to(device)
        discriminator = UnitDiscriminator().train().to(device)
        optim_g = AdamW(vocoder.parameters(), cfg.lr, cfg.betas, fused=True)
        optim_d = AdamW(discriminator.parameters(), cfg.lr, cfg.betas, fused=True)
        scheduler_g, scheduler_d = ExponentialLR(optim_g, cfg.gamma), ExponentialLR(optim_d, cfg.gamma)
        scaler = torch.GradScaler(enabled=dtype == torch.float16)

        # Checkpointing
        step, epoch = 1, 1

        def save_checkpoint() -> None:
            if not is_main:
                return
            checkpoint = {
                "vocoder": vocoder.state_dict(),
                "discriminator": discriminator.state_dict(),
                "optim_g": optim_g.state_dict(),
                "optim_d": optim_d.state_dict(),
                "scheduler_g": scheduler_g.state_dict(),
                "scheduler_d": scheduler_d.state_dict(),
                "loader": loader.state_dict(),
                "scaler": scaler.state_dict(),
                "step": torch.tensor(step),
                "epoch": torch.tensor(epoch),
                "meters": meters.state_dict(),
            }
            torch.save(checkpoint, workdir / f"checkpoint-{step}.pt")
            vocoder.save_pretrained(workdir / f"vocoder-{step}")

        stack.callback(save_checkpoint)  # Save on exit

        if (checkpoint_path := latest_checkpoint(workdir)) is not None:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            vocoder.load_state_dict(checkpoint["vocoder"])
            discriminator.load_state_dict(checkpoint["discriminator"])
            optim_g.load_state_dict(checkpoint["optim_g"])
            optim_d.load_state_dict(checkpoint["optim_d"])
            scheduler_g.load_state_dict(checkpoint["scheduler_g"])
            scheduler_d.load_state_dict(checkpoint["scheduler_d"])
            loader.load_state_dict(checkpoint["loader"])
            scaler.load_state_dict(checkpoint["scaler"])
            meters.load_state_dict(checkpoint["meters"])
            step = checkpoint["step"].item()
            epoch = checkpoint["epoch"].item()
        pbar = stack.enter_context(tqdm(initial=step, disable=not is_main, total=cfg.max_steps))

        # DDP and torch compile
        ddp_vocoder = DistributedDataParallel(torch.compile(vocoder, fullgraph=True, dynamic=False), [device.index])
        ddp_disc = DistributedDataParallel(torch.compile(discriminator, dynamic=False), [device.index])

        # Training loop
        while step < cfg.max_steps and epoch < cfg.max_epochs:
            loader.sampler.set_epoch(epoch)  # ty: ignore[unresolved-attribute]
            for batch in loader:
                if step >= cfg.max_steps:
                    break
                # Training step
                batch = batch.to(device)  # ruff: ignore[redefined-loop-name]
                optim_d.zero_grad()
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=with_autocast):
                    generated = ddp_vocoder(batch.units, speaker=batch.speaker, style=batch.style, f0=batch.f0)
                    loss_d, _ = discriminator_loss(ddp_disc(batch.audio), ddp_disc(generated.detach()))
                scaler.scale(loss_d).backward()
                scaler.step(optim_d)
                optim_g.zero_grad()
                with ddp_disc.no_sync():
                    with torch.autocast(device_type="cuda", dtype=dtype, enabled=with_autocast):
                        with torch.no_grad():
                            real = ddp_disc(batch.audio)
                        loss_g, losses_g = generator_loss(real, ddp_disc(generated))
                    scaler.scale(loss_g).backward()
                scaler.step(optim_g)
                scaler.update()
                pbar.update()
                meters.update(loss_mel=losses_g["mel"], loss_g=loss_g, loss_d=loss_d)

                # Logging
                if step % cfg.log_interval == 0:
                    to_log = {"step": step, "epoch": epoch, "train/lr": scheduler_d.get_last_lr()[0]}
                    to_log |= {f"train/{key}": value for key, value in meters.pop().items()}
                    logger.log(to_log)
                    pbar.set_postfix(
                        loss_mel=to_log["train/loss_mel"],
                        loss_g=to_log["train/loss_g"],
                        loss_d=to_log["train/loss_d"],
                        epoch=to_log["epoch"],
                    )

                # Validation
                if step % cfg.val_interval == 0:
                    save_checkpoint()
                    dist.barrier()
                    val = validate(
                        ddp_vocoder.module,
                        ddp_disc.module,
                        val_loader,
                        device,
                        dtype,
                        with_autocast=with_autocast,
                        eager=cfg.val_full_files,
                    )
                    logger.log({"step": step, "epoch": epoch} | val)
                profiler.step()
                step += 1
            scheduler_d.step()
            scheduler_g.step()
            epoch += 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a UnitHiFiGAN model")
    parser.add_argument("workdir", type=Path, help="Directory to save logs and checkpoints")
    parser.add_argument("--config", type=Path, help="Path to a JSON config file")
    parser.add_argument("--train", type=Path, help="Path to the training manifest file (if config not provided)")
    parser.add_argument("--val", type=Path, help="Path to the validation manifest file (if config not provided)")
    parser.add_argument("--units", type=int, help="Number of units in the speech tokenizer (if config not provided)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed (if config not provided)")
    args = parser.parse_args()

    if (args.workdir / "config.json").is_file():
        cfg = TrainConfig(**json.loads((args.workdir / "config.json").read_text()))
        print("Resuming training with existing configuration")
    elif args.config is not None:
        cfg = TrainConfig(**json.loads(args.config.read_text()))
        print(f"Starting training with configuration from {args.config}")
    elif args.train is None or args.val is None or args.units is None:
        parser.error("--train, --val and --units are required when --config is not provided")
    else:
        cfg = TrainConfig(
            str(args.workdir.expanduser().resolve()),
            str(args.train.expanduser().resolve()),
            str(args.val.expanduser().resolve()),
            int(args.units),
            seed=args.seed,
        )
    train(cfg)
