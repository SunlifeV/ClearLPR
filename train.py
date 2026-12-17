from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import torch
from tqdm.auto import tqdm
import yaml

from data import PlateOCRDataset, build_dataloader
from data.augment import GPUPlateAugmenter
from evaluator import OCREvaluator
from models import PlateOCRLoss, build_model
from tools import (
    CudaPrefetcher,
    ModelEMA,
    PlateVocab,
    RunLogger,
    build_optimizer,
    build_scheduler,
    get_rng_state,
    load_checkpoint,
    load_config,
    load_pretrained,
    save_checkpoint_atomic,
    seed_everything,
    set_rng_state,
)


class OCRTrainer:
    def __init__(
        self,
        config,
        config_path: str | Path = "<config>",
        resume: Path | None = None,
        pretrained: Path | None = None,
        teacher_config: Path | None = None,
        teacher_weights: Path | None = None,
    ):
        if resume and pretrained:
            raise ValueError("--resume and --pretrained cannot be used together")
        if bool(teacher_config) ^ bool(teacher_weights):
            raise ValueError("--teacher-config and --teacher-weights must be provided together")

        self.config = config
        self.config_path = str(config_path)
        self.resume = resume
        seed_everything(int(config.runtime.seed), bool(config.runtime.deterministic))
        self.device = torch.device(
            config.runtime.device if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.channels_last = (
            self.device.type == "cuda" and bool(config.train.precision.get("channels_last", True))
        )
        self.amp_enabled = (
            self.device.type == "cuda" and bool(config.train.precision.get("amp", True))
        )

        self.output_dir = self._prepare_output_dir()
        self.weights_dir = self.output_dir / "weights"
        self.logger = RunLogger(self.output_dir / "train.log")

        self.vocab = PlateVocab(extra_chars=config.data.get("extra_chars", ()) or ())
        self.train_dataset = PlateOCRDataset.from_config(
            config,
            "train",
            self.vocab,
            training=True,
            config_hint=self.config_path,
            log_fn=self.logger.info,
            pixel_aug=False,
        )
        self.gpu_augmenter = GPUPlateAugmenter(config.augment)
        self._heavy_aug_enabled = True
        self.val_dataset = PlateOCRDataset.from_config(
            config,
            "val",
            self.vocab,
            training=False,
            config_hint=self.config_path,
            log_fn=self.logger.info,
        )

        self.decoupled_cfg = config.train.get("decoupled", None)
        self.stage2_enabled = bool(
            self.decoupled_cfg is not None and self.decoupled_cfg.get("enabled", False)
        )
        total_epochs = int(config.train.epochs)
        if self.stage2_enabled:
            if "start_epoch" in self.decoupled_cfg and self.decoupled_cfg.start_epoch is not None:
                self.stage2_start_epoch = int(self.decoupled_cfg.start_epoch)
            else:
                ratio = float(self.decoupled_cfg.get("stage1_ratio", 0.7))
                self.stage2_start_epoch = max(
                    1, min(total_epochs - 1, int(round(total_epochs * ratio)))
                )
        else:
            self.stage2_start_epoch = total_epochs + 1

        seed = int(config.runtime.seed)
        init_sampler = (
            self.decoupled_cfg.get("stage1_sampler", None)
            if self.stage2_enabled
            else config.train.get("sampler", None)
        )
        self.train_loader = build_dataloader(
            self.train_dataset, config.train.dataloader, self.device, True, seed, init_sampler
        )
        self.val_loader = build_dataloader(
            self.val_dataset, config.train.dataloader, self.device, False, seed + 1
        )

        img_h, img_w = int(config.data.img_h), int(config.data.img_w)
        self.model = build_model(config.model, self.vocab.size, img_h=img_h, img_w=img_w).to(self.device)
        if self.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        if pretrained:
            loaded, skipped = load_pretrained(pretrained, self.model, self.device)
            self.logger.info(f"pretrained={pretrained} loaded={loaded} skipped={skipped}")
        if bool(config.train.precision.get("compile", False)) and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)

        distill_cfg = config.train.get("distill", None)
        self.loss_function = PlateOCRLoss(
            char_counts=self.train_dataset.char_counts,
            loss_cfg=config.loss,
            max_len=int(getattr(self.model, "max_len", 8)),
            use_aux_ctc=getattr(self.model, "aux_ctc", None) is not None,
            blank_id=self.vocab.blank_id,
            init_tau=float(self.decoupled_cfg.get("stage1_tau", 0.0)) if self.stage2_enabled else None,
            init_gamma=float(self.decoupled_cfg.get("stage1_gamma", 0.0)) if self.stage2_enabled else None,
            distill_weight=float(distill_cfg.get("weight", 0.5)) if distill_cfg else 0.5,
            distill_temp=float(distill_cfg.get("temperature", 2.0)) if distill_cfg else 2.0,
        ).to(self.device)

        self.teacher = self._load_teacher(teacher_config, teacher_weights)
        ema_cfg = config.train.get("ema", None)
        self.ema = (
            ModelEMA(self.model, decay=float(ema_cfg.get("decay", 0.999)))
            if (ema_cfg is not None and bool(ema_cfg.get("enabled", False)))
            else None
        )

        batch_size = int(config.train.dataloader.batch_size)
        nominal_bs = int(config.train.dataloader.get("nominal_batch_size", batch_size))
        self.accumulation = max(1, round(nominal_bs / batch_size))
        self.updates_per_epoch = max(1, math.ceil(len(self.train_loader) / self.accumulation))

        self.optimizer = build_optimizer(
            config.train.optimizer, self.model.named_parameters(), use_cuda=self.device.type == "cuda"
        )
        self.scheduler, self.warmup_steps = build_scheduler(
            self.optimizer, config.train.optimizer, config.train.scheduler, total_epochs, self.updates_per_epoch
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.evaluator = OCREvaluator(self.vocab, unit_log_priors=self.loss_function.unit_log_priors)

        self.start_epoch = 0
        self.best_score = -1.0
        self.bad_epochs = 0
        self.monitor = str(config.train.get("monitor", "province_macro_recall"))
        self.save_period = int(config.runtime.get("save_period", 0))
        self._in_stage2 = False
        self._cooled_down = False

        if self.resume:
            ckpt = load_checkpoint(
                self.resume, self.model, self.optimizer, self.scheduler, self.scaler, map_location=self.device
            )
            if self.ema is not None and ckpt.get("ema"):
                self.ema.load_state_dict(ckpt["ema"])
            self.start_epoch = int(ckpt["epoch"]) + 1
            self.best_score = float(ckpt.get("best_score", -1.0))
            self.bad_epochs = int(ckpt.get("bad_epochs", 0))
            if ckpt.get("rng_state"):
                set_rng_state(ckpt["rng_state"])
            self.logger.info(
                f"[resume] {self.resume} -> epoch {self.start_epoch + 1}/{total_epochs} "
                f"(best {self.monitor}={self.best_score:.4f})"
            )
            if self.stage2_enabled and self.start_epoch >= self.stage2_start_epoch:
                self._enter_stage2()

    def _load_teacher(self, teacher_config: Path | None, teacher_weights: Path | None):
        if not (teacher_config and teacher_weights):
            return None
        t_cfg = load_config(teacher_config)
        teacher = build_model(
            t_cfg.model, self.vocab.size, img_h=int(t_cfg.data.img_h), img_w=int(t_cfg.data.img_w)
        ).to(self.device)
        if self.channels_last:
            teacher = teacher.to(memory_format=torch.channels_last)
        load_checkpoint(teacher_weights, teacher, map_location=self.device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        self.logger.info(
            f"distill=on teacher={teacher_weights} weight={self.loss_function.distill_weight} "
            f"T={self.loss_function.distill_temp}"
        )
        return teacher

    def _prepare_output_dir(self) -> Path:
        if self.resume:
            resolved = self.resume.resolve()
            output_dir = resolved.parent.parent if resolved.parent.name == "weights" else resolved.parent
        else:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            output_dir = Path(self.config.runtime.output_dir) / f"{self.config.runtime.experiment}_{timestamp}"
            output_dir.mkdir(parents=True, exist_ok=False)

        (output_dir / "weights").mkdir(parents=True, exist_ok=True)
        cfg_path = output_dir / "config.yaml"
        if not cfg_path.exists():
            with cfg_path.open("w", encoding="utf-8") as file:
                yaml.safe_dump(self.config.to_dict(), file, allow_unicode=True, sort_keys=False)
        return output_dir

    def _enter_stage2(self) -> None:
        if self._in_stage2:
            return
        self._in_stage2 = True
        tau = float(self.config.loss.get("tau", 0.35))
        gamma = float(self.config.loss.get("gamma", 0.5))
        self.loss_function.set_tau(tau)
        self.loss_function.set_gamma(gamma)

        cutmix_cfg = self.config.augment.get("province_cutmix", None)
        if cutmix_cfg is not None and bool(cutmix_cfg.get("enabled", False)):
            self.train_dataset.set_cutmix_enabled(True)

        stage2_sampler = self.decoupled_cfg.get("stage2_sampler", self.config.train.get("sampler", None))
        self.train_loader = build_dataloader(
            self.train_dataset,
            self.config.train.dataloader,
            self.device,
            shuffle=True,
            seed=int(self.config.runtime.seed) + 100,
            sampler_cfg=stage2_sampler,
        )

        lr_scale = float(self.decoupled_cfg.get("stage2_lr_scale", 1.0))
        if lr_scale != 1.0:
            if hasattr(self.scheduler, "base_lrs"):
                self.scheduler.base_lrs = [lr * lr_scale for lr in self.scheduler.base_lrs]
            for group in self.optimizer.param_groups:
                group["lr"] *= lr_scale
        self.logger.info(
            f"[stage2] enabled at epoch {self.stage2_start_epoch + 1}: tau={tau} gamma={gamma} lr_scale={lr_scale}"
        )

    def train_one_epoch(self, epoch: int, total_epochs: int) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prefetcher = CudaPrefetcher(self.train_loader, self.device, channels_last=self.channels_last)
        batches = len(prefetcher)
        remainder = batches % self.accumulation
        total_loss = 0.0
        seen_samples = 0
        lr_start = self.optimizer.param_groups[0]["lr"]
        t_start = time.perf_counter()

        progress = tqdm(
            prefetcher,
            total=batches,
            desc=f"train {epoch + 1}/{total_epochs}",
            dynamic_ncols=True,
            leave=False,
        )
        for step, (images, targets, target_lengths, _, metas) in enumerate(progress):
            images = self.gpu_augmenter(images, heavy_enabled=self._heavy_aug_enabled)
            with torch.autocast(self.device.type, enabled=self.amp_enabled):
                logits, attn_weights, aux_ctc_logits = self.model.forward_train(images)
                teacher_logits = None
                if self.teacher is not None:
                    with torch.no_grad():
                        teacher_logits = self.teacher(images)
                loss = self.loss_function(
                    logits, attn_weights, aux_ctc_logits, targets, target_lengths, metas, teacher_logits
                )

            final_group = remainder and step >= batches - remainder
            divisor = remainder if final_group else self.accumulation
            self.scaler.scale(loss / divisor).backward()

            if (step + 1) % self.accumulation == 0 or step + 1 == batches:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.train.gradient.clip_norm))
                prev_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if not self.scaler.is_enabled() or self.scaler.get_scale() >= prev_scale:
                    self.scheduler.step()
                    if self.ema is not None:
                        self.ema.update(self.model)
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach())
            seen_samples += int(images.size(0))
            done = step + 1
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            postfix = {
                "loss": f"{total_loss / done:.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                "img/s": f"{seen_samples / elapsed:.0f}",
            }
            if self.device.type == "cuda":
                postfix["vram"] = f"{torch.cuda.memory_reserved(self.device) / 1048576:.0f}M"
            progress.set_postfix(postfix)

        return {
            "lr_start": lr_start,
            "lr_end": self.optimizer.param_groups[0]["lr"],
            "train_loss": total_loss / max(batches, 1),
        }

    def _save_slim_checkpoint(self, name: str, epoch: int, use_ema_model: bool = True) -> None:
        target_model = self.ema.ema if (use_ema_model and self.ema is not None) else self.model
        save_checkpoint_atomic(
            {
                "epoch": epoch,
                "best_score": self.best_score,
                "monitor": self.monitor,
                "model": target_model.state_dict(),
                "vocab_chars": self.vocab.chars,
                "unit_log_priors": self.loss_function.unit_log_priors.cpu(),
            },
            self.weights_dir / name,
        )

    def _save_last_checkpoint(self, epoch: int) -> None:
        payload = {
            "epoch": epoch,
            "best_score": self.best_score,
            "bad_epochs": self.bad_epochs,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "vocab_chars": self.vocab.chars,
            "unit_log_priors": self.loss_function.unit_log_priors.cpu(),
            "rng_state": get_rng_state(),
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        save_checkpoint_atomic(payload, self.weights_dir / "last.pt")

    def _append_metrics(self, row: dict) -> None:
        path = self.output_dir / "metrics.csv"
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def fit(self) -> None:
        self.logger.info(
            f"device={self.device} aux_ctc={self.loss_function.aux_ctc_loss is not None} "
            f"ema={self.ema is not None} amp={self.amp_enabled} channels_last={self.channels_last} "
            f"train={len(self.train_dataset)} val={len(self.val_dataset)} vocab={self.vocab.size}"
        )
        self.logger.info(f"output={self.output_dir}")
        self.logger.info(
            f"optimizer={self.config.train.optimizer.name} scheduler={self.config.train.scheduler.name} "
            f"monitor={self.monitor} stage2_epoch={self.stage2_start_epoch + 1 if self.stage2_enabled else 'off'}"
        )
        self.logger.table_header()

        total_epochs = int(self.config.train.epochs)
        patience = int(self.config.train.early_stopping.patience)
        warmup_heavy = int(self.config.augment.get("warmup_heavy_epochs", 0))
        close_last = int(self.config.augment.get("close_last_epochs", 3))
        cooldown_epoch = max(0, total_epochs - close_last) if close_last > 0 else total_epochs + 1

        if self.start_epoch < warmup_heavy and self.start_epoch < cooldown_epoch:
            self._heavy_aug_enabled = False
            self.train_dataset.set_heavy_aug_enabled(False)
            self.logger.info(
                f"[augment] warmup (heavy degradations off until epoch {warmup_heavy + 1})"
            )

        for epoch in range(self.start_epoch, total_epochs):
            if self.stage2_enabled and epoch >= self.stage2_start_epoch:
                self._enter_stage2()
            heavy_on = warmup_heavy <= epoch < cooldown_epoch
            if heavy_on and not self._heavy_aug_enabled:
                self._heavy_aug_enabled = True
                self.train_dataset.set_heavy_aug_enabled(True)
                self.logger.info(f"[augment] enabled heavy degradations at epoch {epoch + 1}")
            if not self._cooled_down and epoch >= cooldown_epoch:
                self._cooled_down = True
                self._heavy_aug_enabled = False
                self.train_dataset.set_heavy_aug_enabled(False)
                self.train_dataset.set_cutmix_enabled(False)
                self.logger.info(f"[augment] cooldown heavy degradations at epoch {epoch + 1}")

            t0 = time.perf_counter()
            train_metrics = self.train_one_epoch(epoch, total_epochs)
            eval_model = self.ema.ema if self.ema is not None else self.model
            val_metrics = self.evaluator.evaluate(
                eval_model, self.val_loader, self.device, amp=self.amp_enabled, channels_last=self.channels_last
            )
            elapsed = time.perf_counter() - t0
            row = {"epoch": epoch + 1, "sec": elapsed, **train_metrics, **val_metrics}
            self._append_metrics(row)

            score = float(val_metrics.get(self.monitor, val_metrics["plate_acc"]))
            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.bad_epochs = 0
                self._save_slim_checkpoint("best.pt", epoch, use_ema_model=True)
            else:
                self.bad_epochs += 1

            self._save_last_checkpoint(epoch)
            if self.save_period > 0 and (epoch + 1) % self.save_period == 0:
                self._save_slim_checkpoint(f"epoch_{epoch + 1:03d}.pt", epoch, use_ema_model=True)

            self.logger.log_epoch(
                epoch + 1, total_epochs, elapsed, train_metrics["lr_end"], train_metrics["train_loss"], val_metrics, is_best
            )

            if self.bad_epochs >= patience:
                self.logger.info(
                    f"Early stopping at epoch {epoch + 1} (best {self.monitor}={self.best_score:.4f})"
                )
                break

        best_path = self.weights_dir / "best.pt"
        eval_model = self.ema.ema if self.ema is not None else self.model
        if best_path.exists():
            load_checkpoint(best_path, eval_model, map_location=self.device)
        final_metrics, details = self.evaluator.evaluate(
            eval_model, self.val_loader, self.device, amp=self.amp_enabled, channels_last=self.channels_last, return_details=True
        )
        report = OCREvaluator.format_report(final_metrics, details, title="Final Evaluation (best.pt)")
        self.logger.info(report)
        (self.output_dir / "final_report.txt").write_text(report + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train License Plate OCR")
    parser.add_argument("config", nargs="?", default="configs/ccpd_cblprd.yaml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", type=Path)
    group.add_argument("--pretrained", type=Path)
    parser.add_argument("--teacher-config", type=Path)
    parser.add_argument("--teacher-weights", type=Path)
    args = parser.parse_args()
    OCRTrainer(
        load_config(args.config),
        config_path=args.config,
        resume=args.resume,
        pretrained=args.pretrained,
        teacher_config=args.teacher_config,
        teacher_weights=args.teacher_weights,
    ).fit()


if __name__ == "__main__":
    main()
