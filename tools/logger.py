from __future__ import annotations

from pathlib import Path
import time


class RunLogger:
    """Write timestamped training logs to train.log and clean tables to stdout."""

    HEADER = (
        f"{'Epoch':>7}  {'Time':>6}  {'LR':>9}  {'Loss':>7}  "
        f"{'PlateAcc':>8}  {'CharAcc':>7}  {'ProvRec':>7}  {'BalAcc':>7}  {'WorstGrp':>8}"
    )

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_file(self, msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.log_path.open("a", encoding="utf-8") as f:
            for line in msg.splitlines():
                f.write(f"[{stamp}] {line}\n")

    def info(self, msg: str) -> None:
        print(msg, flush=True)
        self._write_file(msg)

    def table_header(self) -> None:
        self.info(self.HEADER)
        self.info("-" * len(self.HEADER))

    def log_epoch(
        self,
        epoch: int,
        total_epochs: int,
        sec: float,
        lr: float,
        train_loss: float,
        val_metrics: dict[str, float],
        is_best: bool,
    ) -> None:
        ep_str = f"{epoch}/{total_epochs}"
        mark = " *" if is_best else ""
        row = (
            f"{ep_str:>7}  {sec:5.1f}s  {lr:9.2e}  {train_loss:7.4f}  "
            f"{val_metrics['plate_acc']:8.4f}  {val_metrics['char_acc']:7.4f}  "
            f"{val_metrics['province_macro_recall']:7.4f}  {val_metrics['balanced_acc']:7.4f}  "
            f"{val_metrics['worst_group_acc']:8.4f}{mark}"
        )
        self.info(row)
