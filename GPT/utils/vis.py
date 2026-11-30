import json
import os

import matplotlib.pyplot as plt
import hashlib


class MetricsLogger:
    def __init__(self, log_file: str = "metrics.json", accelerated: bool = False) -> None:
        if accelerated:
            import cupy as operator
        else:
            import numpy as operator
        self.operator = operator
        self.log_file: str = log_file
        self.metrics: dict[str, list[int | float | None]] = {
            "configs": {},
            "iterations": []
        }

        if os.path.exists(log_file):
            with open(log_file) as f:
                self.metrics = json.load(f)

    def log(
        self,
        config: dict,
        forward_time: float | None = None,
        backward_time: float | None = None,
        forward_breakdown: dict = None,
        backward_breakdown: dict = None
    ) -> None:
        config_bytes = json.dumps(config).encode('utf-8')
        config_hash = hashlib.sha256(config_bytes).hexdigest()
        self.metrics['configs'][config_hash] = config
        self.metrics["iterations"].append({
            'configHash': config_hash,
            'forwardTime': forward_time,
            'forwardBreakdown': forward_breakdown,
            'backTime': backward_time,
            'backwardBreakdown': backward_breakdown,
            'totalTime': forward_time + backward_time
        })

        with open(self.log_file, "w") as f:
            json.dump(self.metrics, f)

    def plot(self, save_path: str = "results.png") -> str:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        iters = self.operator.array(self.metrics["iterations"])

        axes[0, 0].plot(iters, self.metrics["train_loss"], "b-", alpha=0.7, label="train")
        if any(v is not None for v in self.metrics["val_loss"]):
            val_iters = [
                i for i, v in zip(iters, self.metrics["val_loss"], strict=False) if v is not None
            ]
            val_losses = [v for v in self.metrics["val_loss"] if v is not None]
            axes[0, 0].plot(val_iters, val_losses, "r-", alpha=0.7, label="val")
        axes[0, 0].set_xlabel("iteration")
        axes[0, 0].set_ylabel("loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        if any(v is not None for v in self.metrics["grad_norm"]):
            grad_iters = [
                i for i, v in zip(iters, self.metrics["grad_norm"], strict=False) if v is not None
            ]
            grad_norms = [v for v in self.metrics["grad_norm"] if v is not None]
            axes[0, 1].plot(grad_iters, grad_norms, "g-", alpha=0.7)
            axes[0, 1].set_xlabel("iteration")
            axes[0, 1].set_ylabel("grad_norm")
            axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(iters, self.metrics["lr"], "orange", alpha=0.7)
        axes[1, 0].set_xlabel("iteration")
        axes[1, 0].set_ylabel("learning_rate")
        axes[1, 0].grid(True, alpha=0.3)

        if any(v is not None for v in self.metrics["val_loss"]):
            val_iters = [
                i for i, v in zip(iters, self.metrics["val_loss"], strict=False) if v is not None
            ]
            val_losses = [v for v in self.metrics["val_loss"] if v is not None]
            if len(val_losses) > 1:
                axes[1, 1].plot(val_iters[1:], self.operator.diff(val_losses), "purple", alpha=0.7)
                axes[1, 1].set_xlabel("iteration")
                axes[1, 1].set_ylabel("val_loss_diff")
                axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        return save_path
