"""Small training loop with exact batch-cursor resume and local run artifacts."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from ..models.transformer import compute_losses


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 200
    batch_size: int = 32
    seed: int = 1234
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    device: str = "cuda"
    deterministic: bool = True
    log_every: int = 10
    validate_every: int = 50
    checkpoint_every: int = 50
    warmup_steps: int = 10
    gpu_poll_seconds: float = 1.0
    cpu_threads: int = 4

    def __post_init__(self):
        for name in ("max_steps", "batch_size", "log_every", "validate_every", "checkpoint_every", "cpu_threads"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("training seed must be an integer in [0, 2**32)")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        for name in ("learning_rate", "weight_decay", "gradient_clip", "gpu_poll_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.gpu_poll_seconds == 0:
            raise ValueError("learning_rate and gpu_poll_seconds must be positive")
        if self.device not in {"cpu", "cuda"} or type(self.deterministic) is not bool:
            raise ValueError("device must be cpu or cuda, and deterministic must be boolean")


def seed_everything(seed: int, deterministic: bool):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    # The math attention kernel provides a conservative deterministic pilot baseline.
    torch.backends.cuda.enable_flash_sdp(not deterministic)
    torch.backends.cuda.enable_mem_efficient_sdp(not deterministic)


def _rng_state():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _move_batch(batch, device):
    return {
        "model_inputs": {name: tensor.to(device) for name, tensor in batch["model_inputs"].items()},
        "targets": {name: tensor.to(device) for name, tensor in batch["targets"].items()},
        "depths": batch["depths"].to(device),
    }


@torch.no_grad()
def evaluate(model, batches, device, prediction_head: str = "answer") -> dict:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    counts = {}
    try:
        for batch in batches:
            batch = _move_batch(batch, device)
            logits = model(**batch["model_inputs"])["logits"][prediction_head]
            labels = batch["targets"]["answer"]
            if logits.ndim != 2 or logits.shape[0] != len(labels):
                raise ValueError("accuracy evaluation requires a sequence classification head")
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            correct = (logits.argmax(-1) == labels).cpu().tolist()
            for depth, success in zip(batch["depths"].cpu().tolist(), correct, strict=True):
                entry = counts.setdefault(str(depth), {"correct": 0, "count": 0})
                entry["correct"] += int(success)
                entry["count"] += 1
    finally:
        model.train(was_training)
    total = sum(entry["count"] for entry in counts.values())
    if not total:
        raise ValueError("validation data must be nonempty")
    for entry in counts.values():
        entry["accuracy"] = entry["correct"] / entry["count"]
    return {
        "loss": total_loss / total,
        "accuracy": sum(entry["correct"] for entry in counts.values()) / total,
        "count": total, "accuracy_by_depth": counts,
    }


class GpuMonitor:
    """Sample device-wide NVIDIA utilization without blocking optimizer steps."""

    def __init__(self, path: Path, device, interval: float, start_step: int):
        self.path, self.device, self.interval = path, device, interval
        self.start_step = start_step
        self.latest = {}
        self.stop_event = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            identifier = getattr(properties, "uuid", None)
            self.identifier = f"GPU-{identifier}" if identifier is not None else str(self.device.index or 0)
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        else:
            self.latest = {"status": "cpu"}
        return self

    def _run(self):
        start = time.perf_counter()
        with self.path.open("a", encoding="utf-8") as stream:
            while not self.stop_event.is_set():
                try:
                    result = subprocess.run([
                        "nvidia-smi", f"--id={self.identifier}",
                        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ], capture_output=True, text=True, timeout=3, check=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    fields = result.stdout.strip().split(",")
                    values = [None if "N/A" in value or "Not Supported" in value else float(value) for value in fields]
                    names = ("utilization_percent", "memory_used_mib", "memory_total_mib", "temperature_c", "power_w")
                    sample = {"status": "ok", **dict(zip(names, values, strict=True))}
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    sample = {"status": "unavailable", "reason": str(error)}
                self.latest = sample
                stream.write(json.dumps({"segment_start_step": self.start_step, "elapsed_seconds": time.perf_counter() - start, **sample}) + "\n")
                stream.flush()
                if sample["status"] != "ok":
                    return
                self.stop_event.wait(self.interval)

    def __exit__(self, *_):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=4)


def _save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _compatible_config(config):
    result = json.loads(json.dumps(config))
    result["training"].pop("max_steps")
    if result.get("model", {}).get("embedding_scale") is None:
        result.get("model", {}).pop("embedding_scale", None)
    if result.get("model", {}).get("input_representation", "flat") == "flat":
        result.get("model", {}).pop("input_representation", None)
    return result


def _trim_history(path: Path, step: int):
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = []
    for index, line in enumerate(lines):
        try:
            event = json.loads(line)
        except ValueError:
            if index == len(lines) - 1:
                break  # A process interruption can leave the final event incomplete.
            raise ValueError("metrics history contains a malformed interior line")
        if event["step"] <= step:
            kept.append(event)
    path.write_text("".join(json.dumps(event) + "\n" for event in kept), encoding="utf-8")


def train(model, stream, make_batch, validation_batches, losses, settings: TrainingConfig,
          output: Path, resolved_config: dict, tokenizer_state: dict, prediction_head="answer", resume=None,
          provenance=None, evaluation_function=None, diagnostics_callback=None, milestone_steps=()) -> dict:
    """Train with explicit target batches. Resume permits increasing max_steps only."""
    device = torch.device(settings.device)
    validation_evaluator = evaluation_function or evaluate
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    output = Path(output).resolve()
    counters = {"step": 0, "examples_processed": 0, "train_seconds": 0.0, "wall_seconds": 0.0,
                "benchmark_steps": 0, "benchmark_examples": 0, "benchmark_seconds": 0.0,
                "peak_cuda_memory_bytes": 0}
    last_validation = None
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8")
        (output / "tokenizer.json").write_text(json.dumps(tokenizer_state, indent=2) + "\n", encoding="utf-8")
    else:
        resume = Path(resume).resolve()
        if resume.parent != output:
            raise ValueError("resume checkpoint must belong to the requested output directory")
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["checkpoint_version"] != 1 or _compatible_config(state["config"]) != _compatible_config(resolved_config):
            raise ValueError("checkpoint configuration differs, beyond allowed max_steps changes")
        if state["tokenizer"] != tokenizer_state:
            raise ValueError("checkpoint tokenizer differs")
        if state["counters"]["step"] >= settings.max_steps:
            raise ValueError("max_steps must exceed the checkpoint step when resuming")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        stream.load_state_dict(state["batch_stream"])
        counters = state["counters"]
        last_validation = state["validation"]
        _restore_rng(state["rng"])
        # Discard logged work that occurred after the last durable checkpoint.
        _trim_history(output / "metrics.jsonl", counters["step"])

    start_step = counters["step"]
    if resume is not None:
        (output / f"config_from_step_{start_step}.json").write_text(
            json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8"
        )
    if provenance is not None:
        (output / f"provenance_from_step_{start_step}.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
    wall_offset = counters["wall_seconds"]
    wall_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    writer = SummaryWriter(str(output / "tensorboard" / f"from_step_{start_step}"))
    with writer, (output / "metrics.jsonl").open("a", encoding="utf-8") as history, GpuMonitor(
        output / "gpu.jsonl", device, settings.gpu_poll_seconds, start_step
    ) as monitor:
        def log(event, values):
            counters["wall_seconds"] = wall_offset + time.perf_counter() - wall_start
            record = {"event": event, **counters, **values}
            history.write(json.dumps(record, allow_nan=False) + "\n")
            history.flush()
            scalars = {key: value for key, value in values.items() if isinstance(value, (int, float))}
            for key, value in scalars.items():
                for axis, x in (("steps", counters["step"]), ("examples", counters["examples_processed"]),
                                ("train_milliseconds", round(counters["train_seconds"] * 1000))):
                    writer.add_scalar(f"{event}/{key}/by_{axis}", value, x)

        def checkpoint():
            counters["wall_seconds"] = wall_offset + time.perf_counter() - wall_start
            if device.type == "cuda":
                counters["peak_cuda_memory_bytes"] = max(counters["peak_cuda_memory_bytes"], torch.cuda.max_memory_allocated(device))
            _save_checkpoint(output / "last.pt", {
                "checkpoint_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": _rng_state(), "batch_stream": stream.state_dict(), "counters": dict(counters),
                "config": resolved_config, "tokenizer": tokenizer_state, "validation": last_validation,
            })
            archive = output / f"step_{counters['step']}.pt"
            if counters["step"] in milestone_steps and not archive.exists():
                shutil.copy2(output / "last.pt", archive)

        if resume is None:
            last_validation = validation_evaluator(model, validation_batches(), device, prediction_head)
            log("validation", last_validation)
            checkpoint()
        model.train()
        while counters["step"] < settings.max_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_start = time.perf_counter()
            batch = _move_batch(make_batch(stream.next_records()), device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch["model_inputs"])["logits"]
            loss, components = compute_losses(logits, batch["targets"], losses)
            if not torch.isfinite(loss):
                raise FloatingPointError("training loss is nonfinite")
            loss.backward()
            gradient_norm = None
            if settings.gradient_clip:
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip, error_if_nonfinite=True).item()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_seconds = time.perf_counter() - step_start
            size = len(batch["depths"])
            counters["step"] += 1
            counters["examples_processed"] += size
            counters["train_seconds"] += step_seconds
            if counters["step"] > settings.warmup_steps:
                counters["benchmark_steps"] += 1
                counters["benchmark_examples"] += size
                counters["benchmark_seconds"] += step_seconds
            values = {"loss": loss.item(), "step_seconds": step_seconds,
                      **{f"loss_{name}": value.item() for name, value in components.items()}}
            if gradient_norm is not None:
                values.update(pre_clip_gradient_norm=gradient_norm, gradient_clipped=gradient_norm > settings.gradient_clip)
            if counters["step"] % settings.log_every == 0 or counters["step"] == settings.max_steps:
                values["gpu"] = monitor.latest
                for name, value in monitor.latest.items():
                    if isinstance(value, (int, float)):
                        values[f"gpu_{name}"] = value
                if device.type == "cuda":
                    values["cuda_allocated_bytes"] = torch.cuda.memory_allocated(device)
                    values["cuda_reserved_bytes"] = torch.cuda.memory_reserved(device)
                print(f"step {counters['step']} | examples {counters['examples_processed']} | loss {loss.item():.4f}", flush=True)
            log("train", values)
            do_validation = counters["step"] % settings.validate_every == 0 or counters["step"] == settings.max_steps
            if do_validation:
                last_validation = validation_evaluator(model, validation_batches(), device, prediction_head)
                log("validation", last_validation)
                if diagnostics_callback is not None:
                    state = _rng_state()
                    was_training = model.training
                    model.eval()
                    try:
                        diagnostics = diagnostics_callback(model)
                    finally:
                        _restore_rng(state)
                        model.train(was_training)
                    log("gradient_diagnostics", diagnostics)
            if do_validation or counters["step"] % settings.checkpoint_every == 0:
                checkpoint()
        counters["wall_seconds"] = wall_offset + time.perf_counter() - wall_start
        summary = {
            **counters, "validation": last_validation, "gpu_monitor": monitor.latest,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "examples_per_second": counters["benchmark_examples"] / counters["benchmark_seconds"] if counters["benchmark_seconds"] else None,
            "steps_per_second": counters["benchmark_steps"] / counters["benchmark_seconds"] if counters["benchmark_seconds"] else None,
            "end_to_end_examples_per_second": counters["examples_processed"] / counters["wall_seconds"],
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_learning_curves(output)
    return summary


def plot_learning_curves(directory: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for column, (key, label) in enumerate((("step", "Optimization steps"), ("examples_processed", "Examples processed"), ("wall_seconds", "Elapsed training seconds"))):
        for event, color in (("train", "#2563eb"), ("validation", "#dc2626")):
            selected = [record for record in records if record["event"] == event]
            axes[0, column].plot([record[key] for record in selected], [record["loss"] for record in selected], label=event, color=color)
        validation = [record for record in records if record["event"] == "validation"]
        depths = sorted({depth for record in validation for depth in record["accuracy_by_depth"]}, key=int)
        for depth in depths:
            selected = [record for record in validation if depth in record["accuracy_by_depth"]]
            axes[1, column].plot([record[key] for record in selected], [record["accuracy_by_depth"][depth]["accuracy"] for record in selected], marker="o", label=f"depth {depth}")
        axes[0, column].set(xlabel=label, ylabel="Loss")
        axes[1, column].set(xlabel=label, ylabel="Validation accuracy", ylim=(0, 1))
        axes[0, column].legend()
        axes[1, column].legend()
    figure.savefig(directory / "learning_curves.png", dpi=150)
    plt.close(figure)
