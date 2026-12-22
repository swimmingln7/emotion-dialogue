"""Train answer-only QLoRA adapters on the prepared local dataset."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import os
import socket
import hashlib
from pathlib import Path
import time
from typing import Any

from .common import (
    ROOT, iter_jsonl, new_directory, object_hash, official_system_prompt,
    package_versions, project_path, read_json, require_hash_seed, sha256,
    tokenizer_identity, write_json, verify_base_model, complete_checkpoint,
)


class AnswerCollator:
    """Mask padding by position, including when pad_token_id equals eos_token_id."""

    def __init__(self, tokenizer: Any):
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id
        if self.pad_token_id is None:
            raise ValueError("Tokenizer has neither a padding token nor an EOS token")

    def __call__(self, rows: list[dict]) -> dict[str, Any]:
        import torch

        length = max(len(row["input_ids"]) for row in rows)
        batch_size = len(rows)
        input_ids = torch.full((batch_size, length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, length), dtype=torch.long)
        labels = torch.full((batch_size, length), -100, dtype=torch.long)
        for index, row in enumerate(rows):
            count = len(row["input_ids"])
            input_ids[index, :count] = torch.tensor(row["input_ids"], dtype=torch.long)
            attention_mask[index, :count] = 1
            labels[index, :count] = torch.tensor(row["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_training_model(model_dir: Path, config: dict) -> Any:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[config["compute_dtype"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable on the selected GPU")
    quantization = BitsAndBytesConfig(
        load_in_4bit=config.get("load_in_4bit", True), bnb_4bit_quant_type=config.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=config.get("bnb_4bit_use_double_quant", True), bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, quantization_config=quantization, device_map={"": 0},
        dtype=dtype, local_files_only=True, trust_remote_code=False,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=config["lora_r"], lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()
    return model


def validate_rows(rows: list[dict], max_length: int) -> None:
    if not rows:
        raise ValueError("Training dataset is empty")
    identifiers = set()
    for row in rows:
        if row["id"] in identifiers:
            raise ValueError(f"Duplicate training ID: {row['id']}")
        identifiers.add(row["id"])
        tokens, labels = row["input_ids"], row["labels"]
        boundary = row["prompt_tokens"]
        if not tokens or len(tokens) != len(labels) or len(tokens) > max_length:
            raise ValueError(f"Invalid token lengths: {row['id']}")
        if not all(isinstance(token, int) and token >= 0 for token in tokens):
            raise ValueError(f"Invalid token IDs: {row['id']}")
        if not 0 < boundary < len(tokens):
            raise ValueError(f"Invalid supervision boundary: {row['id']}")
        if labels[:boundary] != [-100] * boundary or labels[boundary:] != tokens[boundary:]:
            raise ValueError(f"Invalid answer-only labels: {row['id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cloud_4b_qlora.json")
    parser.add_argument("--data", default="work_cloud/data/prepared/train100.jsonl")
    parser.add_argument("--output", default="work_cloud/runs/smoke100")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    if args.epochs is not None and args.max_steps is not None:
        parser.error("Choose --epochs or --max-steps")
    if (args.epochs is not None and args.epochs <= 0) or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("Training duration must be positive")
    require_hash_seed()
    import torch
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an available NVIDIA GPU are required")
    config = read_json(project_path(args.config))
    required_positive = (
        "max_seq_length", "lora_r", "lora_alpha", "batch_size",
        "gradient_accumulation_steps", "num_train_epochs", "learning_rate",
        "logging_steps", "save_steps", "save_total_limit",
    )
    for name in required_positive:
        if not isinstance(config[name], (float, int)) or config[name] <= 0:
            raise ValueError(f"Config {name} must be positive")
    if config["compute_dtype"] not in {"float16", "bfloat16"}:
        raise ValueError("compute_dtype must be float16 or bfloat16")
    if args.epochs is not None:
        config["num_train_epochs"] = args.epochs
    if args.save_steps is not None:
        if args.save_steps <= 0:
            parser.error("--save-steps must be positive")
        config["save_steps"] = args.save_steps
    config["max_steps"] = args.max_steps if args.max_steps is not None else -1
    model_dir, data_path = project_path(config["model_path"]), project_path(args.data)
    report = read_json(data_path.parent / "data_report.json")
    identity = tokenizer_identity(model_dir)
    prompt = official_system_prompt()
    if identity != report["tokenizer_identity"]:
        raise ValueError("Dataset tokenizer identity differs from the selected base model")
    if prompt != report["system_prompt"]:
        raise ValueError("Official prompt differs from the prompt used during data preparation")
    rows = [row for _, row in iter_jsonl(data_path)]
    validate_rows(rows, config["max_seq_length"])
    output = project_path(args.output)
    metadata = {
        "config": config, "base_model_path": str(model_dir),
        "base_model_manifest": verify_base_model(model_dir),
        "tokenizer_identity": identity, "system_prompt": prompt,
        "system_prompt_sha256": object_hash(prompt),
        "data_sha256": sha256(data_path), "data_report": report,
        "training_samples": len(rows), "packages": package_versions(),
        "code_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / "cloud_train").glob("*.py"))},
    }
    checkpoint = None
    if args.resume_from_checkpoint:
        checkpoint = project_path(args.resume_from_checkpoint)
        if checkpoint.parent != output:
            raise ValueError("Resume checkpoint must be a complete checkpoint inside the output run")
        complete_checkpoint(checkpoint)
        if (output / "finished.json").exists():
            raise ValueError("Choose an interrupted run for resume")
        previous = read_json(output / "run_config.json")
        for name in ("tokenizer_identity", "base_model_manifest", "system_prompt", "data_sha256", "code_hashes", "packages"):
            if previous[name] != metadata[name]:
                raise ValueError(f"Resume identity mismatch: {name}")
        previous_config, current_config = dict(previous["config"]), dict(config)
        if previous_config != current_config:
            raise ValueError("Resume requires unchanged training settings, including total steps")
        if read_json(checkpoint / "training_metadata.json") != previous:
            raise ValueError("Checkpoint metadata differs from the run")
        metadata = previous
    else:
        new_directory(output)
        write_json(output / "run_config.json", metadata)
    lock = output / ".training.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(f"pid={os.getpid()} host={socket.gethostname()}\n")
    try:
        write_json(output / "status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
        set_seed(config["seed"])
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        model = load_training_model(model_dir, config)
        def parameter_hashes():
            return {name: hashlib.sha256(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    for name, parameter in model.named_parameters() if parameter.requires_grad}

        before_parameters = parameter_hashes()
        if not before_parameters:
            raise RuntimeError("No trainable LoRA parameters")
        torch.cuda.reset_peak_memory_stats()

        class StepTiming(TrainerCallback):
            def __init__(self) -> None:
                self.started = 0.0
                self.durations: list[float] = []
                self.samples = 0
                self.tokens = 0

            def on_step_begin(self, training_args, state, control, **kwargs):
                torch.cuda.synchronize()
                self.started = time.perf_counter()
                self.samples = 0
                self.tokens = 0

            def on_step_end(self, training_args, state, control, **kwargs):
                torch.cuda.synchronize()
                seconds = time.perf_counter() - self.started
                self.durations.append(seconds)
                with (output / "step_times.jsonl").open("a", encoding="utf-8") as handle:
                    import json
                    handle.write(json.dumps({"global_step": state.global_step, "seconds": seconds, "samples": self.samples, "tokens": self.tokens}) + "\n")

            def on_log(self, training_args, state, control, logs=None, **kwargs):
                if logs and "loss" in logs and not math.isfinite(logs["loss"]):
                    raise RuntimeError(f"Non-finite loss at optimizer step {state.global_step}")

            def on_pre_optimizer_step(self, training_args, state, control, **kwargs):
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise RuntimeError(f"Non-finite gradient: {name}")

            def on_save(self, training_args, state, control, **kwargs):
                write_json(output / f"checkpoint-{state.global_step}" / "training_metadata.json", metadata)

        timing = StepTiming()
        arguments = TrainingArguments(
            output_dir=str(output), per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            num_train_epochs=config["num_train_epochs"], max_steps=config["max_steps"],
            learning_rate=config["learning_rate"], warmup_ratio=config["warmup_ratio"],
            lr_scheduler_type=config["lr_scheduler_type"], max_grad_norm=1.0,
            fp16=config["compute_dtype"] == "float16",
            bf16=config["compute_dtype"] == "bfloat16",
            gradient_checkpointing=config["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch", logging_steps=config["logging_steps"],
            logging_first_step=True, logging_nan_inf_filter=False,
            save_strategy="steps", save_steps=config["save_steps"],
            save_total_limit=config["save_total_limit"], save_safetensors=True,
            dataloader_num_workers=0, dataloader_pin_memory=True,
            remove_unused_columns=False, label_names=["labels"], report_to=[], seed=config["seed"],
        )
        class FiniteLossTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                timing.samples += inputs["input_ids"].shape[0]
                timing.tokens += int(inputs["attention_mask"].sum())
                result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                loss = result[0] if return_outputs else result
                if not torch.isfinite(loss).all():
                    raise RuntimeError("Non-finite training loss")
                return result

        trainer = FiniteLossTrainer(
            model=model, args=arguments, processing_class=tokenizer,
            train_dataset=[{"input_ids": row["input_ids"], "labels": row["labels"]} for row in rows],
            data_collator=AnswerCollator(tokenizer), callbacks=[timing],
        )
        result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        if not math.isfinite(result.training_loss):
            raise RuntimeError("Training ended with a non-finite loss")
        after_parameters = parameter_hashes()
        changed_parameters = sum(before_parameters[name] != value for name, value in after_parameters.items())
        if not changed_parameters:
            raise RuntimeError("No LoRA parameters changed during training")
        adapter = output / "adapter"
        trainer.save_model(str(adapter))
        tokenizer.save_pretrained(adapter)
        trainer.save_state()
        write_json(adapter / "training_metadata.json", metadata)
        measured = timing.durations[10:]
        write_json(output / "finished.json", {
            "status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "global_step": trainer.state.global_step, "epoch": trainer.state.epoch,
            "metrics": result.metrics, "training_loss": result.training_loss,
            "optimizer_steps_measured": len(timing.durations),
            "mean_optimizer_step_seconds_after_10_warmup": sum(measured) / len(measured) if measured else None,
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
            "adapter_path": str(adapter),
            "updated_parameter_tensors": changed_parameters,
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        })
        write_json(output / "status.json", {"status": "completed"})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise
    finally:
        lock.unlink()
    print(f"Adapter saved to {output / 'adapter'}")


if __name__ == "__main__":
    main()
