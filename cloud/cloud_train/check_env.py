"""Record the environment and optionally exercise one QLoRA optimizer update."""
from __future__ import annotations

import argparse
import platform
import sys

from .common import package_versions, project_path, require_hash_seed, write_json, verify_base_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="work_cloud/environment.json")
    parser.add_argument("--model", default="work_cloud/models/qwen3_4b_base")
    parser.add_argument("--training-smoke", action="store_true")
    args = parser.parse_args()
    import psutil
    import torch

    memory = psutil.virtual_memory()
    report = {
        "python": sys.version, "platform": platform.platform(),
        "packages": package_versions(), "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "ram_total_bytes": memory.total, "ram_available_bytes": memory.available,
        "training_smoke_requested": args.training_smoke,
    }
    output = project_path(args.output)
    write_json(output, report)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch in the training environment.")
    free, total = torch.cuda.mem_get_info()
    report.update({"gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(), "bf16_supported": torch.cuda.is_bf16_supported(), "vram_free_bytes": free, "vram_total_bytes": total})
    write_json(output, report)
    tensor = torch.randn(32, 32, device="cuda", requires_grad=True)
    (tensor @ tensor.T).square().mean().backward()
    del tensor
    if args.training_smoke:
        require_hash_seed()
        from transformers import AutoTokenizer
        from .prepare_data import tokenize_sample
        from .train import AnswerCollator, load_training_model

        sample = {
            "id": "test_000001_t1",
            "history": [{"role": "user", "content": "明天考试，我有点紧张。"}],
            "target": {
                "response_text": "想到明天的考试会紧张。你现在最担心的是哪一部分？",
                "emotion_label": "anxiety",
                "user_profile": {"personality_traits": [], "interests": [], "style": []},
                "memory_refs": [],
            },
        }
        model_dir = project_path(args.model)
        report["base_model_manifest"] = verify_base_model(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        model = load_training_model(model_dir, {
            "compute_dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16", "lora_r": 8, "lora_alpha": 16,
            "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
            "gradient_checkpointing": True,
        })
        row = tokenize_sample(sample, tokenizer)
        batch = {key: value.to("cuda") for key, value in AnswerCollator(tokenizer)([row]).items()}
        parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not parameters:
            raise RuntimeError("The LoRA model has no trainable parameters")
        before = {name: parameter.detach().clone() for name, parameter in parameters}
        optimizer = torch.optim.AdamW([parameter for _, parameter in parameters], lr=1e-4)
        model.train()
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite smoke loss")
        loss.backward()
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for _, parameter in parameters):
            raise RuntimeError("Non-finite smoke gradients")
        optimizer.step()
        changed = [name for name, parameter in parameters if not torch.equal(before[name], parameter.detach())]
        if not changed:
            raise RuntimeError("No LoRA parameter changed after optimizer.step")
        report["training_smoke"] = {
            "synthetic_sample": True, "loss": float(loss.detach()),
            "updated_parameter_tensors": len(changed),
            "trainable_parameters": sum(parameter.numel() for _, parameter in parameters),
            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    report["status"] = "passed"
    write_json(output, report)
    print(f"Environment report saved to {output}")


if __name__ == "__main__":
    main()
