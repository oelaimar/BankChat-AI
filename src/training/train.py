import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.model.loader import load_model_4bit, load_tokenizer  # noqa: E402
from src.model.lora_setup import prepare_model_for_training, print_trainable_parameters  # noqa: E402
from src.utils import load_yaml_config, resolve_path  # noqa: E402


def formatting_func(example, tokenizer):
    return tokenizer.apply_chat_template(example["messages"], tokenize=False)

def plot_loss_curves(log_history, output_path):
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []
    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])

    plt.figure(figsize=(8, 5))
    if train_losses:
        plt.plot(train_steps, train_losses, label="training loss")
    if eval_losses:
        plt.plot(eval_steps, eval_losses, label="validation loss", marker="o")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("BankChat AI - QLoRA fine-tuning")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def _main():
    parser = argparse.ArgumentParser(description="Entraînement QLoRA BankChat AI.")
    parser.add_argument("--dataset-config", default="configs/dataset_config.yaml")
    parser.add_argument("--qlora-config", default="configs/qlora_config.yaml")
    parser.add_argument("--quick-run", action="store_true")
    args = parser.parse_args()

    dataset_config = load_yaml_config(args.dataset_config)
    qlora_config = load_yaml_config(args.qlora_config)

    paths = dataset_config["paths"]
    train_ds = load_dataset("json", data_files=str(resolve_path(paths["train_file"])), split="train")
    val_ds = load_dataset("json", data_files=str(resolve_path(paths["val_file"])), split="train")

    training_cfg = dict(qlora_config["training"])
    if args.quick_run:
        quick_cfg = training_cfg.pop("quick_run")
        training_cfg.update(quick_cfg)
        max_samples = quick_cfg.get("max_samples")
        if max_samples:
            train_ds = train_ds.select(range(min(max_samples, len(train_ds))))
            val_ds = val_ds.select(range(min(max_samples // 5 or 1, len(val_ds))))
        print(f"[quick-run] train={len(train_ds)} val={len(val_ds)}")
    else:
        training_cfg.pop("quick_run", None)

    tokenizer = load_tokenizer(qlora_config)
    base_model = load_model_4bit(qlora_config)
    model = prepare_model_for_training(base_model, qlora_config)
    print_trainable_parameters(model)

    sft_config = SFTConfig(
        output_dir=str(resolve_path(training_cfg["output_dir"])),
        num_train_epochs=training_cfg["num_train_epochs"],
        per_device_train_batch_size=training_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=training_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        lr_scheduler_type=training_cfg["lr_scheduler_type"],
        warmup_ratio=training_cfg["warmup_ratio"],
        weight_decay=training_cfg.get("weight_decay", 0.0),
        optim=training_cfg["optim"],
        max_grad_norm=training_cfg.get("max_grad_norm", 0.3),
        logging_steps=training_cfg["logging_steps"],
        eval_strategy=training_cfg["eval_strategy"],
        eval_steps=training_cfg["eval_steps"],
        save_strategy=training_cfg["save_strategy"],
        save_steps=training_cfg["save_steps"],
        save_total_limit=training_cfg["save_total_limit"],
        bf16=training_cfg["bf16"],
        seed=training_cfg["seed"],
        report_to=training_cfg.get("report_to", "none"),
        max_length=qlora_config["model"]["max_seq_length"],
        packing=training_cfg.get("packing", False),
        logging_dir=str(resolve_path(training_cfg["logging_dir"])),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        formatting_func=lambda ex: formatting_func(ex, tokenizer),
        processing_class=tokenizer,
    )

    trainer.train()

    adapter_dir = resolve_path(training_cfg["adapter_dir"])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Adaptateur LoRA sauvegardé dans {adapter_dir}")

    log_history = trainer.state.log_history
    logs_dir = resolve_path(training_cfg["logging_dir"])
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "log_history.json").write_text(
        json.dumps(log_history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_loss_curves(log_history, logs_dir / "loss_curves.png")
    print(f"Courbes de loss sauvegardées dans {logs_dir / 'loss_curves.png'}")


if __name__ == "__main__":
    _main()