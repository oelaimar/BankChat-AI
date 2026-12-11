from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import PreTrainedModel


def build_lora_config(config):
    lora_cfg = config["lora"]
    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg["target_modules"],
    )


def prepare_model_for_training(model, config):
    model = prepare_model_for_kbit_training(model)
    lora_config = build_lora_config(config)
    model = get_peft_model(model, lora_config)
    return model


def print_trainable_parameters(model):
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    pct = 100 * trainable_params / all_params
    print(f"Paramètres entraînables : {trainable_params:,} / {all_params:,} "
        f"({pct:.4f}%)")
    return {"trainable_params": trainable_params, "all_params": all_params, "pct": pct}