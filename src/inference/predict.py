
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.generation import build_messages, generate_response, load_generation_model  # noqa: E402
from src.utils import load_yaml_config  # noqa: E402

_MODEL_CACHE: dict = {}


def _validate_input(prompt: str, config: dict) -> None:
    gen_cfg = config["generation"]
    min_chars = gen_cfg.get("min_input_chars", 1)
    max_chars = gen_cfg.get("max_input_chars", 2000)

    if not prompt or len(prompt.strip()) < min_chars:
        raise ValueError(
            "La question est vide. Merci de saisir une demande."
        )

    if len(prompt) > max_chars:
        raise ValueError(
            f"La question est trop longue ({len(prompt)} caractères, max {max_chars})."
        )
        


def _get_model(
    dataset_config_path: str, qlora_config_path: str, adapter_path: str
) -> tuple:
    cache_key = f"{qlora_config_path}:{adapter_path}"
    if cache_key not in _MODEL_CACHE:
        dataset_config = load_yaml_config(dataset_config_path)
        qlora_config = load_yaml_config(qlora_config_path)
        model, tokenizer = load_generation_model(qlora_config, adapter_path=adapter_path)
        system_prompt = dataset_config["system_prompt"].strip()
        _MODEL_CACHE[cache_key] = (model, tokenizer, system_prompt, qlora_config)
    return _MODEL_CACHE[cache_key]


def predict(
    prompt: str,
    dataset_config_path: str = "configs/dataset_config.yaml",
    qlora_config_path: str = "configs/qlora_config.yaml",
    adapter_path: str = "outputs/adapters",
) -> str:

    model, tokenizer, system_prompt, qlora_config = _get_model(dataset_config_path, qlora_config_path, adapter_path)

    _validate_input(prompt, qlora_config)

    messages = build_messages(system_prompt, prompt)

    return generate_response(
        model,
        tokenizer,
        messages,
        qlora_config
    )
    

