import argparse
import sys
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.generation import build_messages, generate_response  # noqa: E402
from src.model.loader import load_model_bf16, load_tokenizer  # noqa: E402
from src.utils import load_yaml_config, resolve_path  # noqa: E402


def merge_and_export(
    qlora_config_path: str = "configs/qlora_config.yaml",
    adapter_path: str = "outputs/adapters",
) :
    qlora_config = load_yaml_config(qlora_config_path)

    tokenizer = load_tokenizer(qlora_config)
    base_model = load_model_bf16(qlora_config)
    model = PeftModel.from_pretrained(base_model, adapter_path)

    merged_model = model.merge_and_unload()

    merged_dir = resolve_path(qlora_config["merge"]["merged_model_dir"])
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    
    return merged_dir



def _sanity_check(qlora_config_path: str, dataset_config_path: str, merged_dir: Path) -> None:
    # check if merging went well .
    
    qlora_config = load_yaml_config(qlora_config_path)
    dataset_config = load_yaml_config(dataset_config_path)
    system_prompt = dataset_config["system_prompt"].strip()
    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir))
    model = AutoModelForCausalLM.from_pretrained(str(merged_dir), device_map="auto")

    messages = build_messages(system_prompt, "How do I activate my new card?")
    response = generate_response(model, tokenizer, messages, qlora_config)
    print("\nVérification post-fusion :")
    print(f"Q: {messages[-1]['content']}")
    print(f"R: {response}")