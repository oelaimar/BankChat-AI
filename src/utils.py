from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent

def load_config(name: str) -> dict:
    """load_config('dataset_config') -> dict from configs/dataset_config.yaml"""
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

