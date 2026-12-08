from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml_config(path: str | Path) -> dict[str, Any]:

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {config_path}. "
            "Vérifie le chemin passé en argument (relatif à la racine du projet)."
        )

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Le fichier de configuration {config_path} est vide.")

    return config


def resolve_path(relative_path: str | Path) -> Path:
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p