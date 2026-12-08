import json
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils import load_yaml_config, resolve_path


def load_raw_dataset(config):
    name = config["dataset"]["hf_dataset_name"]
    ds = load_dataset(name, split="train")
    return ds


def is_valid_example(example,columns,min_output_length,):
    instruction = (example.get(columns["instruction"]) or "").strip()
    response = (example.get(columns["response"]) or "").strip()
    if not instruction or not response:
        return False
    if len(response) < min_output_length:
        return False
    return True


def clean_dataset(ds, config):

    columns = config["dataset"]["columns"]
    cleaning_cfg = config["cleaning"]
    report = {"initial": len(ds)}

    if cleaning_cfg.get("drop_missing", True):
        ds = ds.filter(lambda ex: is_valid_example(ex, columns, min_output_length=0))
        report["after_missing_filter"] = len(ds)
    else:
        report["after_missing_filter"] = len(ds)

    if cleaning_cfg.get("drop_duplicates", True):
        seen = set()
        keep_indices = []
        instr_col = columns["instruction"]
        resp_col = columns["response"]
        for i, ex in enumerate(ds):
            key = (ex[instr_col].strip().lower(), ex[resp_col].strip().lower())
            if key not in seen:
                seen.add(key)
                keep_indices.append(i)
        ds = ds.select(keep_indices)
    report["after_dedup"] = len(ds)

    min_len = cleaning_cfg.get("min_output_length", 0)
    ds = ds.filter(lambda ex: is_valid_example(ex, columns, min_output_length=min_len))
    report["after_min_length_filter"] = len(ds)

    max_samples = config.get("max_samples")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    report["final"] = len(ds)

    return ds, report


def format_example(example, columns, system_prompt):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example[columns["instruction"]].strip()},
        {"role": "assistant", "content": example[columns["response"]].strip()},
    ]
    formatted = {"messages": messages}
    if columns.get("category") in example:
        formatted["category"] = example[columns["category"]]
    if columns.get("intent") in example:
        formatted["intent"] = example[columns["intent"]]
    return formatted


def split_dataset(ds, train_ratio, val_ratio, test_ratio, seed):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        "train_ratio + val_ratio + test_ratio doit valoir 1.0"
    )
    shuffled = ds.shuffle(seed=seed)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_ds = shuffled.select(range(0, n_train))
    val_ds = shuffled.select(range(n_train, n_train + n_val))
    test_ds = shuffled.select(range(n_train + n_val, n))
    return train_ds, val_ds, test_ds


def save_jsonl(ds, path):
    out_path = resolve_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for example in ds:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def prepare_dataset(config_path):
    config = load_yaml_config(config_path)
    columns = config["dataset"]["columns"]
    system_prompt = config["system_prompt"].strip()
    split_cfg = config["split"]

    raw_ds = load_raw_dataset(config)
    clean_ds, cleaning_report = clean_dataset(raw_ds, config)

    formatted_ds = clean_ds.map(
        lambda ex: format_example(ex, columns, system_prompt),
        remove_columns=clean_ds.column_names,
    )

    train_ds, val_ds, test_ds = split_dataset(
        formatted_ds,
        train_ratio=split_cfg["train_ratio"],
        val_ratio=split_cfg["val_ratio"],
        test_ratio=split_cfg["test_ratio"],
        seed=split_cfg["seed"],
    )

    paths = config["paths"]
    save_jsonl(train_ds, paths["train_file"])
    save_jsonl(val_ds, paths["val_file"])
    save_jsonl(test_ds, paths["test_file"])

    report = {
        "cleaning": cleaning_report,
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
    }
    return report





