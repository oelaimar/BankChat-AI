
import pandas as pd
from tqdm.auto import tqdm
from src.generation import (
    load_generation_model,
    build_messages,
    generate_response,
)
from src.utils import load_yaml_config, resolve_path
import json


def generate_model_responses(
    test_examples: list,
    qlora_config: dict,
    adapter_path: str | None = None,
) -> list :
    

    # Load the dataset configuration to get the shared system prompt
    dataset_config = load_yaml_config(
        "configs/dataset_config.yaml"
    )
    system_prompt = dataset_config["system_prompt"].strip()

    
    model, tokenizer = load_generation_model(
        qlora_config,
        adapter_path=adapter_path,
    )

    results = []

    label = "fine-tuned" if adapter_path else "base"
    for example in tqdm(test_examples, desc=f"Generating ({label})"):

        # Get the user question and reference answer
        messages = example["messages"]

        user_input = next(
            message["content"]
            for message in messages
            if message["role"] == "user"
        )

        reference = next(
            message["content"]
            for message in messages
            if message["role"] == "assistant"
        )

        # Build the input messages without exposing the reference answer
        prompt_messages = build_messages(
            system_prompt,
            user_input,
        )

        # Generate the model's prediction
        prediction = generate_response(
            model,
            tokenizer,
            prompt_messages,
            qlora_config,
        )

        # Save the prediction and its reference for evaluation
        results.append({
            "question": user_input,
            "reference": reference,
            "prediction": prediction,
            "category": example.get("category"),
            "intent": example.get("intent"),
        })

    return results





def compute_metrics(
    results: list,
) -> dict:
    

    if not results:
        return {
            "num_examples": 0,
            "non_empty_rate": 0.0,
            "average_token_f1": 0.0,
            "average_response_length": 0.0,
        }

    from collections import Counter
    import re

    def tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def token_f1(
        prediction: str,
        reference: str,
    ) -> float:

        pred_tokens = tokenize(prediction)
        ref_tokens = tokenize(reference)

        if not pred_tokens or not ref_tokens:
            return 0.0

        pred_counts = Counter(pred_tokens)
        ref_counts = Counter(ref_tokens)

        common = pred_counts & ref_counts
        overlap = sum(common.values())

        if overlap == 0:
            return 0.0

        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)

        return (
            2 * precision * recall
            / (precision + recall)
        )

    # Count non-empty predictions
    non_empty = sum(
        1
        for item in results
        if item["prediction"].strip()
    )

    # Calculate token F1 for every example
    f1_scores = [
        token_f1(
            item["prediction"],
            item["reference"],
        )
        for item in results
    ]

    # Calculate average response length in words
    response_lengths = [
        len(tokenize(item["prediction"]))
        for item in results
    ]

    return {
        "num_examples": len(results),
        "non_empty_rate": non_empty / len(results),
        "average_token_f1": sum(f1_scores) / len(f1_scores),
        "average_response_length": (
            sum(response_lengths) / len(response_lengths)
        ),
    }


def prepare_qualitative_review(
    base_results,
    finetuned_results,
    num_samples = 10,
):

    if len(base_results) != len(finetuned_results):
        raise ValueError(
            "Both models must be evaluated on the same examples."
        )

    
    paired_results = []

    for base, finetuned in zip(
        base_results,
        finetuned_results,
    ):

        if (
            base["question"] != finetuned["question"]
            or base["reference"] != finetuned["reference"]
        ):
            raise ValueError(
                "Results do not correspond to the same test examples."
            )

        paired_results.append({
            "question": base["question"],
            "reference": base["reference"],
            "base_prediction": base["prediction"],
            "finetuned_prediction": finetuned["prediction"],
            "category": base.get("category"),
            "intent": base.get("intent"),
            "base_f1": base.get("token_f1"),
            "finetuned_f1": finetuned.get("token_f1"),
            "manual_relevance": "",
            "manual_accuracy": "",
            "manual_coherence": "",
            "manual_completeness": "",
            "manual_safety": "",
            "error_analysis": "",
        })

    # Select examples with a reproducible selection.
    # The first examples are used here as a simple sample.
    selected = paired_results[:num_samples]

    return selected


def compare_models(base_results, finetuned_results,num_manual_samples: int = 10,):

    base_metrics = compute_metrics(base_results)
    finetuned_metrics = compute_metrics(finetuned_results)

    comparison = {
    "base_model": base_metrics,
    "finetuned_model": finetuned_metrics
    }
    qualitative_samples = prepare_qualitative_review(
        base_results,
        finetuned_results,
        num_samples=num_manual_samples,
    )

    return {
        "comparison": comparison,
        "qualitative_review": qualitative_samples,
    }


def save_evaluation_results(results,output_dir,):

    out_path = resolve_path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save quantitative comparison
    metrics_path = out_path / "metrics_comparison.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            results["comparison"],
            f,
            indent=4,
            ensure_ascii=False,
        )

    # Save qualitative samples
    review_path = out_path / "qualitative_review.csv"

    pd.DataFrame(
        results["qualitative_review"]
    ).to_csv(
        review_path,
        index=False,
        encoding="utf-8-sig",
    )


# base_results = generate_model_responses(
#     test_examples,
#     qlora_config,
# )

# finetuned_results = generate_model_responses(
#     test_examples,
#     qlora_config,
#     adapter_path=adapter_path,
# )

# evaluation = compare_models(
#     base_results,
#     finetuned_results,
#     num_manual_samples=10,
# )

# save_evaluation_results(
#     evaluation,
#     "outputs/evaluation",
# )
