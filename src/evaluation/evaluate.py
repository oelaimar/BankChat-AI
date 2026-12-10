

from src.generation import (
    load_generation_model,
    build_messages,
    generate_response,
)
from src.utils import load_yaml_config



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

    for example in test_examples:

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


