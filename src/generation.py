
import torch
from peft import PeftModel
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from src.model.loader import (
    load_model_4bit,
    load_tokenizer,
)

def load_generation_model(
    config: dict,
    adapter_path: str | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:

    tokenizer = load_tokenizer(config)
    # Left padding is required so batched generation continues from the
    # real end of each prompt instead of from trailing pad tokens.
    tokenizer.padding_side = "left"
    model = load_model_4bit(config)

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()

    return model, tokenizer




def build_messages(
    system_prompt: str,
    user_input: str
) -> list :

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input.strip()},
    ]
    
    
    



def generate_response(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    messages: list,
    config: dict,
) -> str:
    


    gen_cfg = config["generation"]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # 3. Tokenize the prompt and move inputs to the model's device
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
    ).to(model.device)

    # 4. Generate tokens without calculating gradients
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=gen_cfg.get("max_new_tokens", 256),
            do_sample=gen_cfg.get("do_sample", False),
            temperature=gen_cfg.get("temperature", 1.0),
            top_p=gen_cfg.get("top_p", 1.0),
            repetition_penalty=gen_cfg.get(
                "repetition_penalty", 1.1
            ),
            pad_token_id=tokenizer.pad_token_id,
        )

    # 5. Remove the input tokens; keep only newly generated tokens
    generated_ids = output_ids[0][
        inputs["input_ids"].shape[1]:
    ]

    
    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    # 7. Return the cleaned response
    return response.strip()


def generate_responses_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    batch_messages: list[list],
    config: dict,
) -> list[str]:

    gen_cfg = config["generation"]

    prompt_texts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        for messages in batch_messages
    ]

    inputs = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=gen_cfg.get("max_new_tokens", 256),
            do_sample=gen_cfg.get("do_sample", False),
            temperature=gen_cfg.get("temperature", 1.0),
            top_p=gen_cfg.get("top_p", 1.0),
            repetition_penalty=gen_cfg.get(
                "repetition_penalty", 1.1
            ),
            pad_token_id=tokenizer.pad_token_id,
        )

    # With left padding, every prompt in the batch ends at the same
    # column, so the newly generated tokens start right after it.
    input_len = inputs["input_ids"].shape[1]

    return [
        tokenizer.decode(
            ids[input_len:],
            skip_special_tokens=True,
        ).strip()
        for ids in output_ids
    ]
