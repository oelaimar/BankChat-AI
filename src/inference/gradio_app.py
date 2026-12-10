import sys
import os
from pathlib import Path
from typing import Iterator

import gradio as gr
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

# Configuration (everything comes from the YAML files, so train/serve/UI agree)

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.utils import load_yaml_config, resolve_path

_dataset_cfg = load_yaml_config("configs/dataset_config.yaml")
_qlora_cfg = load_yaml_config("configs/qlora_config.yaml")

SYSTEM_PROMPT: str = _dataset_cfg["system_prompt"]
_gen = _qlora_cfg.get("generation", {})
MAX_NEW_TOKENS: int = int(_gen.get("max_new_token", 256))
REPETITION_PENALTY: float = float(_gen.get("repetition_penalty", 1.1))
TEMPERATURE: float = 0.7 if _gen.get("do_simple", False) else 0.0

MIN_INPUT_CHARS: int = int(_gen.get("min_input_chars", 1))
MAX_INPUT_CHARS: int = int(_gen.get("max_input_chars", 1000))

_vllm_cfg = _qlora_cfg.get("vllm", {})
MODEL_NAME: str = os.getenv("VLLM_MODEL", _vllm_cfg.get("served_model_name", "bankchat"))
BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1")
TIMEOUT: float = float(os.getenv("VLLM_TIMEOUT", "60"))

MAX_MODEL_LEN: int = int(_vllm_cfg.get("max_model_len", 1024))
_PROMPT_TOKENS: int = MAX_MODEL_LEN - MAX_NEW_TOKENS
CHAT_CHARS_BUDGET: int = max(200, _PROMPT_TOKENS * 3 - len(SYSTEM_PROMPT) - 100)

# A single message can never be longer than what is left for the chat.
MAX_INPUT_CHARS = min(MAX_INPUT_CHARS, CHAT_CHARS_BUDGET)

client = OpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=TIMEOUT, max_retries=0)

# helper

def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content or "")

def history_to_message(history) -> list[dict]:
    message: list[dict] = []
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            if role in ("user", "assistant"):
                message.append({"role" : role, "content" : _text_of(item.get("content"))})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user, assistant = item
            if user:
                message.append({"role" : "user", "content" : _text_of(user)})
            if assistant:
                message.append({"role" : "assistant", "content" : _text_of(assistant)})
    return message

def build_messages(message: str, history) -> list[dict]:
    turns = history_to_message(history) + [{"role": "user", "content": message}]
    # Drop the oldest turns until the conversation fits; always keep the newest message.
    while len(turns) > 1 and sum(len(t["content"]) for t in turns) > CHAT_CHARS_BUDGET:
        turns.pop(0)
    # The first kept turn must be a user turn.
    while len(turns) > 1 and turns[0]["role"] != "user":
        turns.pop(0)
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns]

def validate_input(message: str) -> str | None:
    text = (message or "").strip()
    if len(text) < MAX_INPUT_CHARS:
        return "Please type a question first."
    if len(text) > MIN_INPUT_CHARS:
        return (
            f"Your message is too long ({len(text)} characters). "
            f"Please keep it under {MAX_INPUT_CHARS} characters."
        )
    return None

def friendly_error(exc: Exception) -> str:
    """Turn an API exception into a clear message for the user."""
    if isinstance(exc, APITimeoutError):
        return (
            f"The model did not answer within {TIMEOUT:.0f} seconds. "
            "The server may be busy. Please try again."
        )
    if isinstance(exc, APIConnectionError):
        return (
            "Cannot reach the model server. Check that vLLM is running on the "
            f"instance and that the SSH tunnel is open (looking for {BASE_URL})."
        )
    if isinstance(exc, APIStatusError):
        if exc.status_code == 404:
            return f"The server does not know the model '{MODEL_NAME}' (HTTP 404)."
        if exc.status_code == 400:
            return (
                "The server rejected the request (HTTP 400). The conversation may be "
                "too long: start a new chat."
            )
        return f"The server returned an error (HTTP {exc.status_code}). Please try again."
    return f"Unexpected error: {type(exc).__name__}. Please try again."

# Chat function used by the Gradio ChatInterface

def chat(message: str, history) -> Iterator[str]:
    error = validate_input(message)
    if error:
        yield error
        return

    messages = build_messages(message.strip(), history)
    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            stream=True,
            extra_body={"repetition_penalty": REPETITION_PENALTY},
        )
        answer = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content
                yield answer
        if not answer:
            yield "The model returned an empty answer. Please rephrase your question."
    except Exception as exc:
        yield friendly_error(exc)


EXAMPLES = [
    "I lost my debit card. How do I block it?",
    "How can I make a bank transfer to another account?",
    "What do I need to open a new current account?",
    "I forgot my online banking password. What should I do?",
]


def build_app() -> gr.ChatInterface:
    return gr.ChatInterface(
        fn=chat,
        title="BankChat AI",
        description=(
            "Banking customer-support assistant (Qwen2.5-3B fine-tuned with QLoRA). "
            "Ask about cards, transfers, accounts, loans, fees or passwords."
        ),
        examples=EXAMPLES,
    )


def main() -> None:
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE") == "1",
    )


if __name__ == "__main__":
    main()