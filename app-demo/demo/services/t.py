from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import torch
from unsloth import FastLanguageModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models"
ADAPTER_DIR = Path(os.getenv("LLAMA_ADAPTER_DIR", MODELS_DIR / "last"))
CACHE_DIR = Path(os.getenv("HF_HOME", MODELS_DIR / "huggingface_tokenizers_cache"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR))


def _resolve_base_model() -> str:
    adapter_config = ADAPTER_DIR / "adapter_config.json"
    if adapter_config.exists():
        try:
            data = json.loads(adapter_config.read_text(encoding="utf-8"))
            return data.get("base_model_name_or_path", "unsloth/llama-3-8b-Instruct-bnb-4bit")
        except json.JSONDecodeError:
            pass
            # logger.warning("Unable to read adapter_config.json; falling back to default base model.")
    return os.getenv("LLAMA_BASE_MODEL", "unsloth/llama-3-8b-Instruct-bnb-4bit")


def _should_load_4bit() -> bool:
    env_value = os.getenv("LLAMA_LOAD_IN_4BIT")
    if env_value is not None:
        return env_value.lower() in {"1", "true", "yes"}
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def _use_local_only() -> bool:
    env_value = os.getenv("LLAMA_LOCAL_ONLY")
    if env_value is None:
        return False
    return env_value.lower() in {"1", "true", "yes"}


@lru_cache(maxsize=1)
def load_llama_model() -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    load_in_4bit = _should_load_4bit()
    local_files_only = _use_local_only()

    base_model = os.getenv("LLAMA_BASE_MODEL_PATH") or _resolve_base_model()
    # logger.info("Loading base model from: %s", base_model)

    # print("Loading model from:", base_model)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=2048,
        # dtype=None,  # Tự động chọn (Float16/Bfloat16)
        load_in_4bit=load_in_4bit,
        cache_dir=str(CACHE_DIR),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        # token=os.getenv("HF_TOKEN", None),
        # local_files_only=local_files_only,
    )

    if ADAPTER_DIR.exists():
        logger.info("Applying adapter from: %s", ADAPTER_DIR)
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    
    FastLanguageModel.for_inference(model)

    print("Model loaded successfully.")

    return tokenizer, model


def _build_prompt(tokenizer: AutoTokenizer, claim: str, evidence: str) -> str:
    system = (
        "You are an excellent fact-checker. Based on the article content, classify the following claim into one of the labels: "
        "'false', 'mixture', or 'true', and provide a detailed explanation."
        # "'false', 'mixture', 'unproven', or 'true', and provide a detailed explanation."
    )
    user = f"Claim: {claim}\nContext: {evidence}"

    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    return f"{system}\n\n{user}\nAssistant:"


def verify_claim(claim: str, evidence: str, max_new_tokens: int = 256) -> str:
    try:
        tokenizer, model = load_llama_model()
    except Exception as exc:
        # logger.exception("Failed to load LLaMA model: %s", exc)
        return (
            "Không thể tải mô hình LLaMA. Hãy kiểm tra dependencies (unsloth/peft/transformers/" 
            "bitsandbytes) và GPU trước khi chạy demo."
        )

    prompt = _build_prompt(tokenizer, claim, evidence)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
        )
    generated = output[0][inputs.input_ids.shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


if __name__ == "__main__":
    # Test nhanh
    # test_claim = "Trái đất phẳng."
    # test_evidence = "Các nhà khoa học đã chứng minh rằng Trái đất có hình cầu."
    # result = verify_claim(test_claim, test_evidence)
    # print("Result:", result)

    load_llama_model()  