from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    GENERATOR_MODEL,
    MAX_INPUT_CHARS,
    MAX_NEW_TOKENS_ANSWER,
)


class AnswerGenerator:
    def __init__(self, model_name: str = GENERATOR_MODEL):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float32
        if torch.cuda.is_available():
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def _chat(self, user_prompt: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer scientific questions using only the provided evidence. "
                    "Be concise. If the evidence does not contain the answer, say "
                    '"INSUFFICIENT".'
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return user_prompt + "\nAnswer:"

    @torch.inference_mode()
    def generate(self, question: str, context: str) -> str:
        context = context[:MAX_INPUT_CHARS]
        user_prompt = (
            f"Evidence:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the evidence above."
        )
        text = self._chat(user_prompt)
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        out = self.model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS_ANSWER,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen = out[0, enc["input_ids"].shape[-1] :]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()
