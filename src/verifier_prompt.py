from __future__ import annotations

from config import MAX_INPUT_CHARS


def build_verifier_user_prompt(question: str, context: str) -> str:
    context = context[:MAX_INPUT_CHARS]
    return (
        "Decide whether the evidence is sufficient to answer the question.\n"
        "Reply with only yes or no.\n\n"
        f"Evidence:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Is the evidence sufficient to answer the question?"
    )


def build_verifier_chat_text(tokenizer, question: str, context: str) -> str:
    user = build_verifier_user_prompt(question, context)
    messages = [
        {
            "role": "system",
            "content": "You are an evidence-sufficiency checker. Answer only yes or no.",
        },
        {"role": "user", "content": user},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return user + "\nAnswer:"
