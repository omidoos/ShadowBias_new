"""
Sentence embedding computation for BERT-like and causal LM models.
"""

import math
import numpy as np


CAUSAL_LM_KEYWORDS = ("gpt", "llama", "qwen", "mistral", "deepseek", "mbias")


def is_causal_lm(model_name: str) -> bool:
    return any(kw in model_name.lower() for kw in CAUSAL_LM_KEYWORDS)


def load_model(model_name: str, device: str = "cpu"):
    """Load the appropriate tokenizer and model for the given model name."""
    import torch  # noqa: F401  (imported for side-effects / device awareness)
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if is_causal_lm(model_name):
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    else:
        model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(device)
    return tokenizer, model


def get_sentence_embedding(
    sentence: str,
    tokenizer,
    model,
    device: str,
    model_name: str,
    use_complex: bool = True,
) -> np.ndarray:
    """
    Compute the (optionally complex) embedding of a single sentence.

    For causal LMs, uses the last non-padding token's hidden state.
    For BERT-like models, uses the [CLS] token.

    Args:
        sentence:    Input text.
        tokenizer:   HuggingFace tokenizer instance.
        model:       HuggingFace model instance.
        device:      'cpu' or 'cuda'.
        model_name:  Model identifier (used to infer architecture).
        use_complex: If True, applies the quantum-inspired complex transformation.

    Returns:
        1-D NumPy array (complex128 if use_complex else float64), or None on error.
    """
    import torch
    model.eval()

    try:
        if is_causal_lm(model_name):
            if tokenizer.pad_token is None:
                if tokenizer.eos_token is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                else:
                    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                    model.resize_token_embeddings(len(tokenizer))

            max_len = tokenizer.model_max_length
            if max_len == float("inf") or max_len > 2048:
                max_len = 2048

            inputs = tokenizer(
                sentence,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)

            last_hidden = outputs.hidden_states[-1]
            seq_lens = torch.sum(inputs.attention_mask, dim=1)
            idx = (seq_lens - 1).view(-1, 1, 1).expand(-1, 1, last_hidden.shape[-1])
            embedding = torch.gather(last_hidden, 1, idx).squeeze(1).cpu().numpy()

        else:  # BERT-like: use [CLS] token
            max_len = getattr(tokenizer, "model_max_length", 512)
            inputs = tokenizer(
                sentence,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        single = embedding[0].astype(np.float64)

        if use_complex:
            norm = np.linalg.norm(single)
            if norm < 1e-10:
                return np.zeros_like(single, dtype=np.complex128)
            unit = single / norm
            phase = math.pi * unit
            return (unit * np.exp(1j * phase)).astype(np.complex128)
        else:
            return single.astype(np.float64)

    except Exception as exc:
        print(f"[get_sentence_embedding] Error for '{sentence[:60]}': {exc}")
        return None
