"""Optional protein-language-model embeddings for MSAs (ProtT5).

Requires the `transformers` package (plus `sentencepiece`). The model loads on
first use, so importing this module is cheap.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

PROT_T5_MODEL = "Rostlab/prot_t5_xl_uniref50"


@lru_cache(maxsize=1)
def _load(model_name: str = PROT_T5_MODEL):
    from transformers import T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5EncoderModel.from_pretrained(model_name).eval()
    return tokenizer, model


@torch.no_grad()
def sequence_embedding(sequence: str, model_name: str = PROT_T5_MODEL) -> np.ndarray:
    """Mean-pooled per-residue embedding of one ungapped sequence."""
    tokenizer, model = _load(model_name)
    ids = tokenizer(" ".join(sequence.replace("-", "")), return_tensors="pt", add_special_tokens=True)
    hidden = model(**ids).last_hidden_state.squeeze(0)
    return hidden.mean(dim=0).numpy()


def msa_embedding(sequences: list[str], model_name: str = PROT_T5_MODEL) -> np.ndarray:
    """Concatenated mean and std of the sequence embeddings of an MSA."""
    emb = np.stack([sequence_embedding(s, model_name) for s in sequences])
    return np.concatenate([emb.mean(axis=0), emb.std(axis=0)])
