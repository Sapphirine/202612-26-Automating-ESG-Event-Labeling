"""The student: an encoder with a linear classification head, and the batching it needs. Articles are cut to [model] max_length tokens and batched by length."""
import numpy as np
import torch
from huggingface_hub.utils import disable_progress_bars
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

DEVICE = "cuda"

hf_logging.set_verbosity_error()  # the load report (the new head is initialized, the pretraining head is dropped) is expected and would print at every load
hf_logging.disable_progress_bar()  # "Loading weights" of every load
disable_progress_bars()  # "Fetching files", "Download complete" and "Reconstruction complete" of the Hugging Face hub, also when the attention kernel is fetched; only the bars of training and prediction remain


def tokenizer(source: str):
    return AutoTokenizer.from_pretrained(source)


def encode(tok, texts: list[str], max_length: int, step: int = 512) -> list[list[int]]:
    """Token ids of every text, cut at the end to max_length."""
    ids: list[list[int]] = []
    for s in range(0, len(texts), step):
        ids += tok(texts[s:s + step], truncation=True, max_length=max_length)["input_ids"]
    return ids


def load(source: str, attention: str, dropout: float) -> torch.nn.Module:
    """The model from a Hugging Face repo (a new head with one output) or from a saved run, on the GPU, with the given attention kernel and dropout (active only in train mode)."""
    return AutoModelForSequenceClassification.from_pretrained(source, num_labels=1, attn_implementation=attention, embedding_dropout=dropout, attention_dropout=dropout,
                                                              mlp_dropout=dropout, classifier_dropout=dropout).to(DEVICE)


def micro_batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Positions grouped so that every group, padded to its longest member, has at most `budget` tokens; similar lengths go together."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and lengths[i] * (len(groups[-1]) + 1) <= budget:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def tensors(ids: list[list[int]], pad: int) -> dict[str, torch.Tensor]:
    """Input of a forward pass: the ids padded on the right and the mask of the real tokens, on the GPU."""
    n = max(len(x) for x in ids)
    x = torch.full((len(ids), n), pad, dtype=torch.long)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for i, row in enumerate(ids):
        x[i, :len(row)] = torch.tensor(row)
        m[i, :len(row)] = 1
    return {"input_ids": x.to(DEVICE), "attention_mask": m.to(DEVICE)}


@torch.no_grad()
def probabilities(net: torch.nn.Module, ids: list[list[int]], pad: int, budget: int, desc: str | None = None) -> np.ndarray:
    """The probability that each article carries ESG information, in the order of `ids`; with `desc`, a progress bar of that name."""
    net.eval()
    out = np.zeros(len(ids), dtype=np.float32)
    with tqdm(total=len(ids), desc=desc, unit="article", leave=False, disable=desc is None) as bar:
        for g in micro_batches([len(x) for x in ids], budget):
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = net(**tensors([ids[i] for i in g], pad)).logits.squeeze(-1)
            out[g] = torch.sigmoid(logits.float()).cpu().numpy()
            bar.update(len(g))
    return out
