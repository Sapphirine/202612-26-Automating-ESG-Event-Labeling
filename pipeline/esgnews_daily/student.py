"""The prefilter: the student scores each article with the probability that it carries ESG information. The student is a folder saved with save_pretrained
(ModernBERT with a one-output head); the pipeline loads it with transformers alone and has no code of the project that trained it."""
import numpy as np

from .config import settings
from .models import Article

BUDGET = 16384  # tokens of a forward pass, padding included


def score(articles: list[Article]) -> np.ndarray:
    """The probability of each article, in the order of `articles`; the text is cut at max_length tokens."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(settings.student_dir)
    net = AutoModelForSequenceClassification.from_pretrained(settings.student_dir).to(device).eval()
    ids = tok([f"{a.title}\n\n{a.body}" for a in articles], truncation=True, max_length=settings.max_length)["input_ids"]
    out = np.zeros(len(ids), dtype=np.float32)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # similar lengths together, so that the padding is small
    groups: list[list[int]] = []
    for i in order:
        if groups and len(ids[i]) * (len(groups[-1]) + 1) <= BUDGET:
            groups[-1].append(i)
        else:
            groups.append([i])
    with torch.no_grad():
        for g in groups:
            n = max(len(ids[i]) for i in g)
            x = torch.full((len(g), n), tok.pad_token_id, dtype=torch.long)
            m = torch.zeros((len(g), n), dtype=torch.long)
            for r, i in enumerate(g):
                x[r, :len(ids[i])] = torch.tensor(ids[i])
                m[r, :len(ids[i])] = 1
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(input_ids=x.to(device), attention_mask=m.to(device)).logits.squeeze(-1)
            out[g] = torch.sigmoid(logits.float()).cpu().numpy()
    return out
