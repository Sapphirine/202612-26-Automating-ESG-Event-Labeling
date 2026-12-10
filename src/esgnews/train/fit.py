"""Train the student on the train split of a data set (the sample, or the Alpaca sample) and keep the epoch with the best average precision on the validation split.

  data/models/<name>/        the model and tokenizer of the best epoch
  data/models/<name>/fit.json  the data set, the settings and, per epoch, the training loss and the validation average precision

With `init`, training starts from the weights of a saved run (the student of another data set) instead of the pretrained encoder, and the result replaces that run unless another name is given.
The labels are the gate answers of the teacher; the loss is binary cross-entropy. A step takes `batch` articles, split into passes of at most `micro_tokens`
padded tokens whose gradients add up. Learning rate: linear rise over `warmup` of the steps, then linear fall to zero.
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ..paths import MODELS
from . import data, model
from .config import CFG, NAME
from .metrics import average_precision
from .predict import SOURCES, path

M, FT = CFG.model, CFG.fit


def fit(name: str | None, limit: int | None, redo: bool, source: str, init: str | None) -> None:
    name = name or init or (NAME if source == "sample" else f"{NAME}-{source}")
    if init and not (MODELS / init / "config.json").exists():
        raise SystemExit(f"{MODELS / init} not found; train it first: uv run esgnews train fit")
    out = MODELS / name
    if out.exists() and not redo and init != name:  # continuing a run under its own name replaces it by design
        raise SystemExit(f"{out} exists; give the run another --name, or use --redo to replace it")
    torch.manual_seed(FT.seed)
    rng = np.random.default_rng(FT.seed)
    tr, va = data.sample_examples("train", limit, source), data.sample_examples("val", limit, source)
    tok = model.tokenizer(M.repo)
    print(f"[fit] {name} on the {source} data set{f', starting from {init}' if init else ''}: {len(tr.text)} training and {len(va.text)} validation articles, {int(tr.y.sum())} and {int(va.y.sum())} with ESG information; tokenizing")
    t0 = time.time()
    ids_tr, ids_va = model.encode(tok, tr.text, M.max_length), model.encode(tok, va.text, M.max_length)
    cut = sum(len(x) >= M.max_length for x in ids_tr) / len(ids_tr)
    print(f"[fit] {cut:.0%} of the training articles are cut at {M.max_length} tokens  {int(time.time() - t0)}s")

    net = model.load(str(MODELS / init) if init else M.repo, M.attention, M.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=FT.lr, weight_decay=FT.weight_decay)
    per_epoch = math.ceil(len(ids_tr) / FT.batch)
    total, warm = FT.epochs * per_epoch, int(FT.warmup * FT.epochs * per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    y = torch.tensor(tr.y, dtype=torch.float32)
    lengths = [len(x) for x in ids_tr]
    pad = tok.pad_token_id
    history, best = [], -1.0

    for epoch in range(1, FT.epochs + 1):
        net.train()
        perm, loss_sum = rng.permutation(len(ids_tr)), 0.0
        bar = tqdm(total=len(perm), desc=f"epoch {epoch}/{FT.epochs}", unit="article")
        for s in range(0, len(perm), FT.batch):
            idx = perm[s:s + FT.batch]
            for g in model.micro_batches([lengths[i] for i in idx], FT.micro_tokens):
                sel = idx[g]
                with torch.autocast(model.DEVICE, dtype=torch.bfloat16):
                    logits = net(**model.tensors([ids_tr[i] for i in sel], pad)).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y[sel].to(model.DEVICE), reduction="sum") / len(idx)
                loss.backward()
                loss_sum += loss.item() * len(idx)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            bar.update(len(idx))
            bar.set_postfix(loss=f"{loss_sum / bar.n:.4f}")
        bar.close()
        ap = average_precision(va.y, model.probabilities(net, ids_va, pad, FT.eval_tokens, desc="validation"))
        history.append({"epoch": epoch, "train_loss": round(loss_sum / len(ids_tr), 4), "val_average_precision": round(ap, 4)})
        print(f"[fit] epoch {epoch}: training loss {history[-1]['train_loss']}, validation average precision {ap:.4f}, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB  {int(time.time() - t0)}s")
        if ap > best:
            best = ap
            net.save_pretrained(out)
            tok.save_pretrained(out)
    (out / "fit.json").write_text(json.dumps({"data": source, "init": init, "model": M.model_dump(), "fit": FT.model_dump(), "limit": limit, "epochs": history,
                                              "best_epoch": max(history, key=lambda h: h["val_average_precision"])["epoch"]}, indent=1))
    for s in SOURCES:  # predictions of an earlier model of this name
        path(name, s).unlink(missing_ok=True)
    (out / "check.json").unlink(missing_ok=True)  # and its threshold
    print(f"[fit] best validation average precision {best:.4f}; saved to {out}")
