"""Loop de treino/validação multilabel com bf16, early stopping e checkpoint do melhor modelo."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data.augment import augment_train, preprocess_eval
from config import MONITORS
from engine.metrics import multilabel_metrics
from models.factory import freeze_backbone_norm, set_backbone_trainable


def _prep(x, y, device, size, train):
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    x = augment_train(x, size) if train else preprocess_eval(x, size)
    return x.contiguous(memory_format=torch.channels_last), y


@torch.no_grad()
def predict(fwd, loader, device, size, criterion=None, desc="eval"):
    """Retorna (probabilidades [N,C], rótulos [N,C], loss média) como numpy."""
    fwd.eval()
    probs, labels, total, n = [], [], 0.0, 0
    for x, y, *extra in tqdm(loader, desc=desc, leave=False):   # extra: [idade] com --embedd
        x, y = _prep(x, y, device, size, train=False)
        extra = [e.to(device, non_blocking=True) for e in extra]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = fwd(x, *extra)
        logits = logits.float()
        if criterion is not None:
            total += criterion(logits, y).item() * len(y)
            n += len(y)
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y.cpu())
    return (torch.cat(probs).numpy(), torch.cat(labels).numpy(), total / max(n, 1))


def fit(model, fwd, loaders, cfg, size, pos_weight, classes, out_dir):
    """Treina `model` (fwd = model ou versão compilada). Salva best.pt e history.json."""
    device = cfg.device
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    hist = {k: [] for k in ("train_loss", "val_loss", "val_auc", "val_bacc", "val_bacc_mc", "val_map", "lr")}
    mon_label, mon_hist, _ = MONITORS[cfg.monitor]
    best, best_ep, bad, ckpt = (-1.0, -1.0), 0, 0, os.path.join(out_dir, "best.pt")

    for ep in range(cfg.epochs):
        frozen = ep < cfg.freeze_epochs
        set_backbone_trainable(model, not frozen)
        model.train()
        if frozen:
            freeze_backbone_norm(model)  # sem isto, as estatísticas do BatchNorm mudariam mesmo congelado
        run, n = 0.0, 0
        bar = tqdm(loaders["train"], desc=f"ep {ep + 1}/{cfg.epochs}", leave=False)
        for x, y, *extra in bar:
            x, y = _prep(x, y, device, size, train=True)
            extra = [e.to(device, non_blocking=True) for e in extra]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = fwd(x, *extra)
            loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item() * len(y)
            n += len(y)
            bar.set_postfix(loss=f"{run / n:.4f}")
        sched.step()

        p, y, vloss = predict(fwd, loaders["val"], device, size, criterion, desc="val")
        vm = multilabel_metrics(y, p, 0.5, classes)  # médias entre classes (macro)
        auc, bacc = vm["auc"] if vm["auc"] is not None else 0.0, vm["balanced_accuracy"] or 0.0
        bacc_mc = vm["multiclass_bacc"] or 0.0  # acurácia balanceada multiclasse (argmax) na validação
        vmap = vm["map"] or 0.0
        for k, v in zip(hist, (run / max(n, 1), vloss, auc, bacc, bacc_mc, vmap, opt.param_groups[0]["lr"])):
            hist[k].append(float(v))
        print(f"ep {ep + 1:02d} | train {hist['train_loss'][-1]:.4f} | val {vloss:.4f} "
              f"| AUC macro {auc:.4f} | bAcc macro {bacc:.4f} | bAcc_mc {bacc_mc:.4f} | mAP {vmap:.4f}", end="")

        # Melhor época = maior valor da métrica monitorada; com outra que não a AUC, a AUC desempata.
        score = (hist[mon_hist][-1], auc if cfg.monitor != "auc" else 0.0)
        if score > best:
            best, best_ep, bad = score, ep + 1, 0
            torch.save(model.state_dict(), ckpt)
            print(" <--")  # checkpoint salvo nesta época
        else:
            print()
            bad += 1
            if bad >= cfg.patience:
                print(f"Early stopping na época {ep + 1}")
                break

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({**hist, "monitor": cfg.monitor, "best_epoch": best_ep}, f)  # só as listas são curvas
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return hist
