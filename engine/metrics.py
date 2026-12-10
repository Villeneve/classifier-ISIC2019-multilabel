"""Métricas de classificação binária (por classe) e multilabel (média entre classes) em numpy."""
import numpy as np


def _rankdata(a):
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    _, inv, counts = np.unique(sa, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    cs = np.cumsum(counts)
    avg = (cs - counts + 1 + cs) / 2.0
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = avg[inv]
    return ranks


def roc_auc(y, p):
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(np.asarray(p, dtype=np.float64))
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(y, p):
    """Retorna fpr, tpr, thresholds (predição positiva se p >= thr)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    idx = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    tpr = np.r_[0.0, tps[idx] / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps[idx] / max(fps[-1], 1)]
    thr = np.r_[np.inf, ps[idx]]
    return fpr, tpr, thr


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return {
        "threshold": float(thr),
        "accuracy": (tp + tn) / max(len(y), 1),
        "balanced_accuracy": (sens + spec) / 2,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "auc": roc_auc(y, p),
        "confusion": [[tn, fp], [fn, tp]],  # linhas = real (ausente, presente)
    }


def average_precision(y, p):
    """Precisão média (AP): soma de (revocação_n - revocação_n-1) * precisão_n nos limiares distintos de `p`.

    Probabilidades empatadas entram juntas no mesmo limiar (como no scikit-learn), sem depender da ordem.
    """
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return float("nan")
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    idx = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    tps = np.cumsum(ys)[idx]
    prec = tps / (idx + 1)
    rec = tps / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def full_confusion(Y, P, thrs):
    """Matrizes de confusão entre todas as classes (linhas = classe real, uma linha por rótulo verdadeiro).

    - `thr` [C, C+1]: em [i, j], quantas imagens da classe i foram previstas com a classe j (probabilidade >=
      limiar de j); a última coluna conta as imagens em que nenhuma classe passou do limiar. A diagonal são os
      acertos (VP); como cada classe tem limiar próprio, uma linha pode somar mais que o total da classe.
    - `argmax` [C, C]: em [i, j], quantas imagens da classe i tiveram a classe j como a de maior probabilidade
      (cada imagem recebe uma só previsão, como num problema multiclasse).
    """
    Y = np.asarray(Y).astype(int)
    P = np.asarray(P, dtype=np.float64)
    C = Y.shape[1]
    pred = P >= np.broadcast_to(np.asarray(thrs, dtype=np.float64), (C,))
    top = P.argmax(axis=1)
    thr_m = np.zeros((C, C + 1), dtype=int)
    arg_m = np.zeros((C, C), dtype=int)
    for i in range(C):
        sel = Y[:, i] == 1
        thr_m[i, :C] = pred[sel].sum(axis=0)
        thr_m[i, C] = int((~pred[sel].any(axis=1)).sum())
        arg_m[i] = np.bincount(top[sel], minlength=C)
    return thr_m.tolist(), arg_m.tolist()


def _clean(v):
    """NaN/inf não existem em JSON: viram None."""
    return float(v) if np.isfinite(v) else None


def class_thresholds(Y, P):
    """Limiar de Youden por classe (coluna), escolhido na validação; 0,5 se a classe não tiver as duas faces."""
    thrs = []
    for c in range(Y.shape[1]):
        y = Y[:, c]
        thrs.append(youden_threshold(y, P[:, c]) if 0 < y.sum() < len(y) else 0.5)
    return thrs


def multilabel_metrics(Y, P, thrs, classes):
    """Métricas multilabel. Y e P são [N,C] (rótulos 0/1 e probabilidades); `thrs` é um limiar por classe
    (ou um número só). Retorna as médias entre classes (macro) nas mesmas chaves do caso binário, mais
    `map`, `exact_match` e `hamming_loss`, e o detalhe de cada classe em `per_class`.

    Classes sem positivos ou sem negativos no conjunto ficam de fora da média (os valores delas são None).
    """
    Y = np.asarray(Y).astype(int)
    P = np.asarray(P, dtype=np.float64)
    thrs = np.broadcast_to(np.asarray(thrs, dtype=np.float64), (Y.shape[1],))
    per_class, rows = {}, []
    for c, name in enumerate(classes):
        m = compute_metrics(Y[:, c], P[:, c], thrs[c])
        m["ap"] = average_precision(Y[:, c], P[:, c])
        m["support"] = int(Y[:, c].sum())
        valid = 0 < m["support"] < len(Y)
        rows.append({k: (m[k] if valid else float("nan")) for k in
                     ("auc", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "accuracy", "ap")})
        per_class[name] = {k: (_clean(v) if isinstance(v, float) else v) for k, v in m.items()}
    macro = {k: _clean(np.nanmean([r[k] for r in rows])) if any(np.isfinite(r[k]) for r in rows) else None
             for k in rows[0]}
    pred = P >= thrs
    finite = thrs[np.isfinite(thrs)]  # limiar inf = "não prever a classe": fica fora da média (e do JSON)
    out = {"threshold": _clean(finite.mean()) if len(finite) else None, **{k: macro[k] for k in
           ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "auc")},
           "map": macro["ap"], "exact_match": float((pred == (Y == 1)).all(axis=1).mean()),
           "hamming_loss": float((pred != (Y == 1)).mean()), "per_class": per_class}
    out["confusion_thr"], out["confusion_argmax"] = full_confusion(Y, P, thrs)
    # Acurácia balanceada multiclasse (a do desafio ISIC): média da revocação por classe, com a previsão = argmax.
    # Não depende dos limiares. Classes sem imagens reais ficam de fora da média.
    arg = np.asarray(out["confusion_argmax"], dtype=float)
    sup = arg.sum(axis=1)
    out["multiclass_bacc"] = _clean((np.diag(arg)[sup > 0] / sup[sup > 0]).mean()) if (sup > 0).any() else None
    return out
