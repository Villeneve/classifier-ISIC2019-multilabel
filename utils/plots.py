import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    ax[0].plot(ep, hist["train_loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(ep, hist["val_auc"], label="macro AUC")
    ax[1].plot(ep, hist["val_bacc"], label="macro bAcc one-vs-rest")
    if "val_bacc_mc" in hist:  # históricos antigos não têm
        ax[1].plot(ep, hist["val_bacc_mc"], label="multiclass bAcc")
    if "val_map" in hist:
        ax[1].plot(ep, hist["val_map"], label="mAP")
    ax[1].set(title="Validation", xlabel="epoch")
    ax[2].plot(ep, hist["lr"])
    ax[2].set(title="Learning rate", xlabel="epoch")
    for a in ax[:2]:
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc(curves, path, title="ROC"):
    """curves: {classe: (fpr, tpr, auc)}; uma curva por classe, com o AUC na legenda."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})" if np.isfinite(auc) else f"{name} (no data)")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(title=title, xlabel="1 - specificity", ylabel="sensitivity")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cms, path, title="Confusion matrices"):
    """cms: {classe: [[tn, fp], [fn, tp]]}; uma matriz 2x2 (ausente/presente) por classe."""
    n = len(cms)
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, cm) in zip(axes.ravel(), cms.items()):
        cm = np.asarray(cm)
        ax.axis("on")
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xticklabels=["no", "yes"], yticklabels=["no", "yes"])
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("actual", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_full_confusion(conf_thr, conf_argmax, classes, support, path, title="Full confusion matrix"):
    """Duas matrizes classe real x classe prevista, normalizadas pelo nº de imagens reais da classe, com as contagens escritas.

    conf_thr [C, C+1]: previsão pelo limiar de cada classe (última coluna = nenhuma classe).
    conf_argmax [C, C]: classe de maior probabilidade.
    support [C]: imagens reais de cada classe (denominador das porcentagens).
    """
    support = np.asarray(support)
    panels = [(np.asarray(conf_thr), list(classes) + ["none"], "Per-class thresholds (an image can have several predictions)"),
              (np.asarray(conf_argmax), list(classes), "Highest-probability class (one prediction per image)")]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for ax, (m, cols, sub) in zip(axes, panels):
        frac = m / np.maximum(support, 1)[:, None]  # % das imagens reais da classe
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]}\n{frac[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if frac[i, j] > 0.5 else "black")
        ax.set(title=sub, xticks=range(len(cols)), yticks=range(len(classes)), xticklabels=cols,
               yticklabels=classes, xlabel="predicted", ylabel="actual")
        ax.title.set_fontsize(10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(results, path, keys=("auc", "balanced_accuracy", "sensitivity", "specificity", "f1")):
    """results: {modelo: {métrica: valor}} (teste)."""
    names = list(results)
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(names)), 5))
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(names)) + i * w, [results[n][k] for n in names], w, label=k)
    ax.set_xticks(np.arange(len(names)) + 0.4 - w / 2)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set(ylim=(0, 1), title="Test set comparison (macro averages)")
    ax.legend(ncol=len(keys), fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
