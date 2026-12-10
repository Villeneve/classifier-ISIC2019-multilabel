"""Compara arquiteturas na classificação multilabel (8 classes) do ISIC-2019.

Exemplos (dataset em ./ISIC-2019, GPU 1 por padrão; o cache de imagens é criado na 1ª execução):
    python main.py --models resnet50 --epochs 1 --subset 200   # smoke test
    python main.py                                             # modelos padrão
    python main.py --all                                       # todos os modelos disponíveis
    python main.py --gpu 0                                     # usa outra GPU
    python main.py --clear                                     # apaga outputs/ antes de treinar
    python main.py --drop ak df vasc                           # remove essas classes (padrão: unk)
    python main.py --embedd                                    # imagem + idade
"""
import argparse
import gc
import json
import os

# Faz o índice da GPU seguir a ordem do nvidia-smi (por padrão o PyTorch ordena pela mais rápida).
# Precisa ser definido antes de o CUDA ser inicializado.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import torch
from torchinfo import summary

from config import AVAILABLE_MODELS, DEFAULT_MODELS, DEFAULT_MONITOR, MONITORS, Config
from data.dataset import CLASSES, check_drop, kept_classes, make_loaders
from engine.metrics import class_thresholds, multilabel_metrics, roc_auc, roc_curve
from engine.train import fit, predict
from models.factory import build_model
from utils.plots import plot_comparison, plot_confusion, plot_full_confusion, plot_history, plot_roc
from utils.results import clear_results, merge_summary
from utils.seed import set_seed


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=Config.data_root)
    ap.add_argument("--gpu", type=int, default=Config.gpu, help="índice da GPU (padrão 1 = RTX 5060 Ti)")
    ap.add_argument("--out-dir", default=Config.out_dir)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=AVAILABLE_MODELS)
    which.add_argument("--all", action="store_true", help="treina todos os modelos disponíveis")
    ap.add_argument("--clear", action="store_true",
                    help="APAGA todos os resultados de --out-dir antes de treinar (sem confirmação)")
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--patience", type=int, default=Config.patience)
    ap.add_argument("--monitor", choices=list(MONITORS), default=DEFAULT_MONITOR,
                    help="métrica de validação que escolhe a melhor época (checkpoint e early stopping); "
                         "fora a auc, a AUC desempata. --monitor auc reproduz o comportamento anterior")
    ap.add_argument("--freeze-epochs", type=int, default=Config.freeze_epochs)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--img-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=Config.num_workers)
    ap.add_argument("--subset", type=int, default=0, help="N amostras por split (smoke test)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--cache-ram", action="store_true")
    ap.add_argument("--cache-dir", default=Config.cache_dir)
    ap.add_argument("--rebuild-cache", action="store_true", help="refaz o cache de imagens")
    ap.add_argument("--drop", nargs="*", type=str.upper, choices=[*CLASSES, "UNK"], default=Config().drop,
                    metavar="CLASSE",
                    help="classes (colunas do CSV) a remover, ex.: --drop ak df vasc. Substitui o padrão "
                         "(só unk); UNK é sempre removida. Opções: " + " ".join([*CLASSES, "UNK"]).lower())
    ap.add_argument("--embedd", action="store_true",
                    help="concatena a idade/100 (via MLP 1-16-32) às features antes da camada de saída")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=Config.seed)
    a = ap.parse_args()
    return Config(data_root=a.data_root, gpu=a.gpu, out_dir=a.out_dir,
                  models=list(AVAILABLE_MODELS) if a.all else a.models, pretrained=not a.no_pretrained,
                  epochs=a.epochs, lr=a.lr, patience=a.patience, monitor=a.monitor, freeze_epochs=a.freeze_epochs,
                  num_workers=a.num_workers, cache_ram=a.cache_ram, cache_dir=a.cache_dir, rebuild_cache=a.rebuild_cache, drop=sorted({"UNK", *a.drop}), subset=a.subset,
                  batch_size=a.batch_size, img_size=a.img_size, compile=a.compile, seed=a.seed, clear=a.clear,
                  embedd=a.embedd)


def run_info(cfg, counts, pos_weight):
    """Configuração do treino que não depende da arquitetura (exibida na Visão geral do visualizador)."""
    classes = kept_classes(cfg.drop)
    cuda = cfg.device.type == "cuda"
    return {
        "classes": classes,
        "classes_dropped": list(cfg.drop),
        "splits": {k: {"total": n, "per_class": dict(zip(classes, pos))} for k, (n, pos) in counts.items()},
        "pos_weight": dict(zip(classes, (round(w, 4) for w in pos_weight))),
        "val_frac": cfg.val_frac, "subset": cfg.subset, "cache_size": cfg.cache_size, "seed": cfg.seed,
        "epochs": cfg.epochs, "patience": cfg.patience, "freeze_epochs": cfg.freeze_epochs,
        "lr": cfg.lr, "weight_decay": cfg.weight_decay, "pretrained": cfg.pretrained,
        "batch_size_flag": cfg.batch_size, "img_size_flag": cfg.img_size,  # 0 = padrão de cada modelo
        "optimizer": "AdamW", "scheduler": "CosineAnnealingLR", "loss": "BCEWithLogitsLoss (pos_weight por classe)",
        "monitor": MONITORS[cfg.monitor][0] + " de validação" + ("" if cfg.monitor == "auc" else " (desempate: AUC macro)"),
        "monitor_key": cfg.monitor,
        "precision": "bf16" if cuda else "fp32", "compile": cfg.compile,
        "num_workers": cfg.num_workers, "cache_ram": cfg.cache_ram,
        "device": torch.cuda.get_device_name(cfg.device) if cuda else "CPU", "torch": torch.__version__,
    }


def run_model(name, cfg):
    label = cfg.run_name(name)
    out = os.path.join(cfg.out_dir, label)
    os.makedirs(out, exist_ok=True)
    device, size = cfg.device, cfg.size_for(name)
    classes = kept_classes(cfg.drop)
    set_seed(cfg.seed)

    loaders, pos_weight, counts = make_loaders(cfg, cfg.batch_for(name))
    cfg.rebuild_cache = False  # o cache é refeito só uma vez por execução, não a cada modelo
    print(f"\n=== {label} | size {size} | batch {cfg.batch_for(name)} | classes {' '.join(classes)}")
    print("pos_weight:", {c: round(w, 2) for c, w in zip(classes, pos_weight)})
    print("splits (n, positivos por classe):", counts)

    model = build_model(name, len(classes), cfg.pretrained, cfg.embedd).to(device)
    if cfg.embedd:  # duas entradas: imagem e idade
        info = summary(model, input_data=[torch.zeros(1, 3, size, size), torch.zeros(1, 1)], device=device,
                       verbose=0)
    else:
        info = summary(model, input_size=(1, 3, size, size), device=device, verbose=0)
    print(info)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(str(info))

    model = model.to(memory_format=torch.channels_last)
    fwd = torch.compile(model) if cfg.compile else model

    hist = fit(model, fwd, loaders, cfg, size, pos_weight, classes, out)
    plot_history(hist, os.path.join(out, "history.png"))

    # Um limiar por classe, escolhido na validação (Youden) e aplicado no teste.
    pv, yv, _ = predict(fwd, loaders["val"], device, size, desc="val")
    thrs = class_thresholds(yv, pv)
    pt, yt, _ = predict(fwd, loaders["test"], device, size, desc="test")
    res = {"test_youden": multilabel_metrics(yt, pt, thrs, classes),
           "test_0.5": multilabel_metrics(yt, pt, 0.5, classes),
           "params": info.total_params, "run": run_info(cfg, counts, pos_weight)}
    if cfg.embedd:
        res["run"].update(embedd=True, **loaders["train"].dataset.age_info)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)

    curves = {}
    for c, cname in enumerate(classes):
        fpr, tpr, _ = roc_curve(yt[:, c], pt[:, c])
        curves[cname] = (fpr, tpr, roc_auc(yt[:, c], pt[:, c]))
    plot_roc(curves, os.path.join(out, "roc.png"), f"ROC por classe - {label}")
    plot_confusion({c: m["confusion"] for c, m in res["test_youden"]["per_class"].items()},
                   os.path.join(out, "confusion.png"), f"{label} (limiar de Youden por classe)")

    ty = res["test_youden"]
    plot_full_confusion(ty["confusion_thr"], ty["confusion_argmax"], classes,
                        [m["support"] for m in ty["per_class"].values()],
                        os.path.join(out, "confusion_full.png"), f"{label} - matriz de confusão completa (teste)")

    del model, fwd, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    cfg = parse_args()
    check_drop(cfg.drop)  # antes de qualquer coisa (inclusive do --clear)
    torch.backends.cudnn.benchmark = True
    device = cfg.device
    if device.type == "cuda":
        torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"device: {device} ({name}) | torch {torch.__version__}")
    print("classes descartadas:", " ".join(cfg.drop), "| classes usadas:", " ".join(kept_classes(cfg.drop)))
    if cfg.clear:
        # Só apaga depois de validar a GPU e o dataset, para não perder resultados à toa.
        if not os.path.isdir(cfg.data_root):
            raise FileNotFoundError(f"dataset não encontrado em {cfg.data_root!r}; nada foi apagado")
        project = os.path.dirname(os.path.abspath(__file__))
        n = clear_results(cfg.out_dir, [*AVAILABLE_MODELS, *(f"{m}_embedd" for m in AVAILABLE_MODELS)],
                          protected=(project, os.getcwd(), cfg.data_root, cfg.cache_dir))
        print(f"--clear: {n} item(ns) removido(s) de {cfg.out_dir}")
    os.makedirs(cfg.out_dir, exist_ok=True)

    done = {}
    for name in cfg.models:
        done[cfg.run_name(name)] = run_model(name, cfg)
        # Resumo e gráfico incluem também as execuções anteriores que estão na pasta.
        table = {n: {k: v or 0.0 for k, v in r["test_youden"].items() if not isinstance(v, dict)}
                 for n, r in merge_summary(cfg.out_dir, done).items()}  # None (classe sem dados) -> 0
        plot_comparison(table, os.path.join(cfg.out_dir, "comparison.png"))

    print("\n* = treinado nesta execução (médias entre classes, limiar de Youden por classe)")
    print(f"{'modelo':30s} {'AUC':>6s} {'mAP':>6s} {'bAcc':>6s} {'bAccMC':>6s} {'Sens':>6s} {'Spec':>6s} {'F1':>6s}")
    for n, m in sorted(table.items(), key=lambda kv: -kv[1]["auc"]):
        print(f"{n + (' *' if n in done else ''):30s} {m['auc']:6.3f} {m.get('map', 0.0):6.3f} {m['balanced_accuracy']:6.3f} {m.get('multiclass_bacc', 0.0):6.3f} "
              f"{m['sensitivity']:6.3f} {m['specificity']:6.3f} {m['f1']:6.3f}")


if __name__ == "__main__":
    main()
