#!/usr/bin/env bash
# Gera um snapshot .html autossuficiente dos resultados (o mesmo que o botão "Salvar snapshot" do visualizador).
#
#   ./snapshot.sh                          # outputs/ -> isic2019_snapshot_AAAA-MM-DD_HHMM.html
#   ./snapshot.sh outros_resultados        # usa outra pasta de resultados
#   ./snapshot.sh outputs relatorio.html   # escolhe o nome do arquivo gerado
#
# Só precisa de python3 (biblioteca padrão).
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -gt 2 ]]; then
    echo "uso: $0 [pasta_outputs] [arquivo.html]"
    [[ $# -gt 2 ]] && exit 2
    exit 0
fi

project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
outputs="${1:-$project/outputs}"
dest="${2:-$project/isic2019_snapshot_$(date +%Y-%m-%d_%H%M).html}"

python3 - "$project/viewer/index.html" "$outputs" "$dest" <<'PY'
import base64
import json
import os
import sys
from datetime import datetime, timezone

template, outputs, dest = sys.argv[1:]
IMAGES = ("history.png", "roc.png", "confusion.png", "confusion_full.png")


def read_text(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


if not os.path.isdir(outputs):
    sys.exit(f"erro: pasta de resultados não encontrada: {outputs}")

# Mesmo formato que o visualizador grava (ver buildSnapshot em viewer/index.html).
files, models = {}, []


def put(name, value):
    if value is not None:
        files[name] = value


for name in ("summary.json", "split.json"):
    put(name, read_text(os.path.join(outputs, name)))

for m in sorted(os.listdir(outputs)):
    folder = os.path.join(outputs, m)
    if not any(os.path.isfile(os.path.join(folder, f)) for f in ("metrics.json", "history.json")):
        continue
    models.append(m)
    for name in ("metrics.json", "history.json", "summary.txt"):
        put(f"{m}/{name}", read_text(os.path.join(folder, name)))
    for name in IMAGES:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                put(f"{m}/{name}", "data:image/png;base64," + base64.b64encode(f.read()).decode())

if not models:
    sys.exit(f"erro: nenhum resultado (<modelo>/metrics.json ou history.json) em {outputs}")


def auc(m):
    try:
        return float(json.loads(files[f"{m}/metrics.json"])["test_youden"]["auc"])
    except (KeyError, TypeError, ValueError):
        return -1.0


models.sort(key=auc, reverse=True)

snapshot = {
    "label": os.path.basename(os.path.abspath(outputs)) + "/",
    "date": datetime.now(timezone.utc).isoformat(),
    "models": models,
    "files": files,
    # estado inicial da página (o botão grava o estado que está na tela; aqui é o padrão)
    "view": {"tab": "overview", "thr": "test_youden", "sort": {"key": "auc", "dir": -1},
             "curve": "val_auc", "current": models[0], "sel": models, "hidden": [], "open": [],
             "scrollY": 0, "barScroll": 0},
}
# "<" escapado para nenhum dado conseguir fechar a tag <script>
data = json.dumps(snapshot, ensure_ascii=False).replace("<", "\\u003c")

page = read_text(template)
if page is None or "<script>" not in page:
    sys.exit(f"erro: visualizador não encontrado ou inesperado: {template}")
page = page.replace("<script>", f'<script type="application/json" id="snapshot">{data}</script><script>', 1)

tmp = dest + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    f.write(page)
os.replace(tmp, dest)
print(f"snapshot salvo em {dest} ({len(models)} modelo(s), {os.path.getsize(dest) / 1e6:.1f} MB)")
PY
