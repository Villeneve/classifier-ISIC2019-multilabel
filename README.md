# Classificador ISIC-2019 multilabel

Projeto em PyTorch para comparar arquiteturas (CNNs e ViT) na classificação **multilabel** do ISIC-2019: um único
modelo prevê, de uma vez, a presença de cada uma das 8 classes (`MEL NV BCC AK BKL DF VASC SCC`).

- **Saída:** 8 logits, um por classe, cada um passando por uma sigmoide independente (probabilidade da classe
  estar presente). Não há softmax, então as probabilidades não precisam somar 1 e uma imagem pode ter mais de uma
  classe ativa.
- **Rótulo:** vetor multi-hot lido direto das colunas do `GroundTruth.csv`. O ISIC-2019 original traz uma classe por
  imagem, então na prática quase todos os vetores têm um único 1; o código aceita mais de um.
- **Perda:** `BCEWithLogitsLoss` com `pos_weight` por classe (negativos / positivos de cada classe no treino).
- **Limiar:** um por classe (índice de Youden na validação), aplicado no teste.
- **Métrica monitorada (melhor época e early stopping):** escolhida por `--monitor` (padrão: bAcc multiclasse da
  validação; ver [Escolha da melhor época](#escolha-da-melhor-época---monitor)).

## Ambiente-alvo
RTX 5060 Ti 16 GB, Ubuntu 24.04, AMD FX-8320E, 32 GB RAM, Python 3.10.

```bash
# A RTX 5060 Ti (Blackwell, sm_120) exige PyTorch >= 2.7 com CUDA 12.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install torchinfo tqdm numpy matplotlib
```

## Dataset
O projeto usa os arquivos originais do ISIC-2019 em `ISIC-2019/` (link simbólico na raiz do projeto, ignorado pelo git):

```
ISIC-2019/train/ISIC_2019_Training_Input/*.jpg   + ISIC_2019_Training_GroundTruth.csv + ISIC_2019_Training_Metadata.csv
ISIC-2019/test/ISIC_2019_Test_Input/*.jpg        + ISIC_2019_Test_GroundTruth.csv
```
```bash
ln -s /caminho/real/da/pasta/ISIC-2019 ISIC-2019
```
(A pasta `pth/` e o `pth.7z` não são usados.)

**Tratamento dos dados**
- **Cache (1ª execução):** os JPEGs têm tamanhos variados. Cada um é decodificado uma vez (nvjpeg na GPU, por
  causa da CPU fraca), redimensionado (lado menor = 450, antialias) com recorte central quadrado e salvo em
  `cache/{train,test}_450.npy` (uint8 `[N,3,450,450]`, ~15 GB + ~5 GB, lido com mmap). As próximas execuções
  só leem o cache. `--rebuild-cache` refaz o cache uma única vez por execução (não a cada modelo).
- **Rótulo multilabel:** vetor multi-hot com as 8 classes, na ordem `MEL NV BCC AK BKL DF VASC SCC`.
- **Classes descartadas:** por padrão, só **UNK** (sem rótulo; ver [`--drop`](#descartar-classes---drop)).
- **Validação:** 15% do `train/`, separada **por lesão** (`lesion_id` do Metadata) para não vazar imagens da mesma
  lesão entre treino e validação, estratificada pela classe principal da lesão, seed fixa. O `test/` é usado só no teste final.
  Os ids de cada split ficam em `outputs/split.json`.

## GPU
Padrão: GPU **1** (RTX 5060 Ti). Use `--gpu 0` para a outra. O índice segue a ordem do `nvidia-smi`
(`CUDA_DEVICE_ORDER=PCI_BUS_ID` é definido em `main.py`) e o nome da GPU é impresso ao iniciar.

## Uso
```bash
# smoke test (pasta própria, para não substituir um resultado real)
python main.py --models resnet50 --epochs 1 --subset 200 --out-dir outputs/smoke

# modelos padrão (★ na tabela de arquiteturas)
python main.py

# todos os modelos disponíveis
python main.py --all

# só alguns
python main.py --models resnet18 swin_t

# apaga os resultados anteriores e treina do zero (combina com --all ou --models)
python main.py --clear --all
```

Opções úteis: `--gpu`, `--data-root`, `--models` ou `--all` (um ou outro), `--embedd`, `--clear`, `--out-dir`, `--epochs`, `--lr`, `--patience`, `--monitor`, `--freeze-epochs`, `--batch-size`,
`--img-size`, `--num-workers`, `--drop`, `--cache-dir`, `--rebuild-cache`, `--cache-ram` (cache inteiro na RAM, ~15 GB), `--compile`, `--no-pretrained`, `--seed`.

### Descartar classes (`--drop`)
Remove do treino, da validação **e do teste** as imagens que tenham alguma das classes indicadas (colunas do
`GroundTruth.csv`) e tira essas classes da saída do modelo (que passa a ter menos logits).
Aceita uma ou várias, sem diferenciar maiúsculas: `mel nv bcc ak bkl df vasc scc unk`.

```bash
python main.py                          # padrão: remove só unk (as 8 classes são previstas)
python main.py --drop ak                # remove unk e ak: o modelo prevê 7 classes
python main.py --drop ak df vasc        # remove unk, ak, df e vasc: 4 classes
```

- A lista passada **substitui** o padrão.
- **UNK é sempre removida**, pois não tem rótulo.
- Precisam sobrar ao menos 2 classes; senão o programa para antes de treinar (e antes de `--clear` apagar algo).
- Execuções com `--drop` diferentes usam conjuntos e saídas diferentes e não são comparáveis. O cache não precisa ser
  refeito.

### Escolha da melhor época (`--monitor`)
Define qual métrica **da validação** escolhe o checkpoint (`best.pt`) e conta a paciência do early stopping:

| Valor | Métrica |
|-------|---------|
| `bacc_mc` (padrão) | acurácia balanceada multiclasse (média da revocação por classe, previsão por argmax) |
| `auc` | AUC macro |
| `map` | mAP (média da precisão média por classe) |

```bash
python main.py --monitor bacc_mc     # padrão
python main.py --monitor auc         # comportamento das versões anteriores (AUC macro)
```

- Com `bacc_mc` ou `map`, a **AUC macro desempata**: uma época só vira a melhor se a métrica for maior ou, em
  empate, se a AUC for maior. Isso importa porque a bAcc multiclasse é discreta e empata com facilidade.
- A paciência (`--patience`) conta as épocas sem melhora **da métrica escolhida**.
- A validação não toca o teste: trocar o monitor não vaza informação do teste para a escolha.
- A bAcc multiclasse é mais ruidosa que a AUC nas classes raras (DF, VASC, SCC têm poucas dezenas de positivos na
  validação). Se o treino parar cedo demais ou escolher épocas instáveis, use `--monitor auc`.
- O monitor usado fica em `run.monitor` do `metrics.json` e em `monitor`/`best_epoch` do `history.json`; o
  visualizador mostra a melhor época e o valor da métrica correspondente. Modelos com monitores diferentes aparecem
  destacados em *Estatísticas do treinamento*, e os resultados deles não são diretamente comparáveis.
- A cada época o terminal mostra AUC macro, bAcc macro, bAcc multiclasse e mAP da validação, e as quatro são salvas
  em `history.json` (`val_auc`, `val_bacc`, `val_bacc_mc`, `val_map`).

### Idade como entrada extra (`--embedd`)
Com `--embedd`, o modelo recebe a imagem e a idade do paciente (`age_approx` dos `Metadata.csv` de treino **e de
teste**), dividida por 100:

```
imagem  -> extrator de features ----------------------------------> [D] --\
idade/100 -> Linear(1,16) -> GELU -> Linear(16,32) -> GELU ------> [32] ---> concat [D+32]
                                          -> BatchNorm1d(D+32) -> Linear(D+32, C)
```

```bash
python main.py --models resnet50 --embedd
```

- "Extrator" é o modelo sem a última camada linear. Em VGG, MobileNet etc., as camadas densas anteriores continuam
  nele.
- **GELU** é suave e não "morre" com uma entrada única e sempre positiva, como pode ocorrer com ReLU.
- **BatchNorm depois da concatenação:** a escala das features varia entre arquiteturas e difere da escala do ramo da
  idade; a normalização coloca tudo na mesma escala e evita pesos muito grandes na saída.
- **Idade ausente** recebe a mediana das idades do **treino** (a quantidade por split é impressa e salva).
- `--freeze-epochs` congela só o extrator; o ramo da idade, o BatchNorm da cabeça e a saída treinam desde o início.
- Os resultados vão para `outputs/<modelo>_embedd/`, então **não substituem** os do modelo só com imagem e aparecem
  lado a lado no visualizador.
- Sem `--embedd`, o treinamento é o mesmo de antes.

### Execuções acumuladas
Os resultados em `outputs/` são **mantidos entre execuções** (exceto com `--clear`). Cada execução escreve apenas
nos modelos pedidos:

- um modelo treinado de novo tem os arquivos de `outputs/<modelo>/` substituídos; as outras pastas não mudam;
- `summary.json` e `comparison.png` juntam as execuções anteriores com a atual e são atualizados ao fim de cada
  modelo, então uma interrupção preserva o que já terminou (rode de novo só os que faltaram);
- a tabela no terminal lista todos, marcando com `*` os treinados nesta execução.

Cuidados:
- Execuções com opções diferentes (`--drop`, `--subset`, `--seed`, `--epochs`...) aparecem lado a lado, mas podem não
  ser comparáveis. Para separar experimentos, use `--out-dir`.
- `split.json` descreve o split da última execução.
- Se um novo treino for interrompido, o `best.pt` daquele modelo pode já ser o novo enquanto as métricas ainda são
  as antigas; rode esse modelo de novo.
- Para remover um modelo, apague a pasta dele e o `summary.json` (que é reconstruído na próxima execução).

### Limpar os resultados (`--clear`)
`--clear` **apaga todo o conteúdo** da pasta de saída (`outputs/` ou a de `--out-dir`) e então treina. Não pede
confirmação e não tem volta: os checkpoints `best.pt` e subpastas como `outputs/smoke/` também são apagados.

- O cache de imagens (`cache/`) e o dataset não são tocados.
- Nada é apagado se a GPU for inválida ou a pasta do dataset não existir.
- A limpeza é recusada se a pasta contiver o projeto, o diretório atual, o dataset, o cache ou a pasta pessoal, ou
  se não for vazia e não tiver nenhum resultado do projeto (proteção contra um `--out-dir` errado).

## Estrutura
```
main.py              orquestra: summary, treino, teste e comparação por modelo
config.py            hiperparâmetros, modelos, tamanhos de entrada e batch por modelo
data/dataset.py      CSVs, cache uint8 dos JPEGs, rótulo multi-hot, split por lesão, DataLoaders, pos_weight por classe
data/augment.py      pré-processamento e augmentation em batch na GPU
models/factory.py    modelos torchvision com cabeça de C logits (um por classe)
engine/train.py      loop de treino/validação, early stopping, checkpoint
engine/metrics.py    AUC, AP, ROC, sensibilidade, especificidade, F1... por classe e médias macro (numpy)
utils/plots.py       curvas, ROC por classe, matrizes de confusão por classe, comparação
utils/results.py     junta os resultados de execuções anteriores em summary.json
utils/seed.py        reprodutibilidade
viewer/index.html    visualizador web dos resultados (ver seção abaixo)
snapshot.sh          gera o snapshot .html dos resultados pelo terminal
```

## Arquiteturas
Todos usam pesos ImageNet (exigem internet na primeira execução) e se escolhem com `--models`.
Sem `--models`, rodam os 7 modelos padrão (marcados com ★); com `--all`, rodam todos os 28 da tabela
(as variantes `_bn` contam separadamente).

Em **ordem ascendente de custo computacional** (GFLOPs por imagem, forward, na resolução que o projeto usa:
224 px, salvo indicação; valores aproximados da documentação do torchvision, com a cabeça original de 1000 classes):

| # | Modelo | GFLOPs | Parâmetros | Obs. |
|---|--------|-------:|-----------:|------|
| 1 | `shufflenet_v2_x1_0` | 0,14 | 2,3 M |  |
| 2 | `mobilenet_v3_large` ★ | 0,22 | 5,5 M |  |
| 3 | `efficientnet_b0` ★ | 0,39 | 5,3 M |  |
| 4 | `regnet_y_400mf` | 0,40 | 4,3 M |  |
| 5 | `googlenet` | 1,5 | 6,6 M | Inception v1 |
| 6 | `regnet_y_1_6gf` | 1,6 | 11,2 M |  |
| 7 | `resnet18` | 1,8 | 11,7 M |  |
| 8 | `efficientnet_b3` ★ | 1,8 | 12,2 M | 300 px |
| 9 | `densenet121` ★ | 2,8 | 8,0 M |  |
| 10 | `resnet34` | 3,7 | 21,8 M |  |
| 11 | `resnet50` ★ | 4,1 | 25,6 M |  |
| 12 | `resnext50_32x4d` | 4,2 | 25,0 M | convoluções agrupadas |
| 13 | `convnext_tiny` ★ | 4,5 | 28,6 M |  |
| 14 | `swin_t` | 4,5 | 28,3 M | transformer com atenção em janelas |
| 15 | `maxvit_t` | 5,6 | 30,9 M | híbrido convolução + atenção; exige 224 px |
| 16 | `inception_v3` | 5,7 | 27,2 M | 299 px; sem a cabeça auxiliar, fica menor |
| 17 | `swin_v2_t` | 5,9 | 28,4 M | 256 px |
| 18 | `vgg11` / `vgg11_bn` | 7,6 | 132,9 M |  |
| 19 | `efficientnet_v2_s` | 8,4 | 21,5 M | 384 px |
| 20 | `convnext_small` | 8,7 | 50,2 M |  |
| 21 | `vgg13` / `vgg13_bn` | 11,3 | 133,0 M |  |
| 22 | `vgg16` / `vgg16_bn` | 15,5 | 138,4 M |  |
| 23 | `vit_b_16` ★ | 17,6 | 86,6 M | exige 224 px |
| 24 | `vgg19` / `vgg19_bn` | 19,6 | 143,7 M |  |

As variantes `_bn` têm BatchNorm (treinam mais estável) e custo praticamente igual. GFLOPs não é tempo de
treino: VGG tem muitos parâmetros e usa bastante VRAM (batch padrão 32), e DenseNet/EfficientNet/ShuffleNet
costumam ser mais lentos do que seus GFLOPs sugerem. A ordem é uma referência, não um benchmark medido nesta
máquina. Os batches dos modelos maiores foram reduzidos por estimativa; se faltar VRAM, use `--batch-size`.

Em `inception_v3` e `googlenet`, os classificadores auxiliares são removidos. A **Xception não está disponível**:
o torchvision não a inclui.

## Visualizador de resultados (`viewer/index.html`)
Página única (sem dependências) para explorar o que o `main.py` gera em `outputs/`: tabela comparativa
ordenável, gráfico de barras por modelo (gerado dos `.json`, com métricas liga/desliga na legenda), curvas por época sobrepostas, detalhe por modelo (métricas, matriz de
confusão por classe, imagens `history/roc/confusion.png`, torchinfo), visualização dos `.json` e download de um
**JSON combinado** com métricas e histórico de todos os modelos.

No fim da Visão geral, **Estatísticas do treinamento** mostra o que não depende da arquitetura: classes usadas e
descartadas, tamanho dos splits, épocas, paciência, learning rate, otimizador, dispositivo etc. Esses dados vêm da
chave `run` de cada `metrics.json` (inclui, por split, quantas imagens há de cada classe). Se os modelos acumulados foram treinados com valores diferentes, cada valor
aparece destacado com os modelos que o usaram. Resultados gerados antes dessa chave existir precisam ser treinados
de novo para aparecer no bloco.

O botão **Salvar snapshot** gera um único `.html` com os dados e imagens carregados e a visão atual (aba, limiar,
métricas ligadas etc.). O arquivo abre em qualquer navegador, sem servidor nem a pasta `outputs/`.

Duas formas de abrir:
```bash
# 1) com servidor (carrega ../outputs/ sozinho); na raiz do projeto:
python -m http.server 8000     # depois abra http://localhost:8000/viewer/

# 2) sem servidor: abra viewer/index.html no navegador e clique em "Abrir pasta outputs"
```
Se o treino roda em outra máquina: `ssh -L 8000:localhost:8000 usuario@servidor`, rode o servidor lá e abra
`http://localhost:8000/viewer/` localmente (ou copie `outputs/` e use a forma 2).

### Snapshot pelo terminal (`snapshot.sh`)
Gera o mesmo `.html` autossuficiente sem abrir o navegador, útil no servidor depois do treino:

```bash
./snapshot.sh                          # outputs/ -> isic2019_snapshot_AAAA-MM-DD_HHMM.html
./snapshot.sh outputs/smoke            # outra pasta de resultados
./snapshot.sh outputs relatorio.html   # escolhe o nome do arquivo
```

Precisa apenas de `python3`. Como não há uma página aberta para copiar, o snapshot abre na visão padrão (Visão
geral, limiar de Youden, todas as métricas ligadas).

## Data augmentation
Implementada em `data/augment.py` (`augment_train`), roda na GPU, só no **treino**. Cada imagem do batch recebe
seus próprios valores aleatórios, sorteados de novo a cada época. `U(a, b)` = sorteio uniforme entre `a` e `b`.

Ordem de aplicação:

| # | Etapa | Valores | Probabilidade |
|---|-------|---------|--------------:|
| 1 | Conversão `uint8` → `float` | divisão por 255 (faixa 0–1) | sempre |
| 2 | Redimensionamento prévio | 450 → `int(1,15 × tamanho)` (ex.: 257 px para 224; 441 px para 384), bilinear com antialias | sempre |
| 3a | Flip horizontal | espelhamento | 50% |
| 3b | Rotação | ângulo `U(-180°, 180°)` | 100% |
| 3c | Zoom | fração do campo de visão mantida `U(0,7, 1,0)`, ou seja, zoom de 1,0× a ≈1,43× | 100% |
| 3d | Translação | `U(-0,1, 0,1)` em x e em y, em coordenadas de -1 a 1 (até ±5% do lado da imagem) | 100% |
| 4 | Brilho | `x · f`, com `f = U(0,8, 1,2)` | 100% |
| 5 | Contraste | `(x - m) · f + m`, com `m` = média da imagem (todos os canais) e `f = U(0,8, 1,2)` | 100% |
| 6 | Saturação | `(x - g) · f + g`, com `g` = média dos canais RGB em cada pixel e `f = U(0,8, 1,2)` | 100% |
| 7 | Recorte de valores | `clamp(0, 1)`, apenas aqui (não entre as etapas 4–6) | sempre |
| 8 | Normalização ImageNet | média `(0,485, 0,456, 0,406)`, desvio `(0,229, 0,224, 0,225)` | sempre |

- As etapas **3a–3d** formam **uma única transformação afim** (`affine_grid` + `grid_sample`), então há só uma
  interpolação: bilinear, com preenchimento por **reflexão** nas bordas. A saída já tem o tamanho de entrada do modelo.
- O flip é só horizontal; junto com a rotação livre, ele também cobre o espelhamento vertical.
- O tamanho de entrada é 224 px, exceto `swin_v2_t` (256), `inception_v3` (299), `efficientnet_b3` (300) e
  `efficientnet_v2_s` (384); `--img-size` altera.
- **Validação e teste** (`preprocess_eval`) não têm augmentation: divisão por 255 → redimensionamento direto para o
  tamanho do modelo (bilinear com antialias) → normalização ImageNet.
- Antes de tudo, o cache já deixou as imagens quadradas em 450 px (ver [Dataset](#dataset)); isso não é augmentation.
- Não são usados: mudança de matiz (hue), blur, ruído, random erasing, MixUp, CutMix nem test-time augmentation.

## Decisões de projeto
- **Saída de C logits** (C = classes usadas, 8 por padrão) com `BCEWithLogitsLoss(pos_weight)`, onde `pos_weight[c]`
  = negativos / positivos da classe `c` no treino, para o desbalanceamento. Classes raras (DF, VASC) recebem pesos
  altos; se o treino ficar instável, é o primeiro ponto a ajustar.
- **Augmentation na GPU**: a CPU do alvo é fraca; o DataLoader só entrega tensores uint8 e
  rotação, flip, zoom, brilho, contraste e saturação são aplicados por amostra no batch em `cuda`
  (detalhes em [Data augmentation](#data-augmentation)).
- **Velocidade/memória**: bf16, `channels_last`, `cudnn.benchmark`, `torch.compile` opcional.
- **Treino**: AdamW + CosineAnnealing, early stopping e melhor checkpoint pela métrica de `--monitor` (validação).
- **`--freeze-epochs`**: nessas épocas só a cabeça treina e os BatchNorm do extrator ficam em modo `eval` (as
  estatísticas dos pesos pré-treinados não mudam). O early stopping não leva o congelamento em conta.
- **Limiar**: um por classe, escolhido na validação (índice de Youden) e aplicado no teste; métricas em 0,5 também
  são salvas. Classe sem positivos (ou sem negativos) na validação usa 0,5.

### Por que `torch.autocast(..., enabled=device.type == "cuda")`?
O `autocast` executa as operações em precisão reduzida (aqui bfloat16) para ganhar velocidade e
economizar VRAM na GPU. O argumento `enabled` permite **usar o mesmo código em qualquer dispositivo**
sem `if/else` espalhados:

- Em `cuda`, `enabled=True` → bf16 ativo.
- Em `cpu` (ex.: teste de sintaxe/smoke test em máquina sem GPU), `enabled=False` → o `autocast` vira
  um no-op e tudo roda em float32. Sem isso, o autocast de CPU com bf16 funcionaria, mas costuma ser
  mais lento ou instável que fp32 puro, além de mudar a numérica entre os dois ambientes.

Como o `device` vem do `Config` (`cuda` se disponível, senão `cpu`), `enabled` faz a precisão mista
acontecer só onde compensa. Note que as losses e probabilidades são calculadas em float32 para estabilidade, e
bf16 não precisa de `GradScaler`. A **camada de saída** (`Fp32Linear`) roda em float32 mesmo dentro do autocast:
em bf16 os logits teriam só ~3 dígitos de precisão e gerariam muitos empates nas probabilidades (AUC, ROC e
limiar de Youden).

## Métricas
Cada classe é avaliada como um problema binário próprio (presente × ausente), com limiar próprio. O `metrics.json`
guarda, em `test_youden` e `test_0.5`:

- **Médias macro** (média simples entre as classes, nas mesmas chaves de antes): `auc`, `balanced_accuracy`,
  `sensitivity`, `specificity`, `precision`, `f1`, `accuracy` e `threshold`.
- **`multiclass_bacc`**: acurácia balanceada **multiclasse** (a do desafio ISIC): média, entre as classes, da fração
  de imagens da classe em que ela foi a de maior probabilidade (diagonal normalizada de `confusion_argmax`). Não usa
  limiares e tem chute 1/C, então é o número comparável com a literatura do ISIC-2019.
- **`balanced_accuracy`**: bAcc **um-contra-o-resto**: `(sensibilidade + especificidade) / 2` por classe, depois a
  média. A especificidade é alta quase sempre (7 de 8 classes são negativas em cada coluna), então ela fica acima da
  multiclasse e tem chute 0,5. Não compare com trabalhos que reportam a multiclasse.
- **`map`**: média da precisão média (AP) por classe.
- **`exact_match`**: fração de imagens com *todos* os rótulos previstos corretamente.
- **`hamming_loss`**: fração de pares (imagem, classe) previstos errado.
- **`per_class`**: para cada classe, as métricas acima, o `ap`, o `support` (positivos no teste), o limiar usado e a
  matriz de confusão `[[VN, FP], [FN, VP]]`.

Classes sem positivos (ou sem negativos) no conjunto avaliado ficam de fora das médias macro (valor `null` no JSON).

- **`confusion_thr`** e **`confusion_argmax`**: matrizes de confusão entre todas as classes (linha = classe real,
  coluna = classe prevista). Em `confusion_thr` [C, C+1], a previsão usa o limiar de cada classe, então uma imagem
  pode cair em várias colunas, e a última coluna conta as imagens sem nenhuma previsão. Em `confusion_argmax`
  [C, C], cada imagem conta só na classe de maior probabilidade.

**Por que a precisão e o exact match saem baixos com o limiar de Youden:** o Youden maximiza
`sensibilidade − (1 − especificidade)` e ignora a prevalência. Em classes raras ele escolhe um limiar baixo, que
acerta quase todos os positivos à custa de muitos falsos positivos, e a precisão cai. Como cada classe tem limiar
próprio, uma mesma imagem costuma passar do limiar de várias classes, o que reduz o `exact_match`. A acurácia macro
também fica alta porque a maioria dos pares (imagem, classe) é negativa; prefira a bAcc multiclasse, o AUC e o AP.
O `confusion_argmax` mostra o desempenho como num problema multiclasse.

## Saídas (`outputs/`)
```
split.json  summary.json  comparison.png
<modelo>/best.pt  history.json  history.png  metrics.json  roc.png  confusion.png  confusion_full.png  summary.txt
<modelo>_embedd/   os mesmos arquivos, para execuções com --embedd
```
`roc.png` traz uma curva ROC por classe, `confusion.png`, uma matriz 2×2 por classe e `confusion_full.png`, a matriz
completa classe real × classe prevista (limiar por classe e argmax, com contagens e porcentagens).
O `metrics.json` traz as métricas de teste, o número de parâmetros e a configuração do treino (`run`).

> Resultados de versões anteriores do projeto (classificação binária benigno × maligno) não são compatíveis: use
> `--clear` ou outro `--out-dir` para não misturá-los.
