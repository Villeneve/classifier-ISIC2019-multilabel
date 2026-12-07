"""Criação de modelos torchvision com cabeça de 1 logit (maligno)."""
import torch
import torch.nn as nn
import torchvision.models as tvm


def _last_linear(model):
    """Retorna (módulo_pai, nome_do_atributo, Linear) do último nn.Linear (a cabeça)."""
    # named_modules percorre na ordem de registro, então o último Linear da lista é a cabeça.
    name, linear = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    parent, _, attr = name.rpartition(".")
    return model.get_submodule(parent), attr, linear


def _drop_aux_heads(model, name):
    """Remove os classificadores auxiliares: assim o forward do treino retorna só os logits."""
    if name == "inception_v3":
        model.aux_logits, model.AuxLogits = False, None
    elif name == "googlenet":
        model.aux_logits, model.aux1, model.aux2 = False, None, None


class AgeFusionModel(nn.Module):
    """Imagem + idade: concatena as features do extrator com um embedding da idade.

    idade/100 [B,1] -> Linear(1,16) -> GELU -> Linear(16,32) -> GELU -> concat com as features [B,D]
    -> BatchNorm1d(D+32) -> Linear(D+32, 1)

    GELU não "morre" com uma entrada escalar sempre positiva, como pode ocorrer com ReLU. O BatchNorm depois
    da concatenação coloca as features do extrator (cuja escala varia entre arquiteturas) e as da idade na
    mesma escala, antes da camada de saída.
    """

    def __init__(self, backbone, in_features, age_dim=32):
        super().__init__()
        self.backbone = backbone  # modelo torchvision sem a última camada: devolve as features [B,D]
        self.age_mlp = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, age_dim), nn.GELU())
        self.norm = nn.BatchNorm1d(in_features + age_dim)
        self.head = nn.Linear(in_features + age_dim, 1)

    def forward(self, x, age):
        features = torch.cat([self.backbone(x), self.age_mlp(age)], dim=1)
        return self.head(self.norm(features))


def build_model(name, pretrained=True, embedd=False):
    weights = tvm.get_model_weights(name).DEFAULT if pretrained else None
    model = tvm.get_model(name, weights=weights)
    _drop_aux_heads(model, name)
    parent, attr, lin = _last_linear(model)
    if embedd:
        setattr(parent, attr, nn.Identity())
        return AgeFusionModel(model, lin.in_features)
    setattr(parent, attr, nn.Linear(lin.in_features, 1))
    return model


def set_backbone_trainable(model, trainable):
    """Congela/descongela tudo exceto a cabeça (último Linear; com idade, também age_mlp e norm)."""
    if isinstance(model, AgeFusionModel):
        heads = (model.age_mlp, model.norm, model.head)
    else:
        heads = (_last_linear(model)[2],)
    head_ids = {id(p) for h in heads for p in h.parameters()}
    for p in model.parameters():
        p.requires_grad = trainable or id(p) in head_ids
