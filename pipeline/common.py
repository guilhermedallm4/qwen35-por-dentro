"""Utilidades compartilhadas: carregar o Qwen3.5-9B, capturar o fluxo residual e manipular a atenção.

Convenções
- "camada l" = saída (resid_post) de model.layers[l], l = 0..31. O índice -1 é a saída do embedding.
- Todas as intervenções rodam só na passada que processa o prompt inteiro (seq > 1).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch
from transformers import AttentionInterface, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

MODELO = "Qwen/Qwen3.5-9B"
DEV = "cuda"


# ---------------------------------------------------------------------------
# Atenção instrumentada: captura os pesos e permite reescalar colunas (attention steering)
# ---------------------------------------------------------------------------
@dataclass
class EstadoAtencao:
    capturar: bool = False
    pesos: dict = field(default_factory=dict)          # layer_idx -> (heads, q, k) float32, cpu
    # steering: layer_idx -> lista de (posições_query, posições_key, fator)
    steering: dict = field(default_factory=dict)


ATT = EstadoAtencao()


def atencao_instrumentada(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = qm.repeat_kv(key, module.num_key_value_groups)
    value_states = qm.repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    w = torch.softmax(scores, dim=-1, dtype=torch.float32)
    li = module.layer_idx
    if w.shape[2] > 1 and li in ATT.steering:
        for qpos, kpos, fator in ATT.steering[li]:
            q_idx = torch.as_tensor(qpos, device=w.device, dtype=torch.long)
            k_idx = torch.as_tensor(kpos, device=w.device, dtype=torch.long)
            sub = w[:, :, q_idx, :]                                   # (b, h, nq, k)
            sub[..., k_idx] = sub[..., k_idx] * fator
            sub = sub / sub.sum(-1, keepdim=True).clamp_min(1e-12)    # renormaliza a linha
            w[:, :, q_idx, :] = sub
    if ATT.capturar and w.shape[2] > 1:
        ATT.pesos[li] = w[0].detach().float().cpu()
    w = w.to(query.dtype)
    out = torch.matmul(w, value_states).transpose(1, 2).contiguous()
    return out, w


AttentionInterface.register("instrumentada", atencao_instrumentada)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
@dataclass
class Modelo:
    tok: object
    lm: torch.nn.Module            # modelo completo (para generate)
    corpo: torch.nn.Module         # Qwen3_5TextModel (embed_tokens, layers, norm)
    lm_head: torch.nn.Module
    tipos: list                    # 'linear_attention' | 'full_attention' por camada

    @property
    def L(self):
        return len(self.corpo.layers)


def carregar() -> Modelo:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    tok = AutoTokenizer.from_pretrained(MODELO)
    kw = dict(dtype=torch.bfloat16, device_map=DEV, attn_implementation="instrumentada")
    try:
        lm = AutoModelForCausalLM.from_pretrained(MODELO, **kw)
        corpo = lm.model
    except Exception as e:  # checkpoint multimodal: usa a parte de texto
        print("CausalLM falhou, usando ImageTextToText:", repr(e)[:200])
        lm = AutoModelForImageTextToText.from_pretrained(MODELO, **kw)
        corpo = lm.model.language_model
    lm.eval()
    tipos = list(corpo.config.layer_types)
    return Modelo(tok=tok, lm=lm, corpo=corpo, lm_head=lm.lm_head, tipos=tipos)


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------
def _h(out):
    return out[0] if isinstance(out, tuple) else out


@contextlib.contextmanager
def hooks(handles_fn):
    handles = handles_fn()
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def rodar(m: Modelo, ids: torch.Tensor, intervencoes=None, capturar_componentes=False, atencao=False):
    """Uma passada. Devolve dict com:
    resid: (L+1, seq, d) float32 cpu — índice 0 = embedding, índice l+1 = saída da camada l
    logits: (seq, V) float32 da última posição apenas -> (V,)
    mixer/mlp: (L, seq, d) se capturar_componentes
    atencao: {layer: (h, q, k)} se atencao

    intervencoes: lista de funções f(camada, h) -> None que editam h in-place na saída da camada
                  (camada = -1 para o embedding).
    """
    intervencoes = intervencoes or []
    resid, mixer, mlp = {}, {}, {}

    def fazer_saida(l):
        def hook(module, inp, out):
            h = _h(out)
            if h.shape[1] > 1:
                for f in intervencoes:
                    f(l, h)
                resid[l] = h[0].detach().float().cpu()
            return out
        return hook

    def fazer_comp(dic, l):
        def hook(module, inp, out):
            h = _h(out)
            if h.shape[1] > 1:
                dic[l] = h[0].detach().float().cpu()
        return hook

    def registrar():
        hs = [m.corpo.embed_tokens.register_forward_hook(fazer_saida(-1))]
        for l, camada in enumerate(m.corpo.layers):
            hs.append(camada.register_forward_hook(fazer_saida(l)))
            if capturar_componentes:
                mix = camada.linear_attn if m.tipos[l] == "linear_attention" else camada.self_attn
                hs.append(mix.register_forward_hook(fazer_comp(mixer, l)))
                hs.append(camada.mlp.register_forward_hook(fazer_comp(mlp, l)))
        return hs

    ATT.capturar = atencao
    ATT.pesos = {}
    with hooks(registrar), torch.no_grad():
        out = m.lm(input_ids=ids.to(DEV), use_cache=False)
    ATT.capturar = False
    r = {
        "resid": torch.stack([resid[l] for l in range(-1, m.L)]),
        "logits": out.logits[0, -1].float().cpu(),
    }
    if capturar_componentes:
        r["mixer"] = torch.stack([mixer[l] for l in range(m.L)])
        r["mlp"] = torch.stack([mlp[l] for l in range(m.L)])
    if atencao:
        r["atencao"] = dict(ATT.pesos)
    return r


def gerar(m: Modelo, ids: torch.Tensor, intervencoes=None, n=8) -> str:
    """Geração gulosa; as intervenções valem só na passada do prompt."""
    intervencoes = intervencoes or []

    def fazer(l):
        def hook(module, inp, out):
            h = _h(out)
            if h.shape[1] > 1:
                for f in intervencoes:
                    f(l, h)
            return out
        return hook

    def registrar():
        hs = [m.corpo.embed_tokens.register_forward_hook(fazer(-1))]
        hs += [c.register_forward_hook(fazer(l)) for l, c in enumerate(m.corpo.layers)]
        return hs

    with hooks(registrar), torch.no_grad():
        out = m.lm.generate(input_ids=ids.to(DEV), max_new_tokens=n, do_sample=False,
                            pad_token_id=m.tok.eos_token_id)
    return m.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Leituras
# ---------------------------------------------------------------------------
def logit_lens(m: Modelo, h: torch.Tensor) -> torch.Tensor:
    """h: (..., d) float -> logits (..., V) float32. Aplica a RMSNorm final e a unembedding."""
    with torch.no_grad():
        x = h.to(DEV, torch.bfloat16)
        return m.lm_head(m.corpo.norm(x)).float()


def ids_de(m: Modelo, texto: str) -> torch.Tensor:
    return m.tok(texto, return_tensors="pt", add_special_tokens=True).input_ids


def tokens_de(m: Modelo, texto: str) -> list[str]:
    return [m.tok.decode([t]) for t in ids_de(m, texto)[0]]


def id_token(m: Modelo, texto: str) -> int:
    return m.tok(texto, add_special_tokens=False).input_ids[0]


def pos_ultimo(m: Modelo, prefixo: str) -> int:
    return ids_de(m, prefixo).shape[1] - 1
