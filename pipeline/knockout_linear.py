"""Knockout combinado: bloqueia a leitura do sujeito ('França') pelo último token
nas camadas de atenção cheia (peso de atenção = 0) e/ou nas de atenção linear (Gated DeltaNet:
zera o qkv do sujeito antes do conv1d, de modo que ele não escreve no estado recorrente nem vaza
pelo conv para o token seguinte). Como o último token é o único depois do sujeito, isso isola o sujeito.

Acrescenta a chave "knockoutCombinado" em web/public/data/atencao.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

import common as C

RAIZ = Path(__file__).resolve().parent.parent
ARQ = RAIZ / "web/public/data/atencao.json"


def main():
    m = C.carregar()
    meta = json.loads((RAIZ / "web/public/data/meta.json").read_text())
    ids = C.ids_de(m, meta["promptFR"])
    seq = ids.shape[1]
    suj = list(range(meta["iniSujeito"], meta["posSujeito"] + 1))
    id_paris = C.id_token(m, " Paris")
    FULL = [i for i, t in enumerate(m.tipos) if t == "full_attention"]
    LIN = [i for i, t in enumerate(m.tipos) if t == "linear_attention"]

    def rodar(full, lin):
        def registrar():
            hs = []
            for l in lin:
                def hook(mod, inp, out):
                    if out.shape[1] > 1:
                        out[:, suj] = 0
                    return out
                hs.append(m.corpo.layers[l].linear_attn.in_proj_qkv.register_forward_hook(hook))
            return hs
        C.ATT.steering = {l: [([seq - 1], suj, 0.0)] for l in full}
        try:
            with C.hooks(registrar):
                r = C.rodar(m, ids)
                lens = C.logit_lens(m, r["resid"][:, -1]).softmax(-1)[:, id_paris]
                with torch.no_grad():
                    out = m.lm.generate(input_ids=ids.to(C.DEV), max_new_tokens=8, do_sample=False,
                                        pad_token_id=m.tok.eos_token_id)
        finally:
            C.ATT.steering = {}
        pr = r["logits"].softmax(-1)
        top = pr.topk(5)
        return {"pParis": round(pr[id_paris].item(), 4),
                "top": [[m.tok.decode([t]), round(v.item(), 4)] for v, t in zip(top.values, top.indices)],
                "geracao": m.tok.decode(out[0, seq:], skip_special_tokens=True),
                "lens": [round(v, 4) for v in lens.tolist()]}

    janela = [l for l in range(16, 28)]
    casos = [
        ("nenhum", "Sem bloqueio", [], []),
        ("full", "Só atenção cheia (8 camadas)", FULL, []),
        ("linear", "Só atenção linear (24 camadas)", [], LIN),
        ("ambas", "As duas, em todas as camadas", FULL, LIN),
        ("ambas16_27", "As duas, só nas camadas 16–27", [l for l in FULL if l in janela], [l for l in LIN if l in janela]),
        ("ambas0_15", "As duas, só nas camadas 0–15", [l for l in FULL if l < 16], [l for l in LIN if l < 16]),
    ]
    res = []
    for chave, nome, full, lin in casos:
        r = rodar(full, lin)
        res.append({"id": chave, "nome": nome, "camadasFull": full, "camadasLinear": lin, **r})
        print(chave, r["pParis"], repr(r["geracao"]), r["top"][:3], flush=True)
    # bloqueio camada a camada (as duas vias), para achar onde a passagem acontece
    por_camada = []
    for l in range(m.L):
        r = rodar([l] if l in FULL else [], [l] if l in LIN else [])
        por_camada.append({"camada": l, "tipo": m.tipos[l], "pParis": r["pParis"]})
    # bloqueio a partir da camada l até o fim (as duas vias)
    a_partir = []
    for l in range(m.L):
        r = rodar([k for k in FULL if k >= l], [k for k in LIN if k >= l])
        a_partir.append({"camada": l, "pParis": r["pParis"]})
        print("a partir de", l, r["pParis"], flush=True)
    dado = json.loads(ARQ.read_text())
    dado["knockoutCombinado"] = {"casos": res, "porCamada": por_camada, "aPartirDe": a_partir}
    ARQ.write_text(json.dumps(dado, ensure_ascii=False, separators=(",", ":")))
    print("ok")


if __name__ == "__main__":
    main()
