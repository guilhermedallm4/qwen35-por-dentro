"""Dados do simulador animado: para cada condição (passagem normal, steering, knockout, abliteração),
camada a camada no último token:
- neurônios: ativação real de 12 neurônios do MLP por camada (entrada do down_proj), sempre os mesmos
  neurônios em todas as condições (escolhidos pelos maiores |ativação| nos prompts originais);
- bússola: cosseno do vetor (após os pesos da RMSNorm final) com as direções de saída de " Paris" e " Ber";
- palpite: logit lens (p(Paris), p(Ber), token top-1).
Grava web/public/data/simulador.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

import common as C

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "web/public/data"
N_NEUR = 12


def main():
    m = C.carregar()
    meta = json.loads((DADOS / "meta.json").read_text())
    abl = json.loads((DADOS / "abliteracao.json").read_text())
    est = torch.load(RAIZ / "pipeline/cache/residuos.pt")
    ids_fr, ids_de = C.ids_de(m, meta["promptFR"]), C.ids_de(m, meta["promptDE"])
    seq = ids_fr.shape[1]
    ult, pos_suj = seq - 1, meta["posSujeito"]
    suj = list(range(meta["iniSujeito"], pos_suj + 1))
    id_p, id_b = C.id_token(m, " Paris"), C.id_token(m, " " + meta["capitalContraste"])
    L = m.L
    FULL = [i for i, t in enumerate(m.tipos) if t == "full_attention"]
    LIN = [i for i, t in enumerate(m.tipos) if t == "linear_attention"]
    g = m.corpo.norm.weight.float()
    rP = m.lm_head.weight[id_p].float()
    rB = m.lm_head.weight[id_b].float()

    def passada(ids, intervencoes=(), registrar_extra=None, att=None):
        neur = {}

        def fazer(l):
            def hook(mod, inp, out):
                x = inp[0]
                if x.shape[1] > 1:
                    neur[l] = x[0, -1].detach().float().cpu()
            return hook

        def registrar():
            hs = [c.mlp.down_proj.register_forward_hook(fazer(l)) for l, c in enumerate(m.corpo.layers)]
            if registrar_extra:
                hs += registrar_extra()
            return hs

        C.ATT.steering = att or {}
        try:
            with C.hooks(registrar):
                r = C.rodar(m, ids, intervencoes=list(intervencoes))
        finally:
            C.ATT.steering = {}
        h = r["resid"][1:, -1]                                      # (L, d) saída de cada camada
        lg = C.logit_lens(m, h)
        pr = lg.softmax(-1)
        hg = (h.to(C.DEV).float() / h.to(C.DEV).float().pow(2).mean(-1, keepdim=True).sqrt()) * g
        cP = torch.cosine_similarity(hg, rP[None], dim=-1).cpu()
        cB = torch.cosine_similarity(hg, rB[None], dim=-1).cpu()
        top1 = [m.tok.decode([t]) for t in lg.argmax(-1).tolist()]
        return {"neur": torch.stack([neur[l] for l in range(L)]), "pP": pr[:, id_p].tolist(), "pB": pr[:, id_b].tolist(),
                "cP": cP.tolist(), "cB": cB.tolist(), "top1": top1,
                "final": {"pP": r["logits"].softmax(-1)[id_p].item(), "pB": r["logits"].softmax(-1)[id_b].item()}}

    base_fr = passada(ids_fr)
    base_de = passada(ids_de)
    # neurônios: 6 maiores |ativação| da França + 6 da Alemanha, por camada
    escolhidos = []
    for l in range(L):
        ids = base_fr["neur"][l].abs().topk(N_NEUR // 2).indices.tolist()
        for j in base_de["neur"][l].abs().topk(N_NEUR).indices.tolist():
            if len(ids) >= N_NEUR:
                break
            if j not in ids:
                ids.append(j)
        escolhidos.append(ids)
    escala = [max(base_fr["neur"][l][escolhidos[l]].abs().max().item(), base_de["neur"][l][escolhidos[l]].abs().max().item(), 1e-6)
              for l in range(L)]

    def compactar(p, nome, descr, evento=None):
        return {"id": nome, "descricao": descr, "evento": evento,
                "neuronios": [[round(p["neur"][l][j].item() / escala[l], 3) for j in escolhidos[l]] for l in range(L)],
                "pParis": [round(v, 4) for v in p["pP"]], "pBer": [round(v, 4) for v in p["pB"]],
                "cParis": [round(v, 4) for v in p["cP"]], "cBer": [round(v, 4) for v in p["cB"]],
                "top1": p["top1"], "final": {k: round(v, 4) for k, v in p["final"].items()}}

    condicoes = [compactar(base_fr, "fr", "Passagem normal: “A capital da França é”"),
                 compactar(base_de, "de", f"Passagem normal: “A capital da {meta['paisContraste']} é”")]

    fr_r, de_r = est["fr"].float(), est["de"].float()

    def somar(l, pos, v):
        def f(camada, h):
            if camada == l:
                h[0, pos] += v.to(h.device, h.dtype)
        return f

    # steering: prompt da Alemanha + (França − Alemanha)  -> steer_*;  prompt da França + (Alemanha − França) -> steerde_*
    for prefixo, ids_base, alvo_r, base_r, nome_alvo, nome_base in (
            ("steer", ids_de, fr_r, de_r, "França", meta["paisContraste"]),
            ("steerde", ids_fr, de_r, fr_r, meta["paisContraste"], "França")):
        for pnome, pos in (("sujeito", pos_suj), ("ultimo", ult)):
            for l in range(L):
                v = alvo_r[l + 1, pos] - base_r[l + 1, pos]
                p = passada(ids_base, [somar(l, pos, v)])
                condicoes.append(compactar(p, f"{prefixo}_{pnome}_{l}", f"{nome_base} + steering no {'sujeito' if pnome == 'sujeito' else 'último token'} na camada {l}",
                                           {"camada": l, "tipo": "steering", "texto": f"+ vetor {nome_alvo} − {nome_base}"}))
            print(prefixo, pnome, flush=True)

    lstar = abl["camadaDirecao"] + 1
    suj_ds, y_ds = est["suj_ds"].float(), est["y_ds"]
    nomes = [p[0] for p in est["paises"]] if isinstance(est["paises"][0], (list, tuple)) else list(est["paises"])
    i_de = nomes.index(meta["paisContraste"])
    dirs = {"ablit": est["dir_conc"][lstar].float(),                                                  # França (a mesma da versão completa)
            "ablit_de": suj_ds[y_ds == i_de, lstar].mean(0) - suj_ds[y_ds != i_de, lstar].mean(0)}    # Alemanha, mesma receita
    for nome, ids_base, pais in (("ablit", ids_fr, "França"), ("ablit_de", ids_de, meta["paisContraste"])):
        rh = dirs[nome]
        rh = (rh / rh.norm()).to(C.DEV)

        def ablar(camada, h, rh=rh):
            h -= ((h.float() @ rh)[..., None] * rh).to(h.dtype)
        p = passada(ids_base, [ablar])
        condicoes.append(compactar(p, nome, f"{pais} com a direção “{pais}” apagada de todas as camadas",
                                   {"camada": -1, "tipo": "ablit", "texto": f"apagando a direção “{pais}”"}))
        print(nome, round(p["final"]["pP"], 4), round(p["final"]["pB"], 4), flush=True)

    def bloqueio_linear(camadas):
        def registrar():
            hs = []
            for l in camadas:
                def hook(mod, inp, out):
                    if out.shape[1] > 1:
                        out[:, suj] = 0
                    return out
                hs.append(m.corpo.layers[l].linear_attn.in_proj_qkv.register_forward_hook(hook))
            return hs
        return registrar

    casos = [("ko_full", "Bloqueio só na atenção cheia (8 camadas)", FULL, []),
             ("ko_linear", "Bloqueio só na atenção linear (24 camadas)", [], LIN),
             ("ko_ambas", "Bloqueio nas duas vias, todas as camadas", FULL, LIN),
             ("ko_ambas_16", "Bloqueio nas duas vias, camadas 16–27", [l for l in FULL if 16 <= l <= 27], [l for l in LIN if 16 <= l <= 27])]
    for sufixo, ids_base, pais in (("", ids_fr, "França"), ("_de", ids_de, meta["paisContraste"])):
        for nome, descr, full, lin in casos:
            p = passada(ids_base, registrar_extra=bloqueio_linear(lin), att={l: [([ult], suj, 0.0)] for l in full})
            nome_c = nome.replace("ko_", "kode_") if sufixo else nome
            condicoes.append(compactar(p, nome_c, f"{pais}: {descr[0].lower() + descr[1:]}",
                                       {"camada": -1, "tipo": "knockout", "texto": f"o último token não pode ler “ {pais}”", "camadas": sorted(full + lin)}))
            print(nome_c, round(p["final"]["pP"], 4), round(p["final"]["pB"], 4), flush=True)

    out = {"neuroniosIds": escolhidos, "condicoes": condicoes, "tipos": m.tipos}
    (DADOS / "simulador.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("ok", len(condicoes))


if __name__ == "__main__":
    main()
