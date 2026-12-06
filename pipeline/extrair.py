"""Roda todos os experimentos no Qwen3.5-9B e salva:
- web/public/data/*.json  (dados que o site lê)
- pipeline/cache/residuos.pt  (estados usados depois pelo passo dos SAEs)

Uso: python pipeline/extrair.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

import common as C

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "web/public/data"
CACHE = RAIZ / "pipeline/cache"
SAIDA.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

BASE = "A capital da Itália é Roma. A capital da Espanha é Madri. "

# (país, artigo, capital)
PAISES = [
    ("França", "da", "Paris"), ("Alemanha", "da", "Berlim"), ("Japão", "do", "Tóquio"),
    ("Portugal", "de", "Lisboa"), ("Rússia", "da", "Moscou"), ("Egito", "do", "Cairo"),
    ("Grécia", "da", "Atenas"), ("Inglaterra", "da", "Londres"), ("China", "da", "Pequim"),
    ("Argentina", "da", "Buenos Aires"), ("Peru", "do", "Lima"), ("Chile", "do", "Santiago"),
    ("Canadá", "do", "Ottawa"), ("Austrália", "da", "Camberra"), ("Índia", "da", "Nova Délhi"),
    ("Irlanda", "da", "Dublin"), ("Áustria", "da", "Viena"), ("Polônia", "da", "Varsóvia"),
    ("Noruega", "da", "Oslo"), ("Suécia", "da", "Estocolmo"), ("Turquia", "da", "Ancara"),
    ("Cuba", "de", "Havana"), ("Quênia", "do", "Nairóbi"), ("Hungria", "da", "Budapeste"),
    ("Tailândia", "da", "Bangkok"), ("Coreia do Sul", "da", "Seul"), ("México", "do", "Cidade do México"),
    ("Holanda", "da", "Amsterdã"),
]

# templates: (antes do país, depois do país). O primeiro é o exemplo principal (com few-shot).
TEMPLATES = [
    (BASE + "A capital {a} ", " é"),
    ("A capital {a} ", " é"),
    ("Qual é a capital {a} ", "? A capital é"),
    ("A sede do governo {a} ", " fica na cidade de"),
    ("Quem viaja para a capital {a} ", " conhece a cidade de"),
    ("Capital {a} ", ":"),
]
TREINO_T, TESTE_T = [0, 1, 2, 3], [4, 5]

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def r4(x, n=4):
    if isinstance(x, (list, tuple)):
        return [r4(v, n) for v in x]
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return round(float(x), n)


def salvar(nome, obj):
    (SAIDA / f"{nome}.json").write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    log("salvo", nome)


def main():
    m = C.carregar()
    L = m.L
    log("modelo carregado; camadas:", L, "tipos:", m.tipos.count("full_attention"), "full")
    FULL = [i for i, t in enumerate(m.tipos) if t == "full_attention"]

    # ------------------------------------------------------------------ prompts
    pr_fr = TEMPLATES[0][0].format(a="da") + "França" + TEMPLATES[0][1]
    toks_fr = C.tokens_de(m, pr_fr)
    ids_fr = C.ids_de(m, pr_fr)
    pos_suj_fr = C.pos_ultimo(m, TEMPLATES[0][0].format(a="da") + "França")
    ini_suj_fr = C.pos_ultimo(m, TEMPLATES[0][0].format(a="da").rstrip()) + 1

    # país de contraste: mesmo nº de tokens que o prompt da França (para patching posição a posição)
    contraste = None
    for p, a, cap in PAISES[1:]:
        pr = TEMPLATES[0][0].format(a=a) + p + TEMPLATES[0][1]
        ids = C.ids_de(m, pr)
        if ids.shape[1] == ids_fr.shape[1] and C.pos_ultimo(m, TEMPLATES[0][0].format(a=a) + p) == pos_suj_fr:
            contraste = (p, a, cap)
            break
    assert contraste, "nenhum país com o mesmo número de tokens"
    p_de, a_de, cap_de = contraste
    pr_de = TEMPLATES[0][0].format(a=a_de) + p_de + TEMPLATES[0][1]
    ids_de = C.ids_de(m, pr_de)
    toks_de = C.tokens_de(m, pr_de)
    log("contraste:", p_de, "| tokens FR:", list(enumerate(toks_fr)))

    id_paris = C.id_token(m, " Paris")
    id_cont = C.id_token(m, " " + cap_de)
    id_roma = C.id_token(m, " Roma")
    id_madri = C.id_token(m, " Madri")
    alvo_txt = {"paris": m.tok.decode([id_paris]), "contraste": m.tok.decode([id_cont]),
                "roma": m.tok.decode([id_roma])}
    log("alvos:", alvo_txt)

    W_U = m.lm_head.weight
    g = m.corpo.norm.weight.float()
    dir_ld = (g * (W_U[id_paris].float() - W_U[id_cont].float()))   # direção Paris − contraste (lida pela norma)

    def probs(logits):
        return logits.float().softmax(-1)

    def ld(logits):
        return (logits[id_paris] - logits[id_cont]).item()

    # ------------------------------------------------------------------ passadas base
    base_fr = C.rodar(m, ids_fr, capturar_componentes=True, atencao=True)
    base_de = C.rodar(m, ids_de, capturar_componentes=True, atencao=True)
    gen_fr = C.gerar(m, ids_fr)
    gen_de = C.gerar(m, ids_de)
    log("gerações:", repr(gen_fr), repr(gen_de))
    LD_FR, LD_DE = ld(base_fr["logits"]), ld(base_de["logits"])

    # ------------------------------------------------------------------ 1. logit lens
    def lente(resid, pos):
        lg = C.logit_lens(m, resid[:, pos])                    # (L+1, V)
        pr = lg.softmax(-1)
        out = []
        for i in range(lg.shape[0]):
            top = pr[i].topk(6)
            rank_p = int((lg[i] > lg[i, id_paris]).sum()) + 1
            rank_c = int((lg[i] > lg[i, id_cont]).sum()) + 1
            out.append({
                "top": [[m.tok.decode([t]), r4(v.item())] for v, t in zip(top.values, top.indices)],
                "pParis": r4(pr[i, id_paris].item(), 5), "pCont": r4(pr[i, id_cont].item(), 5),
                "rankParis": rank_p, "rankCont": rank_c,
                "ld": r4((lg[i, id_paris] - lg[i, id_cont]).item(), 3),
                "entropia": r4(-(pr[i] * pr[i].clamp_min(1e-12).log()).sum().item(), 3),
            })
        return out

    salvar("logit_lens", {
        "fr": {"ultimo": lente(base_fr["resid"], -1), "sujeito": lente(base_fr["resid"], pos_suj_fr)},
        "de": {"ultimo": lente(base_de["resid"], -1), "sujeito": lente(base_de["resid"], pos_suj_fr)},
    })

    # ------------------------------------------------------------------ 2. decomposição (DLA) e normas
    rms_final = base_fr["resid"][-1, -1].pow(2).mean().sqrt().item()
    d_ld = dir_ld.cpu() / rms_final
    comp = []
    for l in range(L):
        mix = base_fr["mixer"][l, -1]
        mlp = base_fr["mlp"][l, -1]
        comp.append({
            "camada": l, "tipo": m.tipos[l],
            "mixerDLA": r4((mix @ d_ld).item(), 3), "mlpDLA": r4((mlp @ d_ld).item(), 3),
            "mixerNorm": r4(mix.norm().item(), 2), "mlpNorm": r4(mlp.norm().item(), 2),
            "mixerSujDLA": r4((base_fr["mixer"][l, pos_suj_fr] @ d_ld).item(), 3),
            "mlpSujDLA": r4((base_fr["mlp"][l, pos_suj_fr] @ d_ld).item(), 3),
        })
    geo = []
    for i in range(L + 1):
        hf, hd = base_fr["resid"][i], base_de["resid"][i]
        geo.append({
            "camada": i - 1,
            "normaUlt": r4(hf[-1].norm().item(), 2), "normaSuj": r4(hf[pos_suj_fr].norm().item(), 2),
            "cosUlt": r4(torch.cosine_similarity(hf[-1], hd[-1], dim=0).item()),
            "cosSuj": r4(torch.cosine_similarity(hf[pos_suj_fr], hd[pos_suj_fr], dim=0).item()),
            "cosCamadaAnt": r4(torch.cosine_similarity(hf[-1], base_fr["resid"][max(i - 1, 0)][-1], dim=0).item()),
            "dlaAcum": r4((hf[-1] @ d_ld).item(), 3),
        })
    salvar("decomposicao", {"componentes": comp, "geometria": geo, "embDLA": r4((base_fr["resid"][0, -1] @ d_ld).item(), 3),
                            "rmsFinal": r4(rms_final, 3)})

    # ------------------------------------------------------------------ 3. dataset de países (sondas, PCA, abliteração)
    log("dataset de países…")
    ds = []   # dicts com resid nas posições sujeito/último
    for ti, (antes, depois) in enumerate(TEMPLATES):
        for ci, (p, a, cap) in enumerate(PAISES):
            pre = antes.format(a=a)
            pr = pre + p + depois
            ids = C.ids_de(m, pr)
            r = C.rodar(m, ids)
            ps = C.pos_ultimo(m, pre + p)
            ds.append({"t": ti, "c": ci, "suj": r["resid"][:, ps].to(torch.bfloat16),
                       "ult": r["resid"][:, -1].to(torch.bfloat16),
                       "pcap": probs(r["logits"])[C.id_token(m, " " + cap)].item()})
    log("dataset:", len(ds))
    suj_all = torch.stack([d["suj"] for d in ds]).float()     # (N, L+1, d)
    ult_all = torch.stack([d["ult"] for d in ds]).float()
    y_all = torch.tensor([d["c"] for d in ds])
    t_all = torch.tensor([d["t"] for d in ds])

    # 3a. sondas lineares (regressão logística multinomial por camada)
    def treinar_sonda(X, y, Xt, yt, n_cls, passos=300, wd=1e-2):
        mu, sd = X.mean(0), X.std(0) + 1e-4
        Xn, Xtn = ((X - mu) / sd).to(C.DEV), ((Xt - mu) / sd).to(C.DEV)
        y, yt = y.to(C.DEV), yt.to(C.DEV)
        W = torch.zeros(X.shape[1], n_cls, device=C.DEV, requires_grad=True)
        b = torch.zeros(n_cls, device=C.DEV, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=1e-2)
        for _ in range(passos):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Xn @ W + b, y) + wd * W.pow(2).sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = ((Xtn @ W + b).argmax(-1) == yt).float().mean().item()
            acc_tr = ((Xn @ W + b).argmax(-1) == y).float().mean().item()
        return acc, acc_tr, (W.detach() / sd.to(C.DEV)[:, None]).cpu()   # pesos no espaço original

    tr, te = torch.isin(t_all, torch.tensor(TREINO_T)), torch.isin(t_all, torch.tensor(TESTE_T))
    n_cls = len(PAISES)
    g_shuf = torch.Generator().manual_seed(0)
    y_shuf = y_all[torch.randperm(len(y_all), generator=g_shuf)]
    sondas = []
    dir_sonda_fr = {}
    for i in range(L + 1):
        linha = {"camada": i - 1}
        for nome, X in (("suj", suj_all), ("ult", ult_all)):
            acc, acc_tr, W = treinar_sonda(X[tr, i], y_all[tr], X[te, i], y_all[te], n_cls)
            acc_c, _, _ = treinar_sonda(X[tr, i], y_shuf[tr], X[te, i], y_shuf[te], n_cls)
            linha[nome] = r4(acc, 3)
            linha[nome + "Treino"] = r4(acc_tr, 3)
            linha[nome + "Controle"] = r4(acc_c, 3)
            if nome == "ult":
                w = W[:, 0]
                dir_sonda_fr[i] = w / w.norm()
        sondas.append(linha)
        if i % 8 == 0:
            log("sonda camada", i - 1, linha)
    # projeção das trajetórias FR/DE na direção "França" da sonda
    proj_sonda = [{"camada": i - 1,
                   "fr": r4((base_fr["resid"][i, -1] @ dir_sonda_fr[i]).item(), 3),
                   "de": r4((base_de["resid"][i, -1] @ dir_sonda_fr[i]).item(), 3),
                   "outros": r4((ult_all[(t_all == 0) & (y_all != 0), i] @ dir_sonda_fr[i]).mean().item(), 3)}
                  for i in range(L + 1)]

    # 3b. direção de conceito "França" (diff-in-means, sujeito) para steering de conceito e abliteração
    fr_mask, out_mask = (y_all == 0), (y_all != 0)
    dir_conc = {}
    for i in range(L + 1):
        d = suj_all[fr_mask, i].mean(0) - suj_all[out_mask, i].mean(0)
        dir_conc[i] = d

    # ------------------------------------------------------------------ 4. activation patching (rastreamento)
    log("patching…")
    seq = ids_fr.shape[1]

    def patch_resid(l, pos, fonte):
        def f(camada, h):
            if camada == l:
                h[0, pos] = fonte[l + 1, pos].to(h.device, h.dtype)
        return f

    def norm_ld(x):
        return (x - LD_DE) / (LD_FR - LD_DE)

    mapa = []
    for l in range(-1, L):
        linha = []
        for pos in range(seq):
            r = C.rodar(m, ids_de, intervencoes=[patch_resid(l, pos, base_fr["resid"])])
            linha.append(r4(norm_ld(ld(r["logits"])), 3))
        mapa.append(linha)
    log("patching resid ok")

    # patching de componentes (saída do misturador ou do MLP) na última posição e no sujeito
    def patch_comp(modulo_fn, l, pos, fonte):
        def registrar():
            def hook(mod, inp, out):
                h = C._h(out)
                if h.shape[1] > 1:
                    h[0, pos] = fonte[l, pos].to(h.device, h.dtype)
                return out
            return [modulo_fn(l).register_forward_hook(hook)]
        return registrar

    def mixer_de(l):
        c = m.corpo.layers[l]
        return c.linear_attn if m.tipos[l] == "linear_attention" else c.self_attn

    comp_patch = []
    for l in range(L):
        linha = {"camada": l, "tipo": m.tipos[l]}
        for nome, fn, fonte in (("mixer", mixer_de, base_fr["mixer"]), ("mlp", lambda k: m.corpo.layers[k].mlp, base_fr["mlp"])):
            for pnome, pos in (("Ult", seq - 1), ("Suj", pos_suj_fr)):
                with C.hooks(patch_comp(fn, l, pos, fonte)):
                    r = C.rodar(m, ids_de)
                linha[nome + pnome] = r4(norm_ld(ld(r["logits"])), 3)
        comp_patch.append(linha)
    log("patching componentes ok")

    # atenção (só camadas full): linha da última posição, por cabeça
    def att_ultimo(base):
        return {str(l): [[r4(v, 4) for v in base["atencao"][l][h, -1].tolist()] for h in range(base["atencao"][l].shape[0])]
                for l in FULL}

    salvar("patching", {
        "residuo": mapa, "componentes": comp_patch, "ldFR": r4(LD_FR, 3), "ldDE": r4(LD_DE, 3),
        "atencaoFR": att_ultimo(base_fr), "atencaoDE": att_ultimo(base_de),
    })

    # ------------------------------------------------------------------ 5. activation steering
    log("steering…")
    def somar(l, pos, vetor, alpha):
        def f(camada, h):
            if camada == l:
                if pos is None:
                    h[0] += alpha * vetor.to(h.device, h.dtype)
                else:
                    h[0, pos] += alpha * vetor.to(h.device, h.dtype)
        return f

    def resumo_trajetoria(r, ref_fr, ref_de):
        lg = C.logit_lens(m, r["resid"][:, -1])
        pr = lg.softmax(-1)
        return {
            "pParis": [r4(pr[i, id_paris].item(), 4) for i in range(L + 1)],
            "pCont": [r4(pr[i, id_cont].item(), 4) for i in range(L + 1)],
            "cosFR": [r4(torch.cosine_similarity(r["resid"][i, -1], ref_fr[i, -1], dim=0).item(), 4) for i in range(L + 1)],
            "cosDE": [r4(torch.cosine_similarity(r["resid"][i, -1], ref_de[i, -1], dim=0).item(), 4) for i in range(L + 1)],
            "projConc": [r4((r["resid"][i, pos_suj_fr] @ (dir_conc[i] / dir_conc[i].norm())).item(), 3) for i in range(L + 1)],
        }

    estados_extra = {}   # para os SAEs
    steering = {"patch": {}, "conceito": {}}
    alphas = [0.25, 0.5, 1.0, 1.5, 2.0]
    for pnome, pos in (("sujeito", pos_suj_fr), ("ultimo", seq - 1)):
        lista = []
        for l in range(L):
            v = base_fr["resid"][l + 1, pos] - base_de["resid"][l + 1, pos]
            r = C.rodar(m, ids_de, intervencoes=[somar(l, pos, v, 1.0)])
            pr = probs(r["logits"])
            gen = C.gerar(m, ids_de, intervencoes=[somar(l, pos, v, 1.0)])
            curva = []
            for a in alphas:
                ra = r if a == 1.0 else C.rodar(m, ids_de, intervencoes=[somar(l, pos, v, a)])
                pa = probs(ra["logits"])
                curva.append([a, r4(pa[id_paris].item(), 4), r4(pa[id_cont].item(), 4)])
            vtop = C.logit_lens(m, v[None])[0].topk(8).indices
            item = {"camada": l, "pParis": r4(pr[id_paris].item(), 4), "pCont": r4(pr[id_cont].item(), 4),
                    "geracao": gen, "normaVetor": r4(v.norm().item(), 2), "alphas": curva,
                    "vetorTokens": [m.tok.decode([t]) for t in vtop.tolist()],
                    "trajetoria": resumo_trajetoria(r, base_fr["resid"], base_de["resid"])}
            lista.append(item)
            estados_extra[f"steer_{pnome}_{l}"] = r["resid"][:, [pos_suj_fr, seq - 1]].to(torch.bfloat16)
        steering["patch"][pnome] = lista
        log("steering patch", pnome, "ok")
    # vetor de conceito (diff-in-means França vs outros países, no sujeito), somado em todas as posições
    escalas = [1.0, 2.0, 4.0]
    lista = []
    for l in range(L):
        d = dir_conc[l + 1]
        item = {"camada": l, "normaVetor": r4(d.norm().item(), 2), "escalas": []}
        for a in escalas:
            r = C.rodar(m, ids_de, intervencoes=[somar(l, None, d, a)])
            pr = probs(r["logits"])
            item["escalas"].append({"alpha": a, "pParis": r4(pr[id_paris].item(), 4), "pCont": r4(pr[id_cont].item(), 4),
                                    "geracao": C.gerar(m, ids_de, intervencoes=[somar(l, None, d, a)]) if a == 4.0 else None})
        vtop = C.logit_lens(m, d[None])[0].topk(8).indices
        item["vetorTokens"] = [m.tok.decode([t]) for t in vtop.tolist()]
        lista.append(item)
    steering["conceito"] = lista
    salvar("steering", steering)

    # ------------------------------------------------------------------ 6. attention steering
    log("attention steering…")
    suj_pos = list(range(ini_suj_fr, pos_suj_fr + 1))
    assert suj_pos, (ini_suj_fr, pos_suj_fr)
    roma_pos = [i for i, t in enumerate(toks_fr) if "Roma" in t]
    madri_pos = [i for i, t in enumerate(toks_fr) if "Mad" in t or t == "ri"][:2]

    def com_att(regras):
        C.ATT.steering = regras
        try:
            r = C.rodar(m, ids_fr, atencao=True)
            gen = C.gerar(m, ids_fr)
        finally:
            C.ATT.steering = {}
        pr = probs(r["logits"])
        return r, gen, {"pParis": r4(pr[id_paris].item(), 4), "pRoma": r4(pr[id_roma].item(), 4),
                        "pMadri": r4(pr[id_madri].item(), 4)}

    att = {"camadasFull": FULL, "posSujeito": suj_pos, "posRoma": roma_pos, "knockout": [], "amplificar": {}}
    # knockout da atenção última->sujeito, camada a camada e em todas
    for l in FULL + ["todas"]:
        camadas = FULL if l == "todas" else [l]
        r, gen, ps = com_att({c: [([seq - 1], suj_pos, 0.0)] for c in camadas})
        att["knockout"].append({"camada": l, **ps, "geracao": gen})
    # amplificação para o sujeito ou para "Roma", em todas as camadas full, da última posição
    fatores = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    for alvo_nome, kpos in (("sujeito", suj_pos), ("roma", roma_pos)):
        lista = []
        for fct in fatores:
            r, gen, ps = com_att({c: [([seq - 1], kpos, fct)] for c in FULL})
            lista.append({"fator": fct, **ps, "geracao": gen,
                          "atencao": {str(c): r4(r["atencao"][c][:, -1].mean(0).tolist(), 4) for c in FULL},
                          "lens": [r4(v, 4) for v in C.logit_lens(m, r["resid"][:, -1]).softmax(-1)[:, id_paris].tolist()]})
            if fct in (0.0, 8.0):
                estados_extra[f"att_{alvo_nome}_{fct}"] = r["resid"][:, [pos_suj_fr, seq - 1]].to(torch.bfloat16)
        att["amplificar"][alvo_nome] = lista
    salvar("atencao", att)

    # ------------------------------------------------------------------ 7. abliteração
    log("abliteração…")
    def ablar(rhat):
        rh = rhat.to(C.DEV)

        def f(camada, h):
            proj = (h.float() @ rh)[..., None] * rh
            h -= proj.to(h.dtype)
        return f

    idx_t0 = [k for k, d in enumerate(ds) if d["t"] == 0]
    def avaliar_paises(intervencoes):
        res = []
        for k in idx_t0:
            p, a, cap = PAISES[ds[k]["c"]]
            ids = C.ids_de(m, TEMPLATES[0][0].format(a=a) + p + TEMPLATES[0][1])
            r = C.rodar(m, ids, intervencoes=intervencoes)
            res.append(probs(r["logits"])[C.id_token(m, " " + cap)].item())
        return res

    base_paises = [ds[k]["pcap"] for k in idx_t0]
    varredura = []
    for l in range(0, L + 1, 2):
        rh = dir_conc[l] / dir_conc[l].norm()
        ps = avaliar_paises([ablar(rh)])
        varredura.append({"camada": l - 1, "pParis": r4(ps[0], 4),
                          "outros": r4(sum(ps[1:]) / len(ps[1:]), 4),
                          "outrosBase": r4(sum(base_paises[1:]) / len(base_paises[1:]), 4)})
        log("abl", l - 1, varredura[-1])
    # melhor camada: maior queda em Paris mantendo os outros >= 85% do original
    ok = [v for v in varredura if v["outros"] >= 0.85 * v["outrosBase"]] or varredura
    melhor = min(ok, key=lambda v: v["pParis"])
    l_star = melhor["camada"] + 1
    rh = dir_conc[l_star] / dir_conc[l_star].norm()
    r_abl = C.rodar(m, ids_fr, intervencoes=[ablar(rh)])
    gen_abl = C.gerar(m, ids_fr, intervencoes=[ablar(rh)])
    ps_abl = avaliar_paises([ablar(rh)])
    lg_abl = C.logit_lens(m, r_abl["resid"][:, -1]).softmax(-1)
    lg_base = C.logit_lens(m, base_fr["resid"][:, -1]).softmax(-1)
    top_abl = probs(r_abl["logits"]).topk(8)
    abl = {
        "camadaDirecao": l_star - 1, "varredura": varredura, "geracaoAntes": gen_fr, "geracaoDepois": gen_abl,
        "projAntes": [r4((base_fr["resid"][i, pos_suj_fr] @ rh).item(), 3) for i in range(L + 1)],
        "projDepois": [r4((r_abl["resid"][i, pos_suj_fr] @ rh).item(), 3) for i in range(L + 1)],
        "projUltAntes": [r4((base_fr["resid"][i, -1] @ rh).item(), 3) for i in range(L + 1)],
        "projUltDepois": [r4((r_abl["resid"][i, -1] @ rh).item(), 3) for i in range(L + 1)],
        "lensAntes": [r4(lg_base[i, id_paris].item(), 4) for i in range(L + 1)],
        "lensDepois": [r4(lg_abl[i, id_paris].item(), 4) for i in range(L + 1)],
        "topDepois": [[m.tok.decode([t]), r4(v.item())] for v, t in zip(top_abl.values, top_abl.indices)],
        "paises": [{"pais": PAISES[ds[k]["c"]][0], "capital": PAISES[ds[k]["c"]][2],
                    "antes": r4(base_paises[j], 4), "depois": r4(ps_abl[j], 4)} for j, k in enumerate(idx_t0)],
        "direcaoTokens": [m.tok.decode([t]) for t in C.logit_lens(m, dir_conc[l_star][None])[0].topk(10).indices.tolist()],
    }
    estados_extra["ablit"] = r_abl["resid"][:, [pos_suj_fr, seq - 1]].to(torch.bfloat16)
    salvar("abliteracao", abl)

    # ------------------------------------------------------------------ 8. PCA por camada (direção dos vetores)
    log("PCA…")
    pca = []
    L_STEER_PCA = 12      # injeção fixa (sujeito, camada 12); acompanhamos o último token camada a camada
    n_t = len(TEMPLATES)
    for i in range(L + 1):
        X = ult_all[:, i]                                              # (N, d)
        mu_t = torch.stack([X[t_all == t].mean(0) for t in range(n_t)])  # média de cada frase-modelo
        Xc = X - mu_t[t_all]                                           # remove o efeito da frase-modelo
        M = torch.stack([Xc[y_all == c].mean(0) for c in range(len(PAISES))])   # (28, d) média por país
        mu = M.mean(0)
        U, S, V = torch.pca_lowrank(M - mu, q=3, center=False)
        P = V[:, :2]
        var = (S[:2] ** 2 / (M - mu).pow(2).sum()).tolist()

        def proj(h, centro=mu_t[0]):
            return r4(((h - centro - mu) @ P).tolist(), 3)

        pca.append({"camada": i - 1, "var": r4(var, 3), "pontos": r4(((M - mu) @ P).tolist(), 3),
                    "fr": proj(base_fr["resid"][i, -1]), "de": proj(base_de["resid"][i, -1]),
                    "steerSuj": proj(estados_extra[f"steer_sujeito_{L_STEER_PCA}"].float()[i, 1]),
                    "ablit": proj(estados_extra["ablit"].float()[i, 1])})
    salvar("pca", {"paises": [p for p, _, _ in PAISES], "camadas": pca, "camadaSteer": L_STEER_PCA})

    # ------------------------------------------------------------------ meta
    salvar("meta", {
        "modelo": C.MODELO, "camadas": L, "tipos": m.tipos, "dModel": base_fr["resid"].shape[-1],
        "vocab": W_U.shape[0], "promptFR": pr_fr, "promptDE": pr_de, "paisContraste": p_de, "capitalContraste": cap_de,
        "tokensFR": toks_fr, "tokensDE": toks_de, "posSujeito": pos_suj_fr, "iniSujeito": ini_suj_fr,
        "alvos": alvo_txt, "geracaoFR": gen_fr, "geracaoDE": gen_de,
        "pParisFR": r4(probs(base_fr["logits"])[id_paris].item(), 4),
        "pContDE": r4(probs(base_de["logits"])[id_cont].item(), 4),
        "pParisDE": r4(probs(base_de["logits"])[id_paris].item(), 4),
        "pContFR": r4(probs(base_fr["logits"])[id_cont].item(), 4),
        "paises": [{"pais": p, "capital": c} for p, _, c in PAISES],
        "templates": [a.replace(BASE, "[few-shot] ") + "{país}" + d for a, d in TEMPLATES],
        "sondas": sondas, "projSonda": proj_sonda, "treino": TREINO_T, "teste": TESTE_T,
    })

    # ------------------------------------------------------------------ cache para os SAEs
    torch.save({
        "fr": base_fr["resid"].to(torch.bfloat16), "de": base_de["resid"].to(torch.bfloat16),
        "extra": estados_extra, "suj_ds": suj_all.to(torch.bfloat16), "y_ds": y_all, "t_ds": t_all,
        "dir_conc": torch.stack([dir_conc[i] for i in range(L + 1)]),
        "pos_suj": pos_suj_fr, "id_paris": id_paris, "id_cont": id_cont, "rms_final": rms_final,
        "melhor_steer": {}, "paises": [p for p, _, _ in PAISES],
    }, CACHE / "residuos.pt")
    log("fim")


if __name__ == "__main__":
    main()
