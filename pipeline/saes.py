"""Passo dos SAEs (Qwen-Scope, Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50, TopK k=50, resid_post).

Para cada camada: baixa layer{l}.sae.pt (2,1 GB), codifica os estados salvos por extrair.py,
grava web/public/data/sae/layer_{l}.json e apaga o checkpoint. Retomável.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

import common as C

REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50"
K = 50
RAIZ = Path(__file__).resolve().parent.parent
CACHE = RAIZ / "pipeline/cache"
TMP = CACHE / "sae_tmp"
SAIDA = RAIZ / "web/public/data/sae"
SAIDA.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def r(x, n=3):
    return [round(float(v), n) for v in x] if isinstance(x, (list, tuple)) else round(float(x), n)


def main():
    est = torch.load(CACHE / "residuos.pt")
    m = C.carregar()
    tok = m.tok
    pos_suj = est["pos_suj"]
    id_p, id_c = est["id_paris"], est["id_cont"]
    g = m.corpo.norm.weight.float()
    d_ld = (g * (m.lm_head.weight[id_p].float() - m.lm_head.weight[id_c].float())) / est["rms_final"]
    y, t = est["y_ds"], est["t_ds"]
    paises = est["paises"]
    condicoes = {k: v for k, v in est["extra"].items()}   # (L+1, 2, d) nas posições [sujeito, último]

    def rotulos(dec_cols):     # dec_cols: (n, d)
        idx = C.logit_lens(m, dec_cols).topk(6, dim=-1).indices.tolist()
        return [[tok.decode([i]) for i in linha] for linha in idx]

    for l in range(32):
        out = SAIDA / f"layer_{l}.json"
        if out.exists():
            log("já existe", l)
            continue
        p = hf_hub_download(REPO, f"layer{l}.sae.pt", local_dir=TMP)
        sd = torch.load(p, map_location="cpu")
        W_enc = sd["W_enc"].to(C.DEV)                     # (F, d)
        b_enc = sd["b_enc"].to(C.DEV)
        W_dec = sd["W_dec"].to(C.DEV)                     # (d, F)
        b_dec = sd["b_dec"].to(C.DEV)
        del sd

        def enc(x):
            pre = x.to(C.DEV).float() @ W_enc.T + b_enc
            v, i = pre.topk(K, dim=-1)
            f = torch.zeros_like(pre)
            f.scatter_(-1, i, v)
            return f

        def dec(f):
            return f @ W_dec.T + b_dec

        i = l + 1
        x_fr, x_de = est["fr"][i].float(), est["de"][i].float()
        f_fr, f_de = enc(x_fr), enc(x_de)
        validas = torch.arange(1, x_fr.shape[0])
        xh = dec(f_fr).cpu()
        cos = torch.cosine_similarity(x_fr[validas], xh[validas], dim=-1)
        res = (x_fr[validas] - xh[validas]).pow(2).sum()
        tot = (x_fr[validas] - x_fr[validas].mean(0)).pow(2).sum()

        # dataset: seletividade por país na posição do sujeito
        f_ds = enc(est["suj_ds"][:, i].float())          # (N, F)
        media_pais = torch.stack([f_ds[y == c].mean(0) for c in range(len(paises))])   # (P, F)
        selet = media_pais[0] - media_pais[1:].mean(0)

        dla_ult = f_fr[-1] * (W_dec.T @ d_ld.to(C.DEV))
        escolhas = {
            "prompt": f_fr[1:].max(0).values.topk(12).indices,
            "ultimo": f_fr[-1].topk(10).indices,
            "sujeito": f_fr[pos_suj].topk(10).indices,
            "dla": dla_ult.topk(8).indices,
            "franca": selet.topk(6).indices,
        }
        ids = []
        for v in escolhas.values():
            for j in v.tolist():
                if j not in ids:
                    ids.append(j)
        ids_t = torch.tensor(ids, device=C.DEV)
        labs = rotulos(W_dec[:, ids_t].T)

        # vetores de steering decompostos em direções do dicionário (cosseno com as colunas do decoder)
        Wn = W_dec / W_dec.norm(dim=0, keepdim=True)
        def decompor(v):
            c = (v.to(C.DEV).float() / v.norm()) @ Wn
            top = c.topk(6)
            return [{"id": int(j), "cos": r(s.item()), "tokens": lab}
                    for j, s, lab in zip(top.indices.tolist(), top.values, rotulos(W_dec[:, top.indices].T))]
        v_suj = x_fr[pos_suj] - x_de[pos_suj]
        v_ult = x_fr[-1] - x_de[-1]
        decomp = {"patchSujeito": decompor(v_suj), "patchUltimo": decompor(v_ult),
                  "conceito": decompor(est["dir_conc"][i].float())}

        cond_acts = {}
        for nome, xs in condicoes.items():
            fc = enc(xs[i].float())                       # (2, F)
            cond_acts[nome] = fc[:, ids_t].T.cpu()        # (n, 2)

        feats = []
        for k, j in enumerate(ids):
            feats.append({
                "id": j, "tokens": labs[k],
                "por": [nome for nome, v in escolhas.items() if j in v.tolist()],
                "fr": r(f_fr[:, j].tolist(), 2), "de": r(f_de[:, j].tolist(), 2),
                "dla": r(dla_ult[j].item(), 3),
                "paises": r(media_pais[:, j].tolist(), 2),
                "cond": {nome: r(v[k].tolist(), 2) for nome, v in cond_acts.items()},
            })
        dado = {
            "camada": l, "cos": r(cos.mean().item(), 4), "fve": r(1 - (res / tot).item(), 4),
            "l0": K, "features": feats, "decomposicao": decomp,
            "ativasUltimo": int((f_fr[-1] > 0).sum()),
        }
        out.write_text(json.dumps(dado, ensure_ascii=False, separators=(",", ":")))
        del W_enc, W_dec, b_enc, b_dec, f_ds
        torch.cuda.empty_cache()
        shutil.rmtree(TMP, ignore_errors=True)
        log(f"camada {l}: cos={dado['cos']} fve={dado['fve']} feats={len(feats)} | dla top:",
            [(f["id"], f["tokens"][:3], f["dla"]) for f in sorted(feats, key=lambda f: -f["dla"])[:2]])
    log("fim")


if __name__ == "__main__":
    main()
