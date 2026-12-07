# Qwen3.5 por dentro

**Site:** https://guilhermedallm4.github.io/qwen35-por-dentro/ (simulador com explicações)
**Versão completa:** https://guilhermedallm4.github.io/qwen35-por-dentro/completo/ (branch `versao-completa`, tag `v1-completa`)

Site interativo que mostra, com medições reais do **Qwen/Qwen3.5-9B**, como o modelo vai de
“A capital da França é” até “ Paris”, camada a camada. Ele junta técnicas de **leitura**
(logit lens, PCA/cosseno, sondas lineares, SAEs) e de **intervenção** (activation patching,
activation steering, attention steering/knockout, abliteração). Cada técnica vem com a fórmula
explicada.

No topo há um **simulador lúdico**: você escolhe a técnica (passagem normal, steering, bloqueio de
atenção, abliteração), aperta play e vê os neurônios do MLP acenderem camada a camada. Uma bússola
mostra para onde o vetor do fluxo residual aponta (Paris × Berlim), e um placar mostra o palpite do
modelo.

## Estrutura

```
pipeline/            extração em GPU (PyTorch + transformers)
  common.py          carregamento, hooks, atenção instrumentada, logit lens
  extrair.py         lens, decomposição, patching, steering, atenção, abliteração, PCA, sondas
  saes.py            SAEs Qwen-Scope por camada (baixa, usa e apaga cada checkpoint de 2,1 GB)
  knockout_linear.py bloqueio do sujeito nas camadas Gated DeltaNet
  simulador.py       dados do simulador animado (71 condições)
  rodar_tudo.sh      roda as quatro etapas em sequência
web/                 React 19 + TypeScript + Tailwind v4 + KaTeX (Vite)
  public/data/       JSONs gerados pelo pipeline (já versionados)
```

## Rodar o site

```bash
cd web
npm install
npm run dev      # desenvolvimento
npm run build    # gera web/dist (estático, base relativa)
```

## Regenerar os dados (precisa de GPU com ~24 GB)

```bash
bash pipeline/rodar_tudo.sh /caminho/para/python   # torch, transformers>=5, safetensors, huggingface_hub
```

Os logs ficam em `pipeline/logs/`; o cache de resíduos fica em `pipeline/cache/` (fora do git).

## Principais achados

- O logit lens só mostra “ Paris” no último token a partir da camada 23 (uma camada de atenção cheia).
- Até a camada ~17 a informação “França” mora no token do sujeito. Entre as camadas 18 e 25 ela é
  copiada para o último token: pico na atenção cheia 23 e na DeltaNet 25. Os MLPs 26 e 29
  escrevem “ Paris” no logit.
- Steering França−Alemanha funciona no sujeito até a camada 19 e no último token a partir da 20.
- Bloquear só a atenção cheia quase não muda nada (91,8%). A rota principal passa pelas camadas
  Gated DeltaNet (Paris cai para 21%).
- A abliteração da direção “França” derruba Paris de 95,5% para 0,05%. A maioria das outras
  capitais se mantém (mediana 90% → 89%).
