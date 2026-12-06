# Qwen3.5 por dentro

Site interativo que mostra, para um exemplo concreto ("A capital da França é" → " Paris"), o que acontece
dentro do **Qwen3.5-9B** camada a camada: logit lens, sondas lineares, SAEs (Qwen-Scope), activation patching
(rastreamento de circuito), activation steering, attention steering e abliteração.

- `pipeline/`: scripts Python que rodam o modelo e extraem os dados (GPU).
- `web/`: site em React + TypeScript + Tailwind que visualiza os dados.

Em construção.
