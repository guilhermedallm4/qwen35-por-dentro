import { useState } from 'react'
import type { Props } from './App'
import { BarrasDiv, MapaCalor, rampa } from './charts'
import { fmtTok, num, pct } from './data'
import { Cartao, Formula, Nota, Secao, Seg } from './ui'
import { MapaLinha } from './mapaLinha'

export function SecaoCircuito({ d, camada, setCamada }: Props) {
  const m = d.meta
  const toks = m.tokensFR
  const P = d.patching
  const comp = P.componentes
  const dla = d.dec.componentes
  const full = d.atencao.camadasFull
  const fullPerto = full.reduce((a, b) => (Math.abs(b - camada) < Math.abs(a - camada) ? b : a), full[0])
  const [cabFull, setCabFull] = useState<number | null>(null)
  const lf = cabFull ?? fullPerto
  const att = P.atencaoFR[String(lf)]

  const top = (k: 'mixerSuj' | 'mlpSuj' | 'mixerUlt' | 'mlpUlt', n: number) =>
    [...comp].sort((a, b) => b[k] - a[k]).slice(0, n).filter((c) => c[k] > 0.05)
  const escritores = dla.flatMap((c) => [{ l: c.camada, k: 'MLP', v: c.mlpDLA }, { l: c.camada, k: c.tipo === 'full_attention' ? 'atenção cheia' : 'DeltaNet', v: c.mixerDLA }])
  const pos = [...escritores].sort((a, b) => b.v - a.v).slice(0, 3)
  const neg = [...escritores].sort((a, b) => a.v - b.v).slice(0, 2)
  const nomeMix = (l: number) => (m.tipos[l] === 'full_attention' ? 'atenção cheia' : 'DeltaNet')

  const etapas = [
    { t: '1 · Ler o sujeito', c: 'var(--fr)', itens: [...top('mixerSuj', 1).map((x) => `${nomeMix(x.camada)} ${x.camada}: ${pct(x.mixerSuj, 0)}`), ...top('mlpSuj', 3).map((x) => `MLP ${x.camada}: ${pct(x.mlpSuj, 0)}`)], txt: 'Camadas iniciais trabalham no token “ França” e montam o que o modelo sabe sobre ele (MLPs como memória).' },
    { t: '2 · Transportar', c: 'var(--ink)', itens: top('mixerUlt', 4).map((x) => `${nomeMix(x.camada)} ${x.camada}: ${pct(x.mixerUlt, 0)}`), txt: 'Entre as camadas 18 e 25 os misturadores copiam a informação do sujeito para o último token.' },
    { t: '3 · Escrever “Paris”', c: 'var(--fr)', itens: pos.map((x) => `${x.k} ${x.l}: +${num(x.v, 1)}`), txt: 'Os MLPs finais convertem “capital da França” no token de saída.' },
    { t: '4 · Frear', c: 'var(--de)', itens: neg.map((x) => `${x.k} ${x.l}: ${num(x.v, 1)}`), txt: 'Algumas camadas empurram contra Paris: calibram a confiança em vez de aumentá-la.' },
  ]

  return (
    <Secao id="circuito" numero="Causal 5" titulo="Rastreamento do circuito: quem carrega a resposta"
      pergunta={`Rodamos o prompt da ${m.paisContraste} e trocamos um único pedaço do cálculo pelo valor que ele teria no prompt da França. Se a resposta vira “Paris”, aquele pedaço carrega a informação. Isso é activation patching.`}>
      <div className="mb-10"><MapaLinha {...{ d, camada, setCamada }} /></div>
      <div className="grid gap-3 md:grid-cols-4 mb-8">
        {etapas.map((e) => (
          <div key={e.t} className="panel p-4" style={{ borderTop: `4px solid ${e.c}` }}>
            <div className="font-bold text-[15px]">{e.t}</div>
            <ul className="m-0 mt-2 p-0 list-none text-[14px] num grid gap-0.5">{e.itens.map((i) => <li key={i}>{i}</li>)}</ul>
            <p className="text-[13px] muted mt-2 mb-0">{e.txt}</p>
          </div>
        ))}
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Cartao titulo="Patching do fluxo residual: camada × token">
          <MapaCalor linhas={P.residuo.map((_, i) => String(i - 1))} colunas={toks.map((t, j) => `${j}:${fmtTok(t)}`)}
            valores={P.residuo.map((l) => l.map((v) => Math.max(0, v)))} cor={rampa('var(--fr)')} max={1} altCelula={12}
            rotuloLinha={(i) => (i === 0 ? 'emb' : (i - 1) % 4 === 3 ? String(i - 1) : '')}
            linhaSel={camada + 1} aoClicarLinha={(i) => setCamada(Math.max(0, i - 1))} larguraRotulo={40}
            dica={(i, j, v) => <><b>camada {i === 0 ? 'emb' : i - 1} · token {j} “{fmtTok(toks[j])}”</b><br />recupera {pct(v, 0)} da diferença Paris vs {m.alvos.contraste.trim()}</>} />
          <p className="text-[13px] muted mt-2">A informação mora no token “ França” (coluna 18) até a camada ~17. Entre 18 e 23 ela passa para o último token (coluna 19); a coluna de “ França” se apaga e a de “ é” acende.</p>
        </Cartao>
        <Cartao titulo="Patching por componente">
          <div className="grid grid-cols-[3.2em_repeat(4,minmax(0,1fr))] gap-x-2 gap-y-[3px] text-[12px] items-center">
            <div />
            {['misturador no sujeito', 'MLP no sujeito', 'misturador no último', 'MLP no último'].map((h) => <div key={h} className="muted leading-tight pb-1">{h}</div>)}
            {comp.map((c) => (
              <div key={c.camada} className="contents" onClick={() => setCamada(c.camada)} style={{ cursor: 'pointer' }}>
                <div className={`num ${c.camada === camada ? 'font-bold' : 'muted'}`}>{c.camada}{c.tipo === 'full_attention' ? ' ▪' : ''}</div>
                {[c.mixerSuj, c.mlpSuj, c.mixerUlt, c.mlpUlt].map((v, k) => (
                  <div key={k} className="h-[9px] rounded-[2px]" style={{ background: 'var(--bg)', outline: c.camada === camada ? '1px solid var(--ink)' : undefined }} title={`camada ${c.camada}: ${pct(v, 0)}`}>
                    <div className="h-full rounded-[2px]" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%`, background: v > 0 ? 'var(--fr)' : 'transparent' }} />
                  </div>
                ))}
              </div>
            ))}
          </div>
          <p className="text-[12px] muted mt-2">▪ = camada de atenção cheia. Barra cheia = trocar só aquela saída já recupera 100% da resposta.</p>
        </Cartao>
      </div>
      <div className="grid gap-6 mt-6 lg:grid-cols-2">
        <Cartao titulo={<>Atribuição direta ao logit (DLA) no último token <span className="muted font-normal">· Paris − {m.alvos.contraste.trim()}</span></>}>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="text-[13px] muted mb-1">misturador</div>
              <BarrasDiv largRotulo="2.4em" itens={dla.filter((c) => c.camada >= 16).map((c) => ({ rotulo: c.camada, valor: c.mixerDLA, destaque: c.camada === camada }))} fmt={(v) => num(v, 1)} />
            </div>
            <div>
              <div className="text-[13px] muted mb-1">MLP</div>
              <BarrasDiv largRotulo="2.4em" itens={dla.filter((c) => c.camada >= 16).map((c) => ({ rotulo: c.camada, valor: c.mlpDLA, destaque: c.camada === camada }))} fmt={(v) => num(v, 1)} />
            </div>
          </div>
          <p className="text-[12px] muted mt-2">Camadas 16 a 31 (antes disso as contribuições são próximas de zero). Laranja empurra para Paris, azul para {m.capitalContraste}.</p>
        </Cartao>
        <Cartao titulo={<>Para onde o último token olha: camada {lf} (atenção cheia), 16 cabeças</>}>
          <div className="mb-3"><Seg rotulo="Camada de atenção cheia" valor={lf} aoMudar={(v) => setCabFull(v)} opcoes={full.map((l) => ({ v: l, r: String(l) }))} /></div>
          <MapaCalor linhas={att.map((_, h) => `cabeça ${h}`)} colunas={toks.map((t, j) => `${j}:${fmtTok(t)}`)}
            valores={att.map((row) => row.map((v, j) => (j === 0 ? 0 : v)))} cor={rampa('var(--ink)')} altCelula={11}
            rotuloLinha={(h) => (h % 4 === 0 ? `c${h}` : '')} larguraRotulo={36}
            dica={(h, j, v) => <><b>cabeça {h} → “{fmtTok(toks[j])}”</b><br />{j === 0 ? 'posição 0 (attention sink), escondida' : pct(v, 1)}</>} />
          <p className="text-[12px] muted mt-2">Só as 8 camadas de atenção cheia têm uma matriz de atenção explícita. As 24 camadas Gated DeltaNet guardam um estado recorrente; elas também transportam informação, mas sem pesos por token para mostrar.</p>
        </Cartao>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Activation patching (normalizado)"
          tex={String.raw`\text{recuperação}(l, t) = \frac{\mathrm{LD}\big(\text{DE} \mid h^{(l)}_t \leftarrow h^{(l)}_{t,\text{FR}}\big) - \mathrm{LD}(\text{DE})}{\mathrm{LD}(\text{FR}) - \mathrm{LD}(\text{DE})}`}
          legenda={[[String.raw`\mathrm{LD}`, 'diferença de logits: logit(“ Paris”) − logit(“ Ber”)'], [String.raw`h^{(l)}_t \leftarrow h^{(l)}_{t,\text{FR}}`, 'troca o vetor da camada l, posição t, pelo do prompt da França'], [String.raw`0\ \text{e}\ 1`, `0 = nada muda; 1 = a resposta vira inteiramente Paris (LD França = ${num(P.ldFR, 1)}, LD ${m.paisContraste} = ${num(P.ldDE, 1)})`]]} />
        <Formula titulo="Atribuição direta ao logit"
          tex={String.raw`\mathrm{DLA}(c) = \frac{\big(g \odot (W_U[\text{Paris}] - W_U[\text{Ber}])\big)\cdot o_c}{\mathrm{RMS}(h^{(31)})}`}
          legenda={[[String.raw`o_c`, 'o vetor que o componente c (misturador ou MLP) soma ao fluxo no último token'], [String.raw`g`, 'pesos da RMSNorm final']]} />
      </div>
      <div className="mt-6"><Nota titulo="Leitura conjunta" tom="achado">
        A sequência aparece nas três medidas: o sujeito é enriquecido cedo (patching no sujeito alto até a camada 17), a
        informação é copiada para o último token por volta das camadas 20 a 25 (pico na atenção cheia 23 e na DeltaNet 25) e os MLPs 26 e 29
        escrevem “ Paris” diretamente no logit.
      </Nota></div>
    </Secao>
  )
}
