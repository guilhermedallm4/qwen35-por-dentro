import { useState } from 'react'
import type { Props } from './App'
import { Barras, GraficoLinha, Legenda } from './charts'
import { num, pct } from './data'
import { Cartao, Formula, Geracao, ListaTokens, Nota, Secao, Seg } from './ui'

const mediana = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s[Math.floor(s.length / 2)] }
const L32 = Array.from({ length: 32 }, (_, i) => i)
const CAMADAS = Array.from({ length: 33 }, (_, i) => i - 1)
const fmtCam = (v: number) => (v === -1 ? 'emb' : String(v))

// --------------------------------------------------------------------------- 6. Activation steering
export function SecaoSteering({ d, camada, setCamada }: Props) {
  const m = d.meta
  const [vetor, setVetor] = useState<'sujeito' | 'ultimo' | 'conceito'>('sujeito')
  const [alpha, setAlpha] = useState(1)
  const [alphaC, setAlphaC] = useState(2)
  const S = d.steering
  const patch = vetor === 'conceito' ? null : S.patch[vetor]
  const ia = patch ? patch[0].alphas.findIndex((a) => a[0] === alpha) : -1
  const conc = S.conceito
  const ic = conc[0].escalas.findIndex((e) => e.alpha === alphaC)
  const sel = patch ? patch[camada] : null
  const selC = conc[camada]
  const serieP = patch ? patch.map((x) => x.alphas[ia][1]) : conc.map((x) => x.escalas[ic].pParis)
  const serieC = patch ? patch.map((x) => x.alphas[ia][2]) : conc.map((x) => x.escalas[ic].pCont)
  const lensFR = d.lens.fr.ultimo.map((x) => x.pParis)
  const lensDE = d.lens.de.ultimo.map((x) => x.pParis)
  return (
    <Secao id="steering" numero="Intervenção 6" titulo="Activation steering: empurrar o vetor e ver a resposta mudar" faixa
      pergunta={`Pegamos o prompt da ${m.paisContraste} (resposta “${m.capitalContraste}”) e somamos um vetor em uma única camada. Se o vetor carrega “França”, a resposta deve virar “Paris”. Em que camada isso funciona diz onde o modelo ainda lê aquela informação.`}>
      <div className="flex flex-wrap gap-3 mb-4">
        <Seg rotulo="Vetor" valor={vetor} aoMudar={setVetor} opcoes={[{ v: 'sujeito', r: 'diferença no sujeito' }, { v: 'ultimo', r: 'diferença no último token' }, { v: 'conceito', r: 'conceito “França” (todas as posições)' }]} />
        {patch
          ? <Seg rotulo="Intensidade α" valor={alpha} aoMudar={setAlpha} opcoes={patch[0].alphas.map((a) => ({ v: a[0], r: `α = ${num(a[0], a[0] % 1 ? 2 : 0)}` }))} />
          : <Seg rotulo="Intensidade α" valor={alphaC} aoMudar={setAlphaC} opcoes={conc[0].escalas.map((e) => ({ v: e.alpha, r: `α = ${e.alpha}` }))} />}
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <div>
          <h3 className="text-[15px] font-bold mb-2">Resposta final conforme a camada onde o vetor é somado</h3>
          <GraficoLinha x={L32} y0={0} y1={1} fmtY={(v) => pct(v, 0)} selecionado={camada} aoSelecionar={setCamada}
            series={[{ id: 'p', nome: 'p(“ Paris”)', cor: 'var(--fr)', valores: serieP, area: true }, { id: 'c', nome: `p(“${m.alvos.contraste}”)`, cor: 'var(--de)', valores: serieC }]} />
          <p className="text-[14px] muted mt-2">
            {vetor === 'sujeito' && 'Somado no sujeito, o vetor funciona até a camada 19 e para de funcionar depois de 20: a essa altura o último token já copiou o que precisava do sujeito, e mexer nele chega tarde demais.'}
            {vetor === 'ultimo' && 'Somado no último token, é o oposto: nada acontece antes da camada 18 (o último token ainda não usa essa informação) e a resposta vira Paris a partir de 20.'}
            {vetor === 'conceito' && 'A média de “França” menos a média dos outros países, somada em todas as posições. Com α pequeno empurra para Paris nas camadas intermediárias; com α grande demais o texto degrada (o vetor tira o modelo da sua distribuição).'}
          </p>
        </div>
        <Cartao titulo={<>Somando na camada {camada}</>}>
          {sel && (
            <>
              <dl className="grid grid-cols-3 gap-2 text-[13px] mb-3">
                <div><dt className="muted">p(Paris)</dt><dd className="m-0 font-bold num text-[20px]">{pct(sel.alphas[ia][1])}</dd></div>
                <div><dt className="muted">p({m.alvos.contraste.trim()})</dt><dd className="m-0 font-bold num text-[20px]">{pct(sel.alphas[ia][2])}</dd></div>
                <div><dt className="muted">‖vetor‖</dt><dd className="m-0 font-bold num text-[20px]">{num(sel.normaVetor, 1)}</dd></div>
              </dl>
              <Geracao rotulo={`Texto gerado (α = 1): “${m.promptDE.split('. ').pop()}…”`} texto={sel.geracao} />
              <div className="text-[13px] muted mt-3 mb-1">O que o vetor diz (logit lens do próprio vetor)</div>
              <ListaTokens toks={sel.vetorTokens} max={8} />
            </>
          )}
          {!sel && (
            <>
              <dl className="grid grid-cols-3 gap-2 text-[13px] mb-3">
                <div><dt className="muted">p(Paris)</dt><dd className="m-0 font-bold num text-[20px]">{pct(selC.escalas[ic].pParis)}</dd></div>
                <div><dt className="muted">p({m.alvos.contraste.trim()})</dt><dd className="m-0 font-bold num text-[20px]">{pct(selC.escalas[ic].pCont)}</dd></div>
                <div><dt className="muted">‖vetor‖</dt><dd className="m-0 font-bold num text-[20px]">{num(selC.normaVetor, 1)}</dd></div>
              </dl>
              {selC.escalas[2].geracao && <Geracao rotulo="Texto gerado com α = 4 (forte demais de propósito)" texto={selC.escalas[2].geracao} />}
              <div className="text-[13px] muted mt-3 mb-1">O que o vetor diz (logit lens do próprio vetor)</div>
              <ListaTokens toks={selC.vetorTokens} max={8} />
            </>
          )}
        </Cartao>
      </div>
      {sel && (
        <div className="grid gap-6 mt-8 lg:grid-cols-2">
          <div>
            <h3 className="text-[15px] font-bold mb-1">Como o vetor do último token se comporta depois da injeção na camada {camada}</h3>
            <p className="text-[13px] muted mb-2">Cosseno com o vetor original de cada prompt, camada a camada (α = 1).</p>
            <GraficoLinha x={CAMADAS} fmtX={fmtCam} fmtY={(v) => num(v, 2)} altura={220} marcas={[{ x: camada, rotulo: 'injeção' }]}
              y0={Math.min(...sel.trajetoria.cosFR, ...sel.trajetoria.cosDE) - 0.02} y1={1.005}
              series={[{ id: 'f', nome: 'parecido com a França', cor: 'var(--fr)', valores: sel.trajetoria.cosFR }, { id: 'd', nome: `parecido com a ${m.paisContraste}`, cor: 'var(--de)', valores: sel.trajetoria.cosDE }]} />
          </div>
          <div>
            <h3 className="text-[15px] font-bold mb-1">Logit lens de “ Paris” no último token</h3>
            <p className="text-[13px] muted mb-2">Com steering, comparado aos dois prompts originais.</p>
            <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={0} y1={1} fmtY={(v) => pct(v, 0)} altura={220} marcas={[{ x: camada, rotulo: 'injeção' }]}
              series={[
                { id: 's', nome: `${m.paisContraste} + steering`, cor: 'var(--fr)', valores: sel.trajetoria.pParis },
                { id: 'f', nome: 'França original', cor: 'var(--fr)', valores: lensFR, tracejado: true },
                { id: 'd', nome: `${m.paisContraste} original`, cor: 'var(--de)', valores: lensDE, tracejado: true },
              ]} />
          </div>
        </div>
      )}
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Steering por diferença de ativações"
          tex={String.raw`h^{(l)}_t \;\leftarrow\; h^{(l)}_t + \alpha\,\big(h^{(l)}_{t,\text{FR}} - h^{(l)}_{t,\text{DE}}\big)`}
          legenda={[[String.raw`\alpha = 1`, 'substitui exatamente o vetor da posição t pelo da França'], [String.raw`t`, 'posição onde somamos: o sujeito ou o último token']]} />
        <Formula titulo="Steering por vetor de conceito"
          tex={String.raw`v^{(l)} = \underbrace{\tfrac{1}{|F|}\textstyle\sum_{i\in F} h^{(l)}_i}_{\text{frases sobre a França}} - \underbrace{\tfrac{1}{|O|}\textstyle\sum_{i\in O} h^{(l)}_i}_{\text{outros 27 países}},\qquad h^{(l)}_t \leftarrow h^{(l)}_t + \alpha\, v^{(l)}\ \ \forall t`} />
      </div>
    </Secao>
  )
}

// --------------------------------------------------------------------------- 7. Attention steering
export function SecaoAtencao({ d }: Props) {
  const A = d.atencao
  const [alvo, setAlvo] = useState<'sujeito' | 'roma'>('sujeito')
  const lista = A.amplificar[alvo]
  const [iF, setIF] = useState(lista.findIndex((x) => x.fator === 8))
  const atual = lista[iF]
  const base = lista.find((x) => x.fator === 1)!
  const kpos = alvo === 'sujeito' ? A.posSujeito : A.posRoma
  const soma = (row: number[]) => kpos.reduce((s, j) => s + row[j], 0)
  const KO = A.knockoutCombinado
  return (
    <Secao id="atencao" numero="Intervenção 7" titulo="Attention steering: mudar para onde o modelo olha"
      pergunta="Em vez de mexer no vetor, mexemos nos pesos de atenção do último token: zeramos (knockout) ou multiplicamos a atenção a certos tokens e renormalizamos. A pergunta é se a resposta depende desse olhar.">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Cartao titulo="Bloquear a leitura de “ França” pelo último token">
          {KO ? (
            <>
              <Barras largRotulo="minmax(9em,16em)" fmt={(v) => pct(v)} max={1}
                itens={KO.casos.map((c) => ({ rotulo: <span className="whitespace-normal leading-tight">{c.nome}</span>, valor: c.pParis, cor: 'var(--fr)' }))} />
              <p className="text-[13px] muted mt-3 mb-1">Texto gerado em cada caso</p>
              <ul className="m-0 p-0 list-none grid gap-1 text-[13px]">
                {KO.casos.map((c) => <li key={c.id} className="grid grid-cols-[minmax(0,12em)_minmax(0,1fr)] gap-2"><span className="muted truncate">{c.nome}</span><span className="font-mono truncate">{c.geracao.replace(/\n/g, '↵ ')}</span></li>)}
              </ul>
            </>
          ) : (
            <Barras largRotulo="8em" fmt={(v) => pct(v)} max={1}
              itens={A.knockout.map((k) => ({ rotulo: k.camada === 'todas' ? 'todas as 8' : `camada ${k.camada}`, valor: k.pParis, cor: 'var(--fr)' }))} />
          )}
        </Cartao>
        <div className="grid gap-4 content-start">
          <Nota tom="achado" titulo="A atenção cheia não é o único caminho">
            Zerar a atenção do último token para “ França” nas 8 camadas de atenção cheia quase não muda a resposta
            ({pct(A.knockout.find((k) => k.camada === 'todas')!.pParis)} de Paris).
            {KO ? <> A rota principal é a das camadas Gated DeltaNet: cortando-a, Paris cai para {pct(KO.casos.find((c) => c.id === 'linear')!.pParis, 0)} e vira um chute entre capitais. Cortando as duas vias só nas camadas 16–27, a resposta chega a mudar para “{KO.casos.find((c) => c.id === 'ambas16_27')!.top[0][0].trim()}”.</> : <> A informação também chega pelas camadas Gated DeltaNet, que não têm pesos de atenção explícitos.</>}
          </Nota>
          {KO && (
            <div>
              <h3 className="text-[15px] font-bold mb-1">Bloqueando as duas vias da camada l até o fim</h3>
              <GraficoLinha x={KO.aPartirDe.map((x) => x.camada)} y0={0} y1={1} fmtY={(v) => pct(v, 0)} altura={190}
                series={[{ id: 'p', nome: 'p(Paris)', cor: 'var(--fr)', valores: KO.aPartirDe.map((x) => x.pParis), area: true }]} />
              <p className="text-[13px] muted mt-1">Bloqueando desde o início, Paris fica em torno de 20% (o “chute” do modelo sem saber o país). Começando o bloqueio na camada 21 ou depois, Paris volta a mais de 80%; a partir da 24 nada muda: a informação já passou.</p>
            </div>
          )}
        </div>
      </div>
      <div className="mt-8 panel p-4 sm:p-5">
        <div className="flex flex-wrap items-center gap-4 mb-4">
          <Seg rotulo="Tokens a enfatizar" valor={alvo} aoMudar={(v) => { setAlvo(v); setIF(A.amplificar[v].findIndex((x) => x.fator === 8)) }} opcoes={[{ v: 'sujeito', r: 'enfatizar “ França”' }, { v: 'roma', r: 'enfatizar “ Roma” (distrator)' }]} />
          <label className="flex items-center gap-3 flex-1 min-w-[240px]">
            <span className="text-[14px] whitespace-nowrap">fator <b className="num">×{num(atual.fator, atual.fator < 1 ? 2 : 0)}</b></span>
            <input id="fator-atencao" type="range" min={0} max={lista.length - 1} value={iF} onChange={(e) => setIF(+e.target.value)} />
          </label>
        </div>
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
          <div>
            <dl className="grid grid-cols-3 gap-3 text-[13px]">
              <div><dt className="muted">p(Paris)</dt><dd className="m-0 display num text-[28px]">{pct(atual.pParis)}</dd></div>
              <div><dt className="muted">p(Roma)</dt><dd className="m-0 display num text-[28px]">{pct(atual.pRoma, 2)}</dd></div>
              <div><dt className="muted">p(Madri)</dt><dd className="m-0 display num text-[28px]">{pct(atual.pMadri, 2)}</dd></div>
            </dl>
            <div className="mt-3"><Geracao rotulo="Texto gerado" texto={atual.geracao} /></div>
            <p className="text-[13px] muted mt-3">{alvo === 'roma' ? 'Mesmo multiplicando a atenção para “ Roma” em todas as camadas cheias, o modelo continua respondendo Paris: a resposta não é decidida por para onde o último token olha no fim, e sim pelo que já foi escrito no fluxo.' : 'Enfatizar “ França” muda bastante o olhar (barras ao lado), mas pouco a resposta: o último token já recebeu a informação do país pelas camadas DeltaNet. Experimente “ Roma” para ver um distrator.'}</p>
          </div>
          <div>
            <div className="text-[13px] muted mb-2">Atenção total do último token para {alvo === 'sujeito' ? '“ França”' : '“ Roma”'} em cada camada cheia</div>
            <Legenda series={[{ nome: 'original', cor: 'var(--muted)' }, { nome: `com fator ×${num(atual.fator, atual.fator < 1 ? 2 : 0)}`, cor: 'var(--fr)' }]} />
            <div className="grid gap-1.5 mt-2" style={{ gridTemplateColumns: '5.5em minmax(0,1fr) 3.5em' }}>
              {A.camadasFull.map((l) => {
                const b = soma(base.atencao[String(l)]), a = soma(atual.atencao[String(l)])
                return (
                  <div key={l} className="contents">
                    <div className="text-[13px] muted self-center">camada {l}</div>
                    <div className="grid gap-[2px]">
                      <div className="h-2 rounded-r" style={{ width: `${Math.max(0.5, b * 100)}%`, background: 'var(--muted)' }} />
                      <div className="h-2 rounded-r" style={{ width: `${Math.max(0.5, a * 100)}%`, background: 'var(--fr)' }} />
                    </div>
                    <div className="text-[12px] num self-center text-right muted">{pct(a, 0)}</div>
                  </div>
                )
              })}
            </div>
          </div>
        </div>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Reescalar a atenção (no estilo PASTA) e knockout"
          tex={String.raw`\tilde a_{ij} = \frac{a_{ij}\, s^{\,[j\in S]}}{\sum_k a_{ik}\, s^{\,[k\in S]}},\qquad s = 0 \Rightarrow \text{knockout}`}
          legenda={[[String.raw`a_{ij}`, 'peso de atenção do token i (aqui o último) para o token j, depois do softmax'], [String.raw`S,\ s`, 'tokens enfatizados e o fator; s > 1 aumenta, s = 0 apaga']]} />
        <Formula titulo="Bloqueio na Gated DeltaNet"
          tex={String.raw`S_t = S_{t-1}\,\gamma_t + \beta_t\,(v_t - S_{t-1}k_t)\,k_t^\top,\qquad k_{\text{França}}=v_{\text{França}}=q_{\text{França}}=0`}
          legenda={[[String.raw`S_t`, 'estado recorrente que resume os tokens anteriores'], [String.raw`k, v = 0`, 'o token do sujeito deixa de escrever no estado (e no conv1d curto)']]} />
      </div>
    </Secao>
  )
}

// --------------------------------------------------------------------------- 8. Abliteração
export function SecaoAbliteracao({ d, camada, setCamada }: Props) {
  const B = d.abl
  const [pos, setPos] = useState<'sujeito' | 'ultimo'>('sujeito')
  const antes = pos === 'sujeito' ? B.projAntes : B.projUltAntes
  const depois = pos === 'sujeito' ? B.projDepois : B.projUltDepois
  const pFR = B.paises[0]
  const outros = B.paises.slice(1)
  return (
    <Secao id="abliteracao" numero="Intervenção 8" titulo="Abliteração: apagar uma direção do modelo inteiro" faixa
      pergunta="Abliteração encontra uma direção que representa um conceito e a remove do fluxo residual em todas as camadas. Ficou conhecida por remover a ‘direção de recusa’; aqui removemos a direção “França” e vemos o que o modelo perde e o que preserva.">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
        <div className="grid gap-4 content-start">
          <div className="grid grid-cols-2 gap-4">
            <div><div className="text-[13px] muted">p(“ Paris”) antes</div><div className="display num text-[40px]">{pct(pFR.antes)}</div></div>
            <div><div className="text-[13px] muted">depois</div><div className="display num text-[40px]">{pct(pFR.depois, 2)}</div></div>
          </div>
          <Geracao rotulo="Antes" texto={B.geracaoAntes} />
          <Geracao rotulo="Depois da abliteração" texto={B.geracaoDepois} />
          <div>
            <div className="text-[13px] muted mb-1">Direção removida: média de “França” − média dos outros países, no sujeito, camada {B.camadaDirecao}. O que ela diz:</div>
            <ListaTokens toks={B.direcaoTokens} max={10} />
          </div>
        </div>
        <Cartao titulo={`A maioria das outras capitais se mantém (especificidade)`}>
          <div className="text-[13px] muted mb-2 flex flex-wrap gap-4">
            <Legenda series={[{ nome: 'antes', cor: 'var(--muted)' }, { nome: 'depois', cor: 'var(--accent)' }]} />
          </div>
          <div className="grid gap-[3px]" style={{ gridTemplateColumns: '8.5em minmax(0,1fr) 3.4em' }}>
            {[pFR, ...outros].map((p, i) => (
              <div key={p.pais} className="contents">
                <div className={`text-[13px] truncate ${i === 0 ? 'font-bold' : ''}`}>{p.pais} → {p.capital}</div>
                <div className="relative h-4">
                  <div className="absolute top-1/2 h-px w-full" style={{ background: 'var(--grid)' }} />
                  <div className="absolute top-1/2 h-[2px]" style={{ left: `${Math.min(p.antes, p.depois) * 100}%`, width: `${Math.abs(p.antes - p.depois) * 100}%`, background: i === 0 ? 'var(--fr)' : 'var(--muted)' }} />
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full" style={{ left: `${p.antes * 100}%`, background: 'var(--muted)', boxShadow: '0 0 0 2px var(--panel)' }} title={`antes ${pct(p.antes)}`} />
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full" style={{ left: `${p.depois * 100}%`, background: i === 0 ? 'var(--fr)' : 'var(--accent)', boxShadow: '0 0 0 2px var(--panel)' }} title={`depois ${pct(p.depois)}`} />
                </div>
                <div className="text-[12px] num text-right muted">{pct(p.depois, 0)}</div>
              </div>
            ))}
          </div>
          <p className="text-[12px] muted mt-2">Probabilidade da capital certa no prompt “A capital d… {'{país}'} é” (com os mesmos exemplos de Roma e Madri).
            Mediana das outras: {pct(mediana(outros.map((p) => p.antes)), 0)} antes, {pct(mediana(outros.map((p) => p.depois)), 0)} depois.
            Maiores quedas: {[...outros].sort((a, b) => (b.antes - b.depois) - (a.antes - a.depois)).slice(0, 3).map((p) => `${p.pais} (${pct(p.antes, 0)} → ${pct(p.depois, 0)})`).join(', ')}: a direção “França” não é perfeitamente isolada.</p>
        </Cartao>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-3">
        <div>
          <h3 className="text-[15px] font-bold mb-2">Projeção do vetor na direção removida</h3>
          <div className="mb-2"><Seg rotulo="Posição" valor={pos} aoMudar={setPos} opcoes={[{ v: 'sujeito', r: 'no sujeito' }, { v: 'ultimo', r: 'no último token' }]} /></div>
          <GraficoLinha x={CAMADAS} fmtX={fmtCam} fmtY={(v) => num(v, 0)} altura={210} selecionado={camada} aoSelecionar={setCamada}
            series={[{ id: 'a', nome: 'antes', cor: 'var(--muted)', valores: antes }, { id: 'd', nome: 'depois (zerada em toda camada)', cor: 'var(--fr)', valores: depois }]} />
        </div>
        <div>
          <h3 className="text-[15px] font-bold mb-2">Logit lens de “ Paris” no último token</h3>
          <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={0} y1={1} fmtY={(v) => pct(v, 0)} altura={210} selecionado={camada} aoSelecionar={setCamada}
            series={[{ id: 'a', nome: 'antes', cor: 'var(--muted)', valores: B.lensAntes }, { id: 'd', nome: 'depois', cor: 'var(--fr)', valores: B.lensDepois }]} />
        </div>
        <div>
          <h3 className="text-[15px] font-bold mb-2">De qual camada tirar a direção?</h3>
          <GraficoLinha x={B.varredura.map((v) => v.camada)} fmtX={fmtCam} y0={0} y1={1} fmtY={(v) => pct(v, 0)} altura={210}
            marcas={[{ x: B.camadaDirecao, rotulo: 'escolhida' }]}
            series={[{ id: 'p', nome: 'p(Paris)', cor: 'var(--fr)', valores: B.varredura.map((v) => v.pParis) }, { id: 'o', nome: 'média das outras capitais', cor: 'var(--ink)', valores: B.varredura.map((v) => v.outros) }]} />
        </div>
      </div>
      <p className="text-[14px] muted mt-3 max-w-[80ch]">
        Escolhemos a camada que mais derruba Paris mantendo as outras capitais acima de 85% do original. Direções tiradas das camadas 27 e 29 também apagam Paris, mas
        estragam as outras capitais: lá a direção já mistura “França” com “responder uma capital”.
      </p>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Direção do conceito e remoção em todas as camadas"
          tex={String.raw`\hat r = \frac{\mu_{\text{França}} - \mu_{\text{outros}}}{\lVert \mu_{\text{França}} - \mu_{\text{outros}} \rVert},\qquad h^{(l)} \leftarrow h^{(l)} - \big(h^{(l)}\cdot \hat r\big)\,\hat r\quad \forall\, l`}
          legenda={[[String.raw`\mu`, 'vetor médio do sujeito nas frases de cada grupo'], [String.raw`h\cdot\hat r`, 'quanto do vetor aponta na direção “França”; subtrair isso zera essa componente']]} />
        <Formula titulo="A versão permanente: ortogonalizar os pesos"
          tex={String.raw`W_{\text{saída}} \leftarrow \big(I - \hat r\,\hat r^{\top}\big)\,W_{\text{saída}}`}
          legenda={[[String.raw`W_{\text{saída}}`, 'toda matriz que escreve no fluxo (embedding, saída da atenção, saída do MLP): nenhuma consegue mais escrever na direção r̂. É equivalente à remoção acima']]} />
      </div>
    </Secao>
  )
}
