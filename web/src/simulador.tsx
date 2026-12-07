// Simulador lúdico: aperte play e veja os neurônios (reais) de cada camada acenderem enquanto o vetor
// do último token gira entre "Paris" e "Berlim". Escolha a técnica e compare com a passagem normal.
import { useEffect, useMemo, useRef, useState } from 'react'
import type { Props } from './App'
import { useLargura } from './charts'
import { TRADUCAO, fmtTok, pct, type Dados } from './data'
import { Seg, Token } from './ui'
import { BotaoInfo, ExplicacaoTecnica, ExplicacaoTopico, Modal, NOMES_TECNICA, TOPICOS, type Contexto, type NeuronioSel, type Tecnica, type Topico } from './explicacoes'

interface Condicao {
  id: string; descricao: string
  evento: { camada: number; tipo: 'steering' | 'ablit' | 'knockout'; texto: string; camadas?: number[] } | null
  neuronios: number[][]; pParis: number[]; pBer: number[]; cParis: number[]; cBer: number[]; top1: string[]
  final: { pP: number; pB: number }
}
interface DadosSim { neuroniosIds: number[][]; condicoes: Condicao[]; tipos: string[] }

type Abrir = (t: Topico, n?: NeuronioSel) => void

function textoCard(v: Tecnica, pais: string, outro: string) {
  if (v === 'normal') return 'O modelo responde sozinho.'
  if (v === 'steering') return `Soma um vetor “${outro}” à ${pais}.`
  if (v === 'knockout') return `O último token não lê “ ${pais}”.`
  return `Apaga a direção “${pais}” do modelo.`
}

function useJanelaBaixa() {
  const q = '(min-width: 1024px) and (max-height: 760px)'
  const [b, setB] = useState(() => window.matchMedia(q).matches)
  useEffect(() => {
    const m = window.matchMedia(q)
    const f = () => setB(m.matches)
    m.addEventListener('change', f)
    return () => m.removeEventListener('change', f)
  }, [])
  return b
}

function useTamanho<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [tam, setTam] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setTam({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, tam] as const
}

function useSim() {
  const [s, setS] = useState<DadosSim | null>(null)
  useEffect(() => { fetch('./data/simulador.json').then((r) => (r.ok ? r.json() : null)).then(setS).catch(() => setS(null)) }, [])
  return s
}

const OPCOES: { v: Tecnica; titulo: string; icone: string }[] = [
  { v: 'normal', titulo: 'Passagem normal', icone: 'M4 12h16M14 6l6 6-6 6' },
  { v: 'steering', titulo: 'Activation steering', icone: 'M12 4v16M4 12h16' },
  { v: 'knockout', titulo: 'Bloquear a atenção', icone: 'M6 6l12 12M18 6L6 18' },
  { v: 'ablit', titulo: 'Abliteração', icone: 'M5 12h14' },
]

export function Simulador({ d }: Pick<Props, 'd'>) {
  const sim = useSim()
  const [tec, setTec] = useState<Tecnica>('normal')
  const [prompt, setPrompt] = useState<'fr' | 'de'>('fr')
  const [stPos, setStPos] = useState<'sujeito' | 'ultimo'>('sujeito')
  const [stCam, setStCam] = useState(12)
  const [ko, setKo] = useState('ko_ambas')
  const [t, setT] = useState(32)           // progresso em camadas (0..32)
  const [rodando, setRodando] = useState(false)
  const [vel, setVel] = useState(1)
  const raf = useRef(0)
  const [infoTec, setInfoTec] = useState<Tecnica | null>(null)
  const [topico, setTopico] = useState<Topico | null>(null)
  const [neur, setNeur] = useState<NeuronioSel | null>(null)
  const abrir: Abrir = (tp, n) => { setNeur(n ?? null); setTopico(tp) }

  const de = prompt === 'de'
  const id = tec === 'normal' ? prompt
    : tec === 'steering' ? `${de ? 'steer' : 'steerde'}_${stPos}_${stCam}`
    : tec === 'knockout' ? (de ? ko.replace('ko_', 'kode_') : ko)
    : de ? 'ablit_de' : 'ablit'
  const cond = sim?.condicoes.find((c) => c.id === id)
  const ref = tec === 'normal' ? null : sim?.condicoes.find((c) => c.id === prompt)

  // ao trocar de condição, recomeça a animação
  useEffect(() => { setT(0); setRodando(true) }, [id])
  useEffect(() => {
    if (!rodando) return
    const reduzido = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (reduzido) { setT(32); setRodando(false); return }
    let ult = performance.now()
    const passo = (agora: number) => {
      const dt = Math.max(0, Math.min(0.25, (agora - ult) / 1000)); ult = agora   // rAF pode chegar com timestamp anterior a performance.now()
      setT((x) => {
        const n = Math.max(0, Math.min(32, x + dt * 2.6 * vel))
        if (n >= 32) setRodando(false)
        return n
      })
      raf.current = requestAnimationFrame(passo)
    }
    raf.current = requestAnimationFrame(passo)
    return () => cancelAnimationFrame(raf.current)
  }, [rodando, vel])

  if (!sim) return (
    <div className="panel p-6 mt-6"><p className="m-0 muted">Carregando o simulador…</p></div>
  )
  if (!cond) return (
    <div className="panel p-6 mt-6">
      <p className="m-0">Esta combinação ainda não foi calculada.</p>
      <button type="button" className="btn mt-3 px-4" onClick={() => { setTec('normal'); setPrompt('fr') }}>Voltar à passagem normal</button>
    </div>
  )
  const camAtual = Math.max(0, Math.min(31, Math.floor(t)))
  const feito = t >= 32
  const m = d.meta

  // qual prompt está rodando (escolhido no seletor) e o que ele respondeu
  const pais = prompt
  const nomePais = pais === 'fr' ? 'França' : m.paisContraste
  const capital = pais === 'fr' ? 'Paris' : m.capitalContraste
  const outro = pais === 'fr' ? m.paisContraste : 'França'
  const capOutro = pais === 'fr' ? m.capitalContraste : 'Paris'
  const resposta = cond.top1[31].trim() === m.alvos.contraste.trim() ? ' ' + m.capitalContraste : cond.top1[31]
  let camResposta = 31
  while (camResposta > 0 && cond.top1[camResposta - 1] === cond.top1[31]) camResposta--
  // medidas do sentido escolhido, tiradas das condições calculadas
  const cnd = (i: string) => sim.condicoes.find((c) => c.id === i)
  const pCap = (c?: Condicao) => (c ? (pais === 'fr' ? c.final.pP : c.final.pB) : null)
  const virou = (c?: Condicao) => !!c && (pais === 'fr' ? c.final.pB > c.final.pP : c.final.pP > c.final.pB)
  const pre = pais === 'de' ? 'steer' : 'steerde'
  const camadas = [...Array(32).keys()]
  const okSuj = camadas.filter((l) => virou(cnd(`${pre}_sujeito_${l}`)))
  const okUlt = camadas.filter((l) => virou(cnd(`${pre}_ultimo_${l}`)))
  const koC = (n: string) => cnd(pais === 'fr' ? n : n.replace('ko_', 'kode_'))
  const r16 = koC('ko_ambas_16')?.top1[31]
  const ctx: Contexto = {
    pais, nomePais, capital, outro, capOutro, pFinal: pais === 'fr' ? cond.final.pP : cond.final.pB, camResposta, resposta,
    steerSujAte: okSuj.length ? Math.max(...okSuj) : null, steerUltDesde: okUlt.length ? Math.min(...okUlt) : null,
    koFull: pCap(koC('ko_full')), koLinear: pCap(koC('ko_linear')),
    ko16: r16 ? (r16.trim() === m.alvos.contraste.trim() ? ' ' + m.capitalContraste : r16) : null,
    ablitAntes: pCap(cnd(pais)), ablitDepois: pCap(cnd(pais === 'fr' ? 'ablit' : 'ablit_de')), pBase: pCap(cnd(pais)) ?? 0,
  }
  const tokens = pais === 'fr' ? m.tokensFR : m.tokensDE
  const titulo =
    tec === 'normal' ? <>Como o Qwen3.5-9B vai de “{nomePais}” até “{capital}”</>
    : tec === 'steering' ? <>Somando um vetor “{outro}” no prompt da {nomePais}: a resposta vira “{capOutro}”?</>
    : tec === 'knockout' ? <>Sem poder ler “{nomePais}”, o modelo ainda chega a “{capital}”?</>
    : <>Sem a direção “{nomePais}”, o modelo ainda chega a “{capital}”?</>

  return (
    <>
    <header className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-6 gap-y-1.5 flex-none px-1">
      <h1 className="display text-[clamp(20px,2.1vw,30px)] m-0">{titulo}</h1>
      <div className="flex items-center gap-2 compacto">
        <span className="text-[13px] muted">Prompt</span>
        <Seg rotulo="País do prompt" valor={prompt} aoMudar={setPrompt} opcoes={[{ v: 'fr', r: 'França' }, { v: 'de', r: d.meta.paisContraste }]} />
      </div>
      <div className="tokens-pequenos col-span-2 flex flex-wrap gap-1 items-center" aria-label="Prompt desta simulação">
        {tokens.map((tk, i) => <Token key={i} t={tk} tipo={i >= m.iniSujeito && i <= m.posSujeito ? 'fr' : i === tokens.length - 1 ? 'last' : undefined} />)}
        <span className="mx-1 muted">→</span>
        <span key={feito ? resposta : 'calc'} className={`tok fr evento ${feito ? '' : 'calc'}`} style={{ fontWeight: 700 }}
          title={feito ? 'resposta do modelo' : 'calculando…'}>{feito ? fmtTok(resposta) : '?'}</span>
      </div>
    </header>
    <div className="sim-grid panel p-3">
      <aside className="lado flex flex-col gap-3 min-h-0 p-1">
        <div>
          <h2 className="text-[19px] font-bold m-0">O que você quer ver?</h2>
          <p className="so-alto text-[12.5px] muted m-0 mt-0.5 leading-snug">Toque no <b>i</b> para entender a técnica, ou clique em qualquer parte da rede.</p>
        </div>
        <div className="grid gap-2 grid-cols-2 lg:grid-cols-1" role="radiogroup" aria-label="Técnica">
          {OPCOES.map((o) => (
            <div key={o.v} className="relative">
              <button type="button" role="radio" aria-checked={tec === o.v} onClick={() => setTec(o.v)}
                className="w-full h-full text-left rounded-xl px-3 py-2 pr-10 cursor-pointer border-2 transition-colors"
                style={{ background: tec === o.v ? 'var(--bg)' : 'transparent', borderColor: tec === o.v ? 'var(--accent)' : 'var(--rule)' }}>
                <span className="flex items-center gap-2 font-bold text-[14px]">
                  <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden className="flex-none"><circle cx="12" cy="12" r="11" fill={tec === o.v ? 'var(--accent)' : 'var(--rule)'} /><path d={o.icone} stroke={tec === o.v ? 'var(--on-accent)' : 'var(--ink)'} strokeWidth="2.4" fill="none" strokeLinecap="round" transform="translate(3.6 3.6) scale(.7)" /></svg>
                  {o.titulo}
                </span>
                <span className="desc-card block text-[12.5px] muted mt-0.5 leading-snug">{textoCard(o.v, nomePais, outro)}</span>
              </button>
              <BotaoInfo className="absolute top-2 right-2" rotulo={`O que é ${o.titulo}?`} aoClicar={() => setInfoTec(o.v)} />
            </div>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2 compacto">
          {tec === 'steering' && (
            <>
              <Seg rotulo="Onde somar" valor={stPos} aoMudar={setStPos} opcoes={[{ v: 'sujeito', r: `no token “${nomePais}”` }, { v: 'ultimo', r: 'no último token' }]} />
              <div className="w-full grid gap-0.5 mt-1">
                <label htmlFor="sim-camada-steer" className="flex items-baseline justify-between text-[13px]">
                  <span>Camada onde o vetor é somado</span>
                  <b className="num text-[16px]">{stCam}</b>
                </label>
                <input id="sim-camada-steer" type="range" min={0} max={31} value={stCam} onChange={(e) => setStCam(+e.target.value)} aria-valuetext={`camada ${stCam}`} />
                <div className="flex justify-between text-[11px] muted num" aria-hidden><span>0</span><span>15</span><span>31</span></div>
              </div>
            </>
          )}
          {tec === 'knockout' && <Seg rotulo="Onde bloquear" valor={ko} aoMudar={setKo} opcoes={[{ v: 'ko_full', r: 'só atenção cheia' }, { v: 'ko_linear', r: 'só DeltaNet' }, { v: 'ko_ambas', r: 'as duas' }, { v: 'ko_ambas_16', r: 'as duas, 16–27' }]} />}
          {tec === 'ablit' && <span className="text-[12.5px] muted leading-snug">Direção “{nomePais}” (camada {d.abl.camadaDirecao}) apagada na saída de todas as camadas.</span>}
        </div>

        <div className="grid gap-2 lg:mt-auto">
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className="btn primario flex-1 whitespace-nowrap text-[15px]" onClick={() => { if (feito) setT(0); setRodando(!rodando || feito) }}>
              {rodando ? '❚❚ Pausar' : feito ? '↺ Rodar de novo' : '▶ Continuar'}
            </button>
            <button type="button" className="btn px-3 whitespace-nowrap text-[14px]" onClick={() => { setRodando(false); setT((x) => Math.min(32, Math.floor(x) + 1)) }} aria-label="Avançar uma camada">+1 camada</button>
          </div>
          <div className="compacto"><Seg rotulo="Velocidade" valor={vel} aoMudar={setVel} opcoes={[{ v: 0.5, r: 'devagar' }, { v: 1, r: 'normal' }, { v: 2.5, r: 'rápido' }]} /></div>
          <Status cond={cond} cam={camAtual} feito={feito} tipos={sim.tipos} rodando={rodando} ctx={ctx} />
        </div>
      </aside>

      <div className="flex flex-col gap-3 min-h-0 min-w-0">
        <Rede sim={sim} cond={cond} t={t} nomePais={nomePais} abrir={abrir} />
        <div className="grid gap-3 flex-1 min-h-0 md:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
          <Bussola cond={cond} t={t} todas={sim.condicoes} d={d} abrir={abrir} />
          <Placar cond={cond} ref_={ref ?? null} t={t} d={d} tec={tec} ctx={ctx} abrir={abrir} />
        </div>
      </div>

      <Modal aberto={infoTec !== null} subtitulo="Técnica" titulo={infoTec ? NOMES_TECNICA[infoTec] : ''} aoFechar={() => setInfoTec(null)}>
        {infoTec && <ExplicacaoTecnica tec={infoTec} d={d} ctx={ctx} />}
        {infoTec && infoTec !== tec && (
          <button type="button" className="btn primario mt-5" onClick={() => { setTec(infoTec); setInfoTec(null) }}>Ver {NOMES_TECNICA[infoTec].toLowerCase()} na rede</button>
        )}
      </Modal>
      <Modal largo aberto={topico !== null} subtitulo="Como ler a rede" titulo={TOPICOS.find((x) => x.v === topico)?.r ?? ''} aoFechar={() => setTopico(null)}>
        <div className="grid gap-5 md:grid-cols-[13rem_minmax(0,1fr)]">
          <nav aria-label="Partes da rede" className="flex md:flex-col gap-1 overflow-x-auto md:overflow-visible pb-1">
            {TOPICOS.map((x) => (
              <button key={x.v} type="button" aria-current={topico === x.v ? 'true' : undefined} onClick={() => abrir(x.v)}
                className="topico">{x.r}</button>
            ))}
          </nav>
          <div>{topico && <ExplicacaoTopico topico={topico} d={d} neuronio={topico === 'neuronio' ? neur : null} ctx={ctx} />}</div>
        </div>
      </Modal>
    </div>
    </>
  )
}

function Status({ cond, cam, feito, tipos, rodando, ctx }: { cond: Condicao; cam: number; feito: boolean; tipos: string[]; rodando: boolean; ctx: Contexto }) {
  const full = tipos[cam] === 'full_attention'
  const ev = cond.evento
  let msg: string
  if (feito) msg = `Pronto: resposta final “${fmtTok(ctx.resposta)}”`
  else if (ev?.tipo === 'steering' && ev.camada === cam) msg = `⚡ Camada ${cam}: injetando o vetor de steering!`
  else if (ev?.tipo === 'knockout' && ev.camadas?.includes(cam)) msg = `Camada ${cam}: ${full ? 'atenção cheia' : 'DeltaNet'} bloqueada para “ ${ctx.nomePais}”`
  else if (ev?.tipo === 'ablit') msg = `Camada ${cam}: calculando… e apagando a direção “${ctx.nomePais}”`
  else if (cond.id === 'fr' || cond.id === 'de') {
    if (cam < 18) msg = `Camada ${cam}: ${full ? 'atenção cheia olhando todos os tokens' : 'DeltaNet atualizando a memória'}; o país ainda mora no token do sujeito`
    else if (cam < 23) msg = `Camada ${cam}: copiando o país para o último token…`
    else if (cam === 23) msg = 'Camada 23: atenção cheia traz a capital: a resposta aparece!'
    else if (cam === 26 || cam === 29) msg = `Camada ${cam}: MLP escreve a capital no vetor`
    else if (cam === 30) msg = 'Camada 30: MLP freia a confiança'
    else msg = `Camada ${cam}: refinando a resposta`
  } else msg = `Camada ${cam}: ${full ? 'atenção cheia' : 'DeltaNet'} + MLP calculando…`
  return (
    <div className="flex items-start gap-2 text-[13px] leading-snug h-[4em] overflow-hidden" aria-live="polite">
      <span className={`inline-block flex-none mt-1 w-2.5 h-2.5 rounded-full ${rodando ? 'calc' : ''}`} style={{ background: feito ? 'var(--ctl)' : 'var(--accent)' }} />
      <span key={msg} className="evento font-medium">{msg}</span>
    </div>
  )
}

// Painel de neurônios: 32 colunas × 12 neurônios reais do MLP (no último token)
function Rede({ sim, cond, t, nomePais, abrir }: { sim: DadosSim; cond: Condicao; t: number; nomePais: string; abrir: Abrir }) {
  const [ref, W0] = useLargura<HTMLDivElement>()
  const [hov, setHov] = useState<[number, number] | null>(null)
  const W = Math.max(W0, 600)
  const N = cond.neuronios[0].length
  const baixa = useJanelaBaixa()
  const H = baixa ? 228 : 284, mL = 92, mR = 104, top = 60, bot = 26
  const X = (l: number) => mL + (l / 31) * (W - mL - mR)
  const Y = (k: number) => top + (k + 0.5) * ((H - top - bot) / N)
  const cam = Math.max(0, Math.min(31, Math.floor(t)))
  const frac = t - Math.floor(t)
  const ev = cond.evento
  const xs = Math.min(X(31), X(cam) + (t >= 32 ? 0 : frac * (X(1) - X(0))))
  const arestas = useMemo(() => {
    const out: [number, number, number, number, number][] = []
    for (let l = 0; l < 31; l++) for (let k = 0; k < N; k++) for (const dk of [0, 3, -5]) {
      const k2 = (k + dk + N) % N
      out.push([l, X(l), Y(k), X(l + 1), Y(k2)])
    }
    return out
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [W, N])
  const cor = (v: number) => (v >= 0 ? `color-mix(in oklab, var(--fr) ${Math.round(18 + Math.min(1, v) * 82)}%, var(--bg))` : `color-mix(in oklab, var(--de) ${Math.round(18 + Math.min(1, -v) * 82)}%, var(--bg))`)
  const palpite = cond.top1[cam]
  return (
    <div className="rounded-2xl flex-none" style={{ background: 'var(--bg)' }}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 px-4 pt-2.5">
      <h3 className="text-[16px] font-bold m-0">A rede por dentro</h3>
      <BotaoInfo rotulo="Como ler esta rede" aoClicar={() => abrir('rede')} />
      <span className="text-[13px] muted">Clique em qualquer parte da rede para saber o que ela é.</span>
    </div>
    <div ref={ref} className="relative" style={{ overflowX: W0 < 600 ? 'auto' : 'hidden', overflowY: 'hidden' }} onMouseLeave={() => setHov(null)}>
      {W0 > 0 && (
        <svg width={W} height={H} role="img" aria-label={`Rede com 32 camadas; camada atual ${cam}. Clique nas partes para ver explicações.`} style={{ display: 'block' }}>
          <defs>
            <linearGradient id="varre" x1="0" x2="1"><stop offset="0" stopColor="var(--accent)" stopOpacity="0" /><stop offset="1" stopColor="var(--accent)" stopOpacity="0.22" /></linearGradient>
            <marker id="seta-fluxo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10Z" fill="var(--accent)" /></marker>
          </defs>
          {/* fundo: visão geral */}
          <rect className="clicavel" x={0} y={0} width={W} height={H} fill="transparent" onClick={() => abrir('rede')} />
          {/* área entre as camadas: fluxo residual */}
          <rect className="clicavel" x={mL - 14} y={top - 4} width={W - mL - mR + 28} height={H - top - bot + 8} rx="10" fill="transparent" onClick={() => abrir('fluxo')} />
          {/* faixa do fluxo residual */}
          <g className="clicavel" onClick={() => abrir('fluxo')}>
            <line x1={86} x2={W - mR + 6} y1={16} y2={16} stroke="var(--accent)" strokeWidth="2.5" strokeOpacity="0.55" markerEnd="url(#seta-fluxo)" />
            <line x1={86} x2={W - mR + 6} y1={16} y2={16} stroke="transparent" strokeWidth="18" />
            <text x={mL} y={11} fontSize="12" fontWeight="700" fill="var(--accent)" className="nostroke">fluxo residual: o vetor do último token passando pelas camadas</text>
          </g>
          {/* entrada */}
          <g className="clicavel" onClick={() => abrir('entrada')}>
            <rect x={10} y={H / 2 - 30} width={66} height={60} rx="12" fill="var(--panel)" />
            <text x={43} y={H / 2 - 8} fontSize="12" textAnchor="middle" fill="var(--muted)">entrada</text>
            <text x={43} y={H / 2 + 12} fontSize="13" fontWeight="700" textAnchor="middle" fill="var(--ink)">“… {nomePais.length > 7 ? nomePais.slice(0, 5) + '.' : nomePais} é”</text>
          </g>
          {/* conexões */}
          {arestas.map(([l, x1, y1, x2, y2], i) => (
            <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke={l < t - 1 ? 'var(--accent)' : 'var(--rule)'} strokeOpacity={l < t - 1 ? 0.16 : 0.5} strokeWidth="1" />
          ))}
          {/* frente de onda */}
          {t < 32 && <rect x={Math.max(mL - 20, xs - 70)} y={top - 14} width={Math.min(70, xs - mL + 20)} height={H - top - bot + 22} fill="url(#varre)" rx="6" />}
          {/* colunas */}
          {sim.tipos.map((tp, l) => {
            const full = tp === 'full_attention'
            const ativo = l <= t - 0.0001 || t >= 32
            const bloqueado = ev?.tipo === 'knockout' && ev.camadas?.includes(l)
            return (
              <g key={l}>
                {full && <rect className="clicavel" x={X(l) - 9} y={top - 10} width={18} height={H - top - bot + 18} rx="9" fill="var(--panel)" onClick={() => abrir('camadas')} />}
                {full && <g className="clicavel" transform={`translate(${X(l)},${top - 22})`} onClick={() => abrir('camadas')}><circle r="10" fill="transparent" /><ellipse rx="7" ry="4.2" fill="none" stroke="var(--muted)" strokeWidth="1.4" /><circle r="2" fill="var(--muted)" /></g>}
                {cond.neuronios[l].map((v, k) => (
                  <circle key={k} className="neur" cx={X(l)} cy={Y(k)} r={ativo ? 3 + Math.min(1, Math.abs(v)) * 4.5 : 3}
                    fill={ativo ? cor(v) : 'var(--neutral)'} stroke="var(--bg)" strokeWidth="1.5"
                    style={{ cursor: 'pointer' }} onMouseEnter={() => setHov([l, k])}
                    onClick={() => abrir('neuronio', { camada: l, id: sim.neuroniosIds[l][k], valor: v })} />
                ))}
                {bloqueado && <g className="clicavel" onClick={() => abrir('intervencao')} transform={`translate(${X(l)},${H - bot + 12})`}><circle r="7" fill="var(--bg)" stroke="var(--muted)" /><path d="M-3,-3L3,3M3,-3L-3,3" stroke="var(--ink)" strokeWidth="1.8" /></g>}
                {ev?.tipo === 'ablit' && ativo && <text className="clicavel" onClick={() => abrir('intervencao')} x={X(l)} y={H - bot + 16} fontSize="11" textAnchor="middle" fill="var(--muted)">−r̂</text>}
                {(l % 4 === 3 || l === 0) && !bloqueado && ev?.tipo !== 'ablit' && <text onClick={() => abrir('camadas')} x={X(l)} y={H - 10} fontSize="11" textAnchor="middle" fill="var(--muted)" className="num clicavel">{l}</text>}
              </g>
            )
          })}
          {/* injeção de steering */}
          {ev?.tipo === 'steering' && (
            <g className="clicavel" onClick={() => abrir('intervencao')} transform={`translate(${X(ev.camada)},${top - 24})`}>
              {t >= ev.camada && t < ev.camada + 1.5 && <circle r="14" fill="var(--fr)" className="onda" />}
              <circle r="11" fill={t >= ev.camada ? 'var(--fr)' : 'var(--bg)'} stroke="var(--fr)" strokeWidth="2" />
              <text y="4.5" fontSize="14" fontWeight="800" textAnchor="middle" fill={t >= ev.camada ? 'var(--bg)' : 'var(--fr)'} className="nostroke">+v</text>
            </g>
          )}
          {/* cursor da camada atual */}
          {t < 32 && <g className="clicavel" onClick={() => abrir('intervencao')}><circle cx={X(cam)} cy={top - 24} r="5" fill="var(--accent)" className="onda" /><circle cx={X(cam)} cy={top - 24} r="4" fill="var(--accent)" /></g>}
          {/* saída */}
          <g className="clicavel" onClick={() => abrir('resposta')} transform={`translate(${W - mR + 16},${H / 2 - 34})`}>
            <rect width={mR - 24} height={68} rx="12" fill={t >= 32 ? 'var(--fr-soft)' : 'var(--panel)'} />
            <text x={(mR - 24) / 2} y={20} fontSize="11" textAnchor="middle" fill="var(--muted)">{t >= 32 ? 'resposta' : 'palpite agora'}</text>
            <text key={palpite} className="evento" x={(mR - 24) / 2} y={44} fontSize="16" fontWeight="800" textAnchor="middle" fill="var(--ink)">{fmtTok(palpite).slice(0, 8)}</text>
            <text x={(mR - 24) / 2} y={60} fontSize="11" textAnchor="middle" fill="var(--muted)">{TRADUCAO[palpite] ? TRADUCAO[palpite].split(' (')[0].slice(0, 14) : ''}</text>
          </g>
        </svg>
      )}
      {hov && W0 > 0 && (
        <div className="tip" style={{ left: Math.min(X(hov[0]) + 12, W - 240), top: Y(hov[1]) < H / 2 ? Y(hov[1]) + 10 : Y(hov[1]) - 10, transform: Y(hov[1]) < H / 2 ? undefined : 'translateY(-100%)' }}>
          <b>Camada {hov[0]} · neurônio {sim.neuroniosIds[hov[0]][hov[1]]}</b> do MLP (de 12 288)<br />
          ativação relativa: {cond.neuronios[hov[0]][hov[1]].toFixed(2).replace('.', ',')}<br />
          <span className="opacity-75">coral = positiva, azul = negativa; tamanho = intensidade · clique para saber mais</span>
        </div>
      )}
    </div>
      <div className="flex flex-wrap gap-x-5 gap-y-1 px-4 pb-2.5 text-[12px] muted">
        <span>Cada bolinha é um neurônio real do MLP no último token (12 de 12 288 por camada).</span>
        <span className="inline-flex items-center gap-1"><svg width="16" height="10"><ellipse cx="8" cy="5" rx="6" ry="3.6" fill="none" stroke="var(--muted)" strokeWidth="1.4" /><circle cx="8" cy="5" r="1.6" fill="var(--muted)" /></svg>camada de atenção cheia</span>
      </div>
    </div>
  )
}

// Bússola: para onde o vetor aponta, entre a direção de saída de " Paris" e a de " Ber"
function Bussola({ cond, t, todas, d, abrir }: { cond: Condicao; t: number; todas: Condicao[]; d: Dados; abrir: Abrir }) {
  const [box, { w: W, h: H }] = useTamanho<HTMLDivElement>()
  const base = ['fr', 'de'].map((i) => todas.find((c) => c.id === i)!)
  const vals = [...base, cond].flatMap((c) => [...c.cParis, ...c.cBer])
  const lo = Math.min(...vals, 0) - 0.01, hi = Math.max(...vals) + 0.01
  const ox = 10, oy = 10, SW = W - 20, SH = H - 20
  const sx = (v: number) => ox + ((v - lo) / (hi - lo)) * SW
  const sy = (v: number) => oy + SH - ((v - lo) / (hi - lo)) * SH
  const n = Math.max(0, Math.min(32, t))
  const ponto = (c: Condicao, tt: number) => {
    const i = Math.max(0, Math.min(31, Math.floor(tt))), j = Math.min(31, i + 1), f = tt - Math.floor(tt)
    return [c.cParis[i] + (c.cParis[j] - c.cParis[i]) * f, c.cBer[i] + (c.cBer[j] - c.cBer[i]) * f]
  }
  const rastro = (c: Condicao, ate: number) => c.cParis.slice(0, Math.floor(ate) + 1).map((p, i) => `${i ? 'L' : 'M'}${sx(p)},${sy(c.cBer[i])}`).join('')
  const [px, py] = ponto(cond, Math.max(0, n - 0.0001))
  const lado = px >= py
  return (
    <div className="rounded-2xl p-3 px-4 flex flex-col min-h-0" style={{ background: 'var(--bg)' }}>
      <div className="flex items-center gap-2"><h3 className="text-[15px] font-bold m-0">Para onde o vetor está apontando</h3><BotaoInfo rotulo="Como ler a bússola" aoClicar={() => abrir('bussola')} /></div>
      <div ref={box} className="relative flex-1 min-h-[220px] lg:min-h-[120px] my-1.5">
        {W > 0 && H > 0 && (
          <svg width={W} height={H} className="absolute inset-0" role="img" aria-label={`Bússola: na camada ${Math.floor(n)} o vetor aponta mais para ${lado ? 'Paris' : d.meta.capitalContraste}`} style={{ display: 'block' }}>
            <path d={`M${sx(lo)},${sy(lo)}L${sx(hi)},${sy(lo)}L${sx(hi)},${sy(hi)}Z`} fill="var(--fr)" opacity="0.07" />
            <path d={`M${sx(lo)},${sy(lo)}L${sx(lo)},${sy(hi)}L${sx(hi)},${sy(hi)}Z`} fill="var(--de)" opacity="0.07" />
            <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} stroke="var(--rule)" strokeDasharray="4 4" />
            <line x1={sx(0)} x2={sx(0)} y1={sy(lo)} y2={sy(hi)} stroke="var(--grid)" />
            <line x1={sx(lo)} x2={sx(hi)} y1={sy(0)} y2={sy(0)} stroke="var(--grid)" />
            <text x={sx(hi) - 4} y={sy(lo) - 8} fontSize="13" fontWeight="700" textAnchor="end" fill="var(--ink)">lado Paris →</text>
            <text x={sx(lo) + 6} y={sy(hi) + 16} fontSize="13" fontWeight="700" fill="var(--ink)">↑ lado {d.meta.capitalContraste}</text>
            {/* referências */}
            {base.map((c) => <path key={c.id} d={rastro(c, 31)} fill="none" stroke={c.id === 'fr' ? 'var(--fr)' : 'var(--de)'} strokeWidth="1.5" strokeDasharray="3 4" opacity="0.55" />)}
            {/* rastro atual */}
            <path d={rastro(cond, n)} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" />
            {cond.cParis.slice(0, Math.floor(n) + 1).map((p, i) => (
              <circle key={i} cx={sx(p)} cy={sy(cond.cBer[i])} r={i % 4 === 3 ? 3.5 : 2.2} fill="var(--accent)" stroke="var(--bg)" strokeWidth="1" />
            ))}
            {/* seta */}
            <line x1={sx(0)} y1={sy(0)} x2={sx(px)} y2={sy(py)} stroke={lado ? 'var(--fr)' : 'var(--de)'} strokeWidth="3" strokeLinecap="round" />
            <circle cx={sx(px)} cy={sy(py)} r="8" fill={lado ? 'var(--fr)' : 'var(--de)'} stroke="var(--bg)" strokeWidth="2.5" />
            <text x={sx(px) + 12} y={sy(py) - 8} fontSize="12" fontWeight="700" fill="var(--ink)">camada {Math.min(31, Math.floor(n))}</text>
          </svg>
        )}
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] muted">
        <span className="inline-flex items-center gap-1.5"><svg width="18" height="8"><line x1="1" y1="4" x2="17" y2="4" stroke="var(--accent)" strokeWidth="2.5" /></svg>esta simulação</span>
        <span className="inline-flex items-center gap-1.5"><svg width="18" height="8"><line x1="1" y1="4" x2="17" y2="4" stroke="var(--fr)" strokeWidth="2" strokeDasharray="3 3" /></svg>França normal</span>
        <span className="inline-flex items-center gap-1.5"><svg width="18" height="8"><line x1="1" y1="4" x2="17" y2="4" stroke="var(--de)" strokeWidth="2" strokeDasharray="3 3" /></svg>{d.meta.paisContraste} normal</span>
      </div>
    </div>
  )
}

function Placar({ cond, ref_, t, d, tec, ctx, abrir }: { cond: Condicao; ref_: Condicao | null; t: number; d: Dados; tec: Tecnica; ctx: Contexto; abrir: Abrir }) {
  const [box, { w: W, h: H }] = useTamanho<HTMLDivElement>()
  const cam = Math.max(0, Math.min(31, Math.floor(t)))
  const pP = cond.pParis[cam], pB = cond.pBer[cam]
  const mL = 36, mR = 12
  const X = (l: number) => mL + (l / 31) * (W - mL - mR)
  const Y = (p: number) => 10 + (1 - p) * (H - 34)
  const linha = (vals: number[], ate: number) => vals.slice(0, ate + 1).map((v, i) => `${i ? 'L' : 'M'}${X(i)},${Y(v)}`).join('')
  const palpite = cond.top1[cam]
  return (
    <div className="rounded-2xl p-3 px-4 flex flex-col gap-2 min-h-0" style={{ background: 'var(--bg)' }}>
      <div className="flex items-center gap-2"><h3 className="text-[15px] font-bold m-0">Placar: o que o modelo diria agora</h3><BotaoInfo rotulo="Como ler o placar" aoClicar={() => abrir('placar')} /></div>
      <div className="flex items-end gap-4 flex-wrap">
        <div>
          <div className="text-[12px] muted">palpite na camada {cam} (logit lens)</div>
          <div key={palpite} className="evento display text-[28px]">{fmtTok(palpite)}</div>
          {TRADUCAO[palpite] && <div className="text-[12px] muted">{TRADUCAO[palpite]}</div>}
        </div>
      </div>
      {[{ r: '“ Paris”', v: pP, c: 'var(--fr)' }, { r: `“ ${d.meta.capitalContraste}”`, v: pB, c: 'var(--de)' }].map((b) => (
        <div key={b.r} className="grid grid-cols-[5.5em_minmax(0,1fr)_3.6em] items-center gap-2">
          <span className="text-[14px] font-semibold">{b.r}</span>
          <div className="h-4 rounded-full" style={{ background: 'var(--panel)' }}>
            <div className="h-4 rounded-full" style={{ width: `${Math.max(1, b.v * 100)}%`, background: b.c, transition: 'width .3s ease' }} />
          </div>
          <span className="text-[13px] num text-right">{pct(b.v, 0)}</span>
        </div>
      ))}
      <div ref={box} className="relative flex-1 min-h-[130px] lg:min-h-[80px]">
        {W > 0 && H > 0 && (
          <svg width={W} height={H} className="absolute inset-0" role="img" aria-label="Probabilidade de Paris ao longo das camadas" style={{ display: 'block' }}>
            {[0, 0.5, 1].map((v) => <g key={v}><line x1={mL} x2={W - mR} y1={Y(v)} y2={Y(v)} stroke="var(--grid)" /><text x={mL - 6} y={Y(v) + 4} fontSize="11" textAnchor="end" fill="var(--muted)">{pct(v, 0)}</text></g>)}
            {ref_ && <path d={linha(ctx.pais === 'fr' ? ref_.pParis : ref_.pBer, 31)} fill="none" stroke={ctx.pais === 'fr' ? 'var(--fr)' : 'var(--de)'} strokeWidth="1.5" strokeDasharray="3 4" opacity="0.6" />}
            <path d={linha(cond.pParis, cam)} fill="none" stroke="var(--fr)" strokeWidth="2.5" strokeLinejoin="round" />
            <path d={linha(cond.pBer, cam)} fill="none" stroke="var(--de)" strokeWidth="2.5" strokeLinejoin="round" />
            <circle cx={X(cam)} cy={Y(pP)} r="4.5" fill="var(--fr)" stroke="var(--bg)" strokeWidth="2" />
            {[0, 8, 16, 24, 31].map((l) => <text key={l} x={X(l)} y={H - 6} fontSize="11" textAnchor="middle" fill="var(--muted)">{l}</text>)}
          </svg>
        )}
      </div>
      <p className="so-alto text-[12px] muted m-0">
        {tec === 'normal' ? 'Linhas: p(Paris) e p(Berlim) pela leitura do logit lens em cada camada.'
          : `Tracejado: p(${ctx.capital}) no prompt da ${ctx.nomePais} sem intervenção, para comparar.`}
        {t >= 32 && <> Resposta final: <b>{pct(cond.final.pP)}</b> Paris, <b>{pct(cond.final.pB)}</b> {d.meta.capitalContraste}.</>}
      </p>
    </div>
  )
}
