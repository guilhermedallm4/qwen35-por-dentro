import { useEffect, useState } from 'react'
import { useDados, pct, type Dados } from './data'
import { Simulador } from './simulador'
import { Formula, Numero, Protegido, Token } from './ui'
import { SecaoLente, SecaoGeometria, SecaoSondas } from './secoesLeitura'
import { SecaoSAE } from './secaoSAE'
import { SecaoCircuito } from './secaoCircuito'
import { SecaoSteering, SecaoAtencao, SecaoAbliteracao } from './secoesIntervencao'
import { SecaoMetodo } from './secaoMetodo'

export interface Props { d: Dados; camada: number; setCamada: (c: number) => void }

const LINKS = [
  ['mapa', 'Mapa'], ['lente', 'Logit lens'], ['geometria', 'Direção'], ['sondas', 'Sondas'], ['sae', 'SAEs'],
  ['circuito', 'Circuito'], ['steering', 'Steering'], ['atencao', 'Atenção'], ['abliteracao', 'Abliteração'], ['metodo', 'Fórmulas'],
] as const

export default function App() {
  const { dados, erro, prog } = useDados()
  const [camada, setCamadaRaw] = useState(23)
  const setCamada = (c: number) => setCamadaRaw(Math.max(0, Math.min(31, c)))

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const alvo = e.target as HTMLElement
      if (alvo.closest('input,select,textarea,[role=group]')) return
      if (e.key === 'ArrowRight') setCamadaRaw((c) => Math.min(31, c + 1))
      if (e.key === 'ArrowLeft') setCamadaRaw((c) => Math.max(0, c - 1))
    }
    window.addEventListener('keydown', k)
    // links internos (#secao): rolar até a seção sem navegar. Em iframes/sandbox ou com <base> injetada,
    // um href="#x" pode virar navegação para outro documento e deixar a tela em branco.
    const clique = (e: MouseEvent) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
      const a = (e.target as HTMLElement).closest?.('a[href^="#"]') as HTMLAnchorElement | null
      if (!a) return
      const id = decodeURIComponent(a.getAttribute('href')!.slice(1))
      const alvo = id ? document.getElementById(id) : null
      if (!alvo) return
      e.preventDefault()
      const suave = !window.matchMedia('(prefers-reduced-motion: reduce)').matches
      alvo.scrollIntoView({ behavior: suave ? 'smooth' : 'auto', block: 'start' })
      try { history.replaceState(history.state, '', location.pathname + location.search + '#' + id) } catch { /* sandbox sem acesso ao histórico */ }
    }
    document.addEventListener('click', clique)
    return () => { window.removeEventListener('keydown', k); document.removeEventListener('click', clique) }
  }, [])

  // ao abrir com #secao na URL, a seção só existe depois que os dados chegam: rolar então
  const carregou = !!dados
  useEffect(() => {
    if (!carregou) return
    const id = decodeURIComponent(location.hash.slice(1))
    if (id) requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: 'start' }))
  }, [carregou])

  if (erro) return <p className="band">Não foi possível carregar os dados: {erro}</p>
  if (!dados) return (
    <div className="band wrap">
      <p className="text-[17px]">Carregando as medições do Qwen3.5-9B… {Math.round(prog * 100)}%</p>
      <div className="h-1 mt-3 rounded" style={{ background: 'var(--rule)' }}><div className="h-1 rounded" style={{ width: `${prog * 100}%`, background: 'var(--fr)' }} /></div>
    </div>
  )
  const p: Props = { d: dados, camada, setCamada }
  return (
    <>
      <Barra {...p} />
      <main>
        <Protegido nome="início"><Heroi {...p} /></Protegido>
        <Protegido nome="fluxo residual"><Primer {...p} /></Protegido>
        <Protegido nome="logit lens"><SecaoLente {...p} /></Protegido>
        <Protegido nome="direção"><SecaoGeometria {...p} /></Protegido>
        <Protegido nome="sondas"><SecaoSondas {...p} /></Protegido>
        <Protegido nome="SAEs"><SecaoSAE {...p} /></Protegido>
        <Protegido nome="circuito"><SecaoCircuito {...p} /></Protegido>
        <Protegido nome="steering"><SecaoSteering {...p} /></Protegido>
        <Protegido nome="atenção"><SecaoAtencao {...p} /></Protegido>
        <Protegido nome="abliteração"><SecaoAbliteracao {...p} /></Protegido>
        <Protegido nome="fórmulas"><SecaoMetodo {...p} /></Protegido>
      </main>
      <footer className="band" style={{ background: 'var(--panel)', color: 'var(--muted)' }}>
        <div className="wrap grid gap-2 text-[14px] md:grid-cols-2">
          <p className="m-0">Medições reais do Qwen/Qwen3.5-9B (bf16, RTX 5090), extraídas com hooks no Hugging Face Transformers. SAEs: Qwen-Scope (SAE-Res-Qwen3.5-9B-Base-W64K-L0_50).</p>
          <p className="m-0 md:text-right">Código e pipeline no repositório <span className="font-mono">qwen35-por-dentro</span>.</p>
        </div>
      </footer>
    </>
  )
}

function Barra({ d, camada, setCamada }: Props) {
  const tipo = d.meta.tipos[camada] === 'full_attention' ? 'atenção cheia' : 'atenção linear (DeltaNet)'
  return (
    <header className="sticky top-0 z-40 border-b" style={{ background: 'color-mix(in oklab, var(--bg) 92%, transparent)', backdropFilter: 'blur(8px)', borderColor: 'var(--rule)' }}>
      <div className="wrap px-4 py-2 flex flex-wrap items-center gap-x-5 gap-y-2">
        <a href="#mapa" className="font-extrabold text-[15px] no-underline" style={{ color: 'var(--ink)', fontFamily: 'var(--font-display)' }}>Qwen3.5 por dentro</a>
        <div className="flex items-center gap-2 flex-1 min-w-[260px]">
          <button className="btn" type="button" aria-label="Camada anterior" onClick={() => setCamada(camada - 1)}>−</button>
          <label className="flex-1 flex items-center gap-3">
            <span className="text-[13px] muted whitespace-nowrap">Camada</span>
            <input id="camada-global" type="range" min={0} max={31} value={camada} onChange={(e) => setCamada(+e.target.value)} aria-valuetext={`camada ${camada}, ${tipo}`} />
          </label>
          <button className="btn" type="button" aria-label="Próxima camada" onClick={() => setCamada(camada + 1)}>+</button>
          <div className="w-[9.5rem] leading-tight">
            <div className="font-extrabold num text-[18px]">{camada}<span className="muted font-semibold text-[14px]"> / 31</span></div>
            <div className="text-[12px] muted whitespace-nowrap">{tipo}</div>
          </div>
        </div>
      </div>
      <nav className="wrap px-4 pb-2 flex gap-4 overflow-x-auto text-[14px]" aria-label="Seções">
        {LINKS.map(([id, r]) => <a key={id} href={`#${id}`} className="whitespace-nowrap no-underline hover:underline" style={{ color: 'var(--muted)' }}>{r}</a>)}
      </nav>
    </header>
  )
}

function Heroi(p: Props) {
  const { d } = p
  const m = d.meta
  const lens = d.lens.fr.ultimo
  const primeira = lens.findIndex((x) => x.rankParis === 1) - 1
  const mapa = d.patching.residuo
  const pos = m.posSujeito, ult = m.tokensFR.length - 1
  const meio = mapa.findIndex((linha) => linha[ult] > linha[pos]) - 1
  return (
    <section id="mapa" className="band pb-6">
      <div className="wrap">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] items-end">
          <div>
            <h1 className="display text-[clamp(34px,4.6vw,56px)] max-w-[20ch]">Como o Qwen3.5-9B vai de “França” até “Paris”</h1>
            <p className="mt-3 text-[17px] max-w-[64ch] muted">
              Acompanhamos um único prompt pelas 32 camadas do modelo e medimos, em cada uma, o que o vetor do fluxo residual
              carrega, por onde a informação passa e o que acontece quando mexemos nele.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-4">
            <Numero rotulo="p(“ Paris”) no fim" valor={pct(m.pParisFR)} />
            <Numero rotulo="Paris vira o top-1" valor={`camada ${primeira}`} sub="logit lens no último token" />
            <Numero rotulo="Informação muda de token" valor={`≈ ${meio}`} sub="do sujeito para o último" />
            <Numero rotulo="Camadas" valor="32" sub="24 lineares + 8 cheias" />
          </div>
        </div>
        <div className="mt-6 flex flex-wrap gap-1 items-center">
          {m.tokensFR.map((t, i) => <Token key={i} t={t} tipo={i >= m.iniSujeito && i <= m.posSujeito ? 'fr' : i === ult ? 'last' : undefined} />)}
          <span className="mx-2 muted">→</span>
          <span className="tok fr" style={{ fontWeight: 700 }}>␣Paris</span>
          <span className="text-[13px] muted ml-2">contraste: “{m.paisContraste}” → “ {m.capitalContraste}”</span>
        </div>
        <Simulador d={d} />
      </div>
    </section>
  )
}

function Primer({ d }: Props) {
  return (
    <section className="band" style={{ background: 'var(--panel)' }}>
      <div className="wrap grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <h2 className="display text-[clamp(26px,3vw,36px)]">O fluxo residual em um minuto</h2>
          <p className="mt-3 text-[16px] max-w-[62ch]">
            Cada token vira um vetor de {d.meta.dModel.toLocaleString('pt-BR')} números. Esse vetor atravessa as 32 camadas
            como uma esteira: cada camada <b>lê</b> o vetor, calcula uma correção e a <b>soma</b> de volta. Nada é apagado; tudo o
            que uma camada escreve fica disponível para as seguintes. Por isso dá para “ler” o vetor no meio do caminho.
          </p>
          <p className="mt-3 text-[16px] max-w-[62ch]">
            No Qwen3.5 cada camada tem duas peças. O <b>misturador</b> traz informação de outros tokens: em 24 camadas é uma
            atenção linear (Gated DeltaNet, um estado recorrente que resume o passado) e a cada quatro camadas é uma atenção
            cheia, que pode olhar diretamente qualquer token anterior. Depois vem o <b>MLP</b>, que trabalha só no próprio
            token e funciona como uma memória de associações.
          </p>
        </div>
        <div className="grid gap-4 content-start">
          <Formula titulo="Uma camada l"
            tex={String.raw`\begin{aligned} h' &= h^{(l-1)} + \mathrm{Misturador}_l\big(\mathrm{RMSNorm}(h^{(l-1)})\big)\\ h^{(l)} &= h' + \mathrm{MLP}_l\big(\mathrm{RMSNorm}(h')\big)\end{aligned}`}
            legenda={[[String.raw`h^{(l)}`, 'vetor do fluxo residual depois da camada l (um por token)'], [String.raw`\mathrm{Misturador}`, 'Gated DeltaNet (camadas 0–2, 4–6, …) ou atenção cheia (3, 7, 11, …, 31)']]} />
          <Formula titulo="A saída do modelo"
            tex={String.raw`p(\text{token}) = \mathrm{softmax}\big(W_U\,\mathrm{RMSNorm}(h^{(31)})\big)`}
            legenda={[[String.raw`W_U`, `matriz de “unembedding”: um vetor por palavra do vocabulário (${d.meta.vocab.toLocaleString('pt-BR')} tokens)`]]} />
        </div>
      </div>
    </section>
  )
}
