import katex from 'katex'
import { Component, useMemo, type ReactNode } from 'react'
import { TRADUCAO, fmtTok } from './data'

// Barreira de erro: se uma seção falhar, só ela mostra um aviso; o resto da página continua
export class Protegido extends Component<{ nome: string; children: ReactNode }, { erro: string | null }> {
  state = { erro: null as string | null }
  static getDerivedStateFromError(e: unknown) { return { erro: e instanceof Error ? e.message : String(e) } }
  componentDidCatch(e: unknown) { console.error('Falha na seção', this.props.nome, e) }
  render() {
    if (!this.state.erro) return this.props.children
    return (
      <div className="band"><div className="wrap panel p-5">
        <p className="m-0 font-semibold">Esta parte ({this.props.nome}) não pôde ser desenhada.</p>
        <p className="m-0 mt-1 text-[14px] muted">{this.state.erro}</p>
        <button className="btn mt-3 px-4" type="button" onClick={() => this.setState({ erro: null })}>Tentar de novo</button>
      </div></div>
    )
  }
}

export function Secao({ id, numero, titulo, pergunta, children, faixa = false }: {
  id: string; numero: string; titulo: string; pergunta: string; children: ReactNode; faixa?: boolean
}) {
  return (
    <section id={id} className="band" style={faixa ? { background: 'var(--panel)' } : undefined}>
      <div className="wrap">
        <div className="rule-top pt-4 grid gap-1 md:grid-cols-[10rem_minmax(0,1fr)] md:gap-8">
          <div className="text-[14px] font-semibold muted num">{numero}</div>
          <div>
            <h2 className="display text-[clamp(28px,3.4vw,44px)]">{titulo}</h2>
            <p className="mt-2 text-[17px] muted max-w-[62ch]">{pergunta}</p>
          </div>
        </div>
        <div className="mt-8">{children}</div>
      </div>
    </section>
  )
}

// Fórmula em KaTeX + legenda de cada símbolo em português
export function Formula({ tex, legenda, titulo }: { tex: string; legenda?: [string, string][]; titulo?: string }) {
  const html = useMemo(() => katex.renderToString(tex, { displayMode: true, throwOnError: false, strict: false }), [tex])
  return (
    <figure className="m-0">
      {titulo && <figcaption className="text-[13px] font-semibold mb-1.5">{titulo}</figcaption>}
      <div className="formula" dangerouslySetInnerHTML={{ __html: html }} />
      {legenda && (
        <dl className="mt-2 grid gap-x-3 gap-y-1 text-[14px]" style={{ gridTemplateColumns: 'max-content minmax(0,1fr)' }}>
          {legenda.map(([s, d]) => (
            <div key={s} className="contents">
              <dt><Tex s={s} /></dt>
              <dd className="m-0 muted">{d}</dd>
            </div>
          ))}
        </dl>
      )}
    </figure>
  )
}

export function Tex({ s }: { s: string }) {
  const html = useMemo(() => katex.renderToString(s, { throwOnError: false, strict: false }), [s])
  return <span dangerouslySetInnerHTML={{ __html: html }} />
}

export function Seg<T extends string | number>({ valor, opcoes, aoMudar, rotulo }: {
  valor: T; opcoes: { v: T; r: ReactNode }[]; aoMudar: (v: T) => void; rotulo: string
}) {
  return (
    <div className="seg" role="group" aria-label={rotulo}>
      {opcoes.map((o) => (
        <button key={String(o.v)} type="button" aria-pressed={o.v === valor} onClick={() => aoMudar(o.v)}>{o.r}</button>
      ))}
    </div>
  )
}

export function Token({ t, tipo }: { t: string; tipo?: 'fr' | 'last' }) {
  const trad = TRADUCAO[t]
  return (
    <span className={`tok ${tipo ?? ''}`} title={trad}>
      {fmtTok(t)}
      {trad && <sup className="ml-0.5 text-[10px] opacity-70">?</sup>}
    </span>
  )
}

export function ListaTokens({ toks, max = 6 }: { toks: string[]; max?: number }) {
  return (
    <span className="inline-flex flex-wrap gap-1">
      {toks.slice(0, max).map((t, i) => <Token key={i} t={t} />)}
    </span>
  )
}

export function Nota({ titulo, children, tom = 'neutro' }: { titulo?: string; children: ReactNode; tom?: 'neutro' | 'alerta' | 'achado' }) {
  const borda = tom === 'achado' ? 'var(--fr)' : tom === 'alerta' ? 'var(--muted)' : 'var(--ink)'
  return (
    <div className="pl-4 py-1 text-[15px]" style={{ borderLeft: `3px solid ${borda}` }}>
      {titulo && <div className="font-bold mb-0.5">{titulo}</div>}
      <div className="muted">{children}</div>
    </div>
  )
}

export function Numero({ rotulo, valor, sub }: { rotulo: string; valor: ReactNode; sub?: ReactNode }) {
  return (
    <div>
      <div className="text-[13px] muted">{rotulo}</div>
      <div className="display num text-[clamp(28px,3vw,40px)]">{valor}</div>
      {sub && <div className="text-[13px] muted">{sub}</div>}
    </div>
  )
}

export function Cartao({ titulo, children, className = '' }: { titulo?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={`panel p-4 sm:p-5 ${className}`}>
      {titulo && <h3 className="text-[15px] font-bold mb-3">{titulo}</h3>}
      {children}
    </div>
  )
}

export function Geracao({ texto, rotulo }: { texto: string; rotulo?: string }) {
  return (
    <div className="text-[15px]">
      {rotulo && <div className="text-[13px] muted mb-1">{rotulo}</div>}
      <span className="font-mono text-[14px] px-2 py-1 rounded-md inline-block" style={{ background: 'var(--bg)', border: '1px solid var(--rule)', whiteSpace: 'pre-wrap' }}>
        {texto.replace(/\n/g, '↵ ')}
      </span>
    </div>
  )
}
