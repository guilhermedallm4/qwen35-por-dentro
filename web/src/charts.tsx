// Gráficos em SVG/HTML desenhados no tamanho real do contêiner (ResizeObserver), com hover e clique.
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'

export function useLargura<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [w, setW] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(el.clientWidth))
    ro.observe(el)
    setW(el.clientWidth)
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

const escala = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0)

function ticks(d0: number, d1: number, n = 4) {
  const passo0 = (d1 - d0) / n
  const mag = 10 ** Math.floor(Math.log10(Math.abs(passo0) || 1))
  const passo = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= passo0) ?? passo0
  const out: number[] = []
  for (let v = Math.ceil(d0 / passo) * passo; v <= d1 + 1e-9; v += passo) out.push(+v.toFixed(10))
  return out
}

export interface Serie { id: string; nome: string; cor: string; valores: (number | null)[]; tracejado?: boolean; area?: boolean }

export function Legenda({ series }: { series: { nome: string; cor: string; tracejado?: boolean }[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] muted">
      {series.map((s) => (
        <span key={s.nome} className="inline-flex items-center gap-1.5">
          <svg width="18" height="8" aria-hidden><line x1="1" y1="4" x2="17" y2="4" stroke={s.cor} strokeWidth="2.5" strokeLinecap="round" strokeDasharray={s.tracejado ? '3 3' : undefined} /></svg>
          {s.nome}
        </span>
      ))}
    </div>
  )
}

interface LinhaProps {
  x: number[]                       // valores de x (camadas)
  series: Serie[]
  y0?: number; y1?: number
  altura?: number
  fmtY?: (v: number) => string
  fmtX?: (v: number) => string
  selecionado?: number
  aoSelecionar?: (x: number) => void
  faixas?: { de: number; ate: number; rotulo: string }[]
  marcas?: { x: number; rotulo: string }[]
  rotuloY?: string
  legenda?: boolean
}

export function GraficoLinha({ x, series, y0, y1, altura = 260, fmtY = (v) => String(v), fmtX = (v) => String(v), selecionado, aoSelecionar, faixas = [], marcas = [], rotuloY, legenda = true }: LinhaProps) {
  const [ref, W] = useLargura<HTMLDivElement>()
  const [hx, setHx] = useState<number | null>(null)
  const vals = series.flatMap((s) => s.valores.filter((v): v is number => v != null))
  const lo = y0 ?? Math.min(0, ...vals)
  const hi = y1 ?? Math.max(...vals) * 1.05
  const m = { l: 44, r: 16, t: 12, b: 28 }
  const H = altura
  const sx = escala(x[0], x[x.length - 1], m.l, Math.max(m.l + 10, W - m.r))
  const sy = escala(lo, hi, H - m.b, m.t)
  const passoX = Math.max(1, Math.ceil(x.length / (W < 520 ? 5 : 9)))
  const ix = (px: number) => {
    let best = 0
    x.forEach((v, i) => { if (Math.abs(sx(v) - px) < Math.abs(sx(x[best]) - px)) best = i })
    return best
  }
  const caminho = (s: Serie) => {
    let d = ''
    s.valores.forEach((v, i) => { if (v == null) return; d += `${d && s.valores[i - 1] != null ? 'L' : 'M'}${sx(x[i]).toFixed(1)},${sy(v).toFixed(1)}` })
    return d
  }
  const hi_ = hx != null ? hx : null
  return (
    <div>
      {legenda && series.length > 1 && <div className="mb-2"><Legenda series={series.map((s) => ({ nome: s.nome, cor: s.cor, tracejado: s.tracejado }))} /></div>}
      <div ref={ref} className="relative" style={{ height: H }}
        onMouseLeave={() => setHx(null)}>
        {W > 0 && (
          <svg width={W} height={H} role="img" aria-label={`Gráfico por camada: ${series.map((s) => s.nome).join(', ')}`}
            onMouseMove={(e) => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(); setHx(ix(e.clientX - r.left)) }}
            onClick={() => { if (hx != null && aoSelecionar) aoSelecionar(x[hx]) }}
            style={{ cursor: aoSelecionar ? 'pointer' : 'default', display: 'block' }}>
            {faixas.map((f) => (
              <g key={f.rotulo}>
                <rect x={sx(f.de)} y={m.t} width={Math.max(0, sx(f.ate) - sx(f.de))} height={H - m.t - m.b} fill="var(--panel)" />
                <text x={sx(f.de) + 4} y={m.t + 14} fontSize="12" fill="var(--muted)">{f.rotulo}</text>
              </g>
            ))}
            {ticks(lo, hi).map((t) => (
              <g key={t}>
                <line x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
                <text x={m.l - 6} y={sy(t) + 4} fontSize="12" textAnchor="end" fill="var(--muted)" className="num">{fmtY(t)}</text>
              </g>
            ))}
            {x.filter((_, i) => i % passoX === 0).map((v) => (
              <text key={v} x={sx(v)} y={H - 8} fontSize="12" textAnchor="middle" fill="var(--muted)" className="num">{fmtX(v)}</text>
            ))}
            {rotuloY && <text x={m.l} y={m.t - 2} fontSize="12" fill="var(--muted)" className="nostroke">{rotuloY}</text>}
            {marcas.map((mk) => (
              <g key={mk.rotulo}>
                <line x1={sx(mk.x)} x2={sx(mk.x)} y1={m.t} y2={H - m.b} stroke="var(--ink)" strokeDasharray="2 3" />
                <text x={sx(mk.x) + 4} y={H - m.b - 6} fontSize="12" fill="var(--ink)">{mk.rotulo}</text>
              </g>
            ))}
            {selecionado != null && selecionado >= x[0] && (
              <line x1={sx(selecionado)} x2={sx(selecionado)} y1={m.t} y2={H - m.b} stroke="var(--ink)" strokeWidth="1.5" />
            )}
            {series.map((s) => s.area && (
              <path key={s.id + 'a'} d={`${caminho(s)}L${sx(x[x.length - 1])},${sy(lo)}L${sx(x[0])},${sy(lo)}Z`} fill={s.cor} opacity="0.1" />
            ))}
            {series.map((s) => (
              <path key={s.id} d={caminho(s)} fill="none" stroke={s.cor} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.tracejado ? '4 4' : undefined} />
            ))}
            {selecionado != null && series.map((s) => {
              const i = x.indexOf(selecionado); const v = i >= 0 ? s.valores[i] : null
              return v == null ? null : <circle key={s.id + 's'} cx={sx(selecionado)} cy={sy(v)} r="4.5" fill={s.cor} stroke="var(--bg)" strokeWidth="2" />
            })}
            {hi_ != null && <line x1={sx(x[hi_])} x2={sx(x[hi_])} y1={m.t} y2={H - m.b} stroke="var(--muted)" strokeWidth="1" />}
          </svg>
        )}
        {hi_ != null && W > 0 && (
          <div className="tip" style={{ left: Math.min(sx(x[hi_]) + 12, W - 200), top: 8 }}>
            <b>Camada {fmtX(x[hi_])}</b>
            {series.map((s) => s.valores[hi_] != null && (
              <div key={s.id} className="flex items-center gap-2 num">
                <span style={{ width: 10, height: 3, background: s.cor, display: 'inline-block', borderRadius: 2 }} />
                {s.nome}: {fmtY(s.valores[hi_] as number)}
              </div>
            ))}
            {aoSelecionar && <div className="opacity-70 text-[12px] mt-1">clique para ir a esta camada</div>}
          </div>
        )}
      </div>
    </div>
  )
}

// Barras horizontais em HTML (rótulo | barra | valor)
export function Barras({ itens, max, cor = 'var(--ink)', fmt = (v) => String(v), largRotulo = '9em' }: {
  itens: { rotulo: ReactNode; valor: number; cor?: string; titulo?: string }[]; max?: number; cor?: string; fmt?: (v: number) => string; largRotulo?: string
}) {
  const mx = max ?? Math.max(...itens.map((i) => Math.abs(i.valor)), 1e-9)
  return (
    <div className="grid gap-1.5" style={{ gridTemplateColumns: `${largRotulo} minmax(0,1fr) auto` }}>
      {itens.map((it, k) => (
        <div key={k} className="contents" title={it.titulo}>
          <div className="text-[14px] truncate self-center">{it.rotulo}</div>
          <div className="self-center h-4 relative">
            <div className="h-full" style={{ width: `${Math.max(0.5, (Math.abs(it.valor) / mx) * 100)}%`, background: it.cor ?? cor, borderRadius: '0 4px 4px 0' }} />
          </div>
          <div className="text-[13px] num self-center text-right muted whitespace-nowrap">{fmt(it.valor)}</div>
        </div>
      ))}
    </div>
  )
}

// Barras divergentes centradas em zero (valores positivos à direita)
export function BarrasDiv({ itens, fmt = (v) => v.toFixed(2), largRotulo = '7em', corPos = 'var(--fr)', corNeg = 'var(--de)' }: {
  itens: { rotulo: ReactNode; valor: number; destaque?: boolean }[]; fmt?: (v: number) => string; largRotulo?: string; corPos?: string; corNeg?: string
}) {
  const mx = Math.max(...itens.map((i) => Math.abs(i.valor)), 1e-9)
  return (
    <div className="grid gap-y-1 gap-x-2" style={{ gridTemplateColumns: `${largRotulo} minmax(0,1fr) minmax(0,1fr) 3.6em` }}>
      {itens.map((it, k) => (
        <div key={k} className="contents">
          <div className={`text-[13px] self-center num ${it.destaque ? 'font-bold' : 'muted'}`}>{it.rotulo}</div>
          <div className="h-3.5 self-center flex justify-end">
            {it.valor < 0 && <div style={{ width: `${(-it.valor / mx) * 100}%`, background: corNeg, borderRadius: '4px 0 0 4px' }} />}
          </div>
          <div className="h-3.5 self-center border-l" style={{ borderColor: 'var(--muted)' }}>
            {it.valor > 0 && <div className="h-full" style={{ width: `${(it.valor / mx) * 100}%`, background: corPos, borderRadius: '0 4px 4px 0' }} />}
          </div>
          <div className="text-[12px] num self-center text-right muted">{fmt(it.valor)}</div>
        </div>
      ))}
    </div>
  )
}

// Mapa de calor em SVG com tooltip
export function MapaCalor({ linhas, colunas, valores, cor, min = 0, max, fmt = (v) => v.toFixed(2), altCelula = 18, rotuloLinha, aoClicarLinha, linhaSel, larguraRotulo = 64, dica }: {
  linhas: string[]; colunas: string[]; valores: number[][]; cor: (t: number) => string; min?: number; max?: number
  fmt?: (v: number) => string; altCelula?: number; rotuloLinha?: (i: number) => string; aoClicarLinha?: (i: number) => void
  linhaSel?: number; larguraRotulo?: number; dica?: (i: number, j: number, v: number) => ReactNode
}) {
  const [ref, W] = useLargura<HTMLDivElement>()
  const [h, setH] = useState<[number, number] | null>(null)
  const mx = max ?? Math.max(...valores.flat(), 1e-9)
  const topo = 64
  const cw = Math.max(8, (W - larguraRotulo - 4) / colunas.length)
  const H = topo + linhas.length * altCelula + 4
  return (
    <div ref={ref} className="relative" onMouseLeave={() => setH(null)}>
      {W > 0 && (
        <svg width={W} height={H} style={{ display: 'block' }}>
          {colunas.map((c, j) => (
            <text key={j} transform={`translate(${larguraRotulo + j * cw + cw / 2},${topo - 6}) rotate(-55)`} fontSize="12" fill="var(--muted)">{c}</text>
          ))}
          {linhas.map((l, i) => (
            <g key={i} onClick={() => aoClicarLinha?.(i)} style={{ cursor: aoClicarLinha ? 'pointer' : 'default' }}>
              <text x={larguraRotulo - 6} y={topo + i * altCelula + altCelula * 0.7} fontSize="12" textAnchor="end"
                fill={linhaSel === i ? 'var(--ink)' : 'var(--muted)'} fontWeight={linhaSel === i ? 700 : 400} className="num">{rotuloLinha ? rotuloLinha(i) : l}</text>
              {valores[i].map((v, j) => (
                <rect key={j} x={larguraRotulo + j * cw + 1} y={topo + i * altCelula + 1} width={cw - 2} height={altCelula - 2} rx="2"
                  fill={cor(Math.max(0, Math.min(1, (v - min) / (mx - min || 1))))}
                  onMouseEnter={() => setH([i, j])} />
              ))}
              {linhaSel === i && <rect x={larguraRotulo} y={topo + i * altCelula} width={colunas.length * cw} height={altCelula} fill="none" stroke="var(--ink)" strokeWidth="1.5" rx="3" />}
            </g>
          ))}
        </svg>
      )}
      {h && W > 0 && (
        <div className="tip" style={{ left: Math.min(larguraRotulo + h[1] * cw + cw, W - 220), top: topo + h[0] * altCelula + altCelula + 4 }}>
          {dica ? dica(h[0], h[1], valores[h[0]][h[1]]) : <><b>{linhas[h[0]]}</b> · {colunas[h[1]]}<br />{fmt(valores[h[0]][h[1]])}</>}
        </div>
      )}
    </div>
  )
}

// Rampas de cor (sequencial de um matiz; t em [0,1])
export const rampa = (cor: string) => (t: number) => `color-mix(in oklab, ${cor} ${Math.round(6 + t * 94)}%, var(--bg))`

// Dispersão 2D simples
export function Dispersao({ pontos, altura = 320, dica }: {
  pontos: { x: number; y: number; cor: string; r?: number; rotulo?: string; forte?: boolean; anel?: boolean }[]; altura?: number
  dica?: (i: number) => ReactNode
}) {
  const [ref, W] = useLargura<HTMLDivElement>()
  const [h, setH] = useState<number | null>(null)
  const xs = pontos.map((p) => p.x), ys = pontos.map((p) => p.y)
  const pad = 0.12
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)]
  const dx = (x1 - x0) * pad || 1, dy = (y1 - y0) * pad || 1
  const sx = escala(x0 - dx, x1 + dx, 12, W - 12), sy = escala(y0 - dy, y1 + dy, altura - 12, 12)
  const ordem = pontos.map((_, i) => i).sort((a, b) => Number(!!pontos[a].forte) - Number(!!pontos[b].forte))
  // rótulos: os fortes primeiro; um rótulo que colidiria com outro já posto fica só no tooltip
  const caixas: [number, number, number, number][] = []
  const mostra = new Set<number>()
  ;[...ordem].reverse().forEach((i) => {
    const p = pontos[i]
    if (!p.rotulo || W === 0) return
    const x = sx(p.x) + (p.r ?? 5) + 5, y = sy(p.y) - 8, w = p.rotulo.length * 6.6, h = 16
    if (caixas.some(([a, b, c, e]) => x < a + c && a < x + w && y < b + e && b < y + h)) return
    caixas.push([x, y, w, h]); mostra.add(i)
  })
  return (
    <div ref={ref} className="relative" style={{ height: altura }} onMouseLeave={() => setH(null)}>
      {W > 0 && (
        <svg width={W} height={altura} style={{ display: 'block' }}>
          <line x1={sx(0)} x2={sx(0)} y1={8} y2={altura - 8} stroke="var(--grid)" />
          <line x1={8} x2={W - 8} y1={sy(0)} y2={sy(0)} stroke="var(--grid)" />
          {ordem.map((i) => {
            const p = pontos[i]
            return (
              <g key={i} className="train" style={{ transform: `translate(${sx(p.x)}px,${sy(p.y)}px)` }} onMouseEnter={() => setH(i)}>
                <circle r={(p.r ?? 5) + 6} fill="transparent" />
                <circle r={p.r ?? 5} fill={p.anel ? 'var(--bg)' : p.cor} stroke={p.anel ? p.cor : 'var(--bg)'} strokeWidth={p.anel ? 2.5 : 2} />
                {p.rotulo && mostra.has(i) && <text x={(p.r ?? 5) + 5} y={4} fontSize="12" fontWeight={p.forte ? 700 : 400} fill={p.forte ? 'var(--ink)' : 'var(--muted)'}>{p.rotulo}</text>}
              </g>
            )
          })}
        </svg>
      )}
      {h != null && dica && W > 0 && (
        <div className="tip" style={{ left: Math.min(sx(pontos[h].x) + 14, W - 220), top: Math.max(0, sy(pontos[h].y) - 10) }}>{dica(h)}</div>
      )}
    </div>
  )
}
