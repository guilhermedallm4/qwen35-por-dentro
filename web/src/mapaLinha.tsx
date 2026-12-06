import type { Props } from './App'
import { useLargura } from './charts'
import { pct } from './data'

// O mapa da linha: duas vias (sujeito e último token), espessura = parcela causal medida por patching.
export function MapaLinha({ d, camada, setCamada }: Props) {
  const [ref, W0] = useLargura<HTMLDivElement>()
  const W = Math.max(W0, 680)
  const m = d.meta
  const pos = m.posSujeito, ult = m.tokensFR.length - 1
  const res = d.patching.residuo
  const s = res.slice(1).map((l) => Math.max(0, l[pos]))
  const u = res.slice(1).map((l) => Math.max(0, l[ult]))
  const lens = d.lens.fr.ultimo.slice(1).map((x) => x.pParis)
  const mixU = d.patching.componentes.map((c) => c.mixerUlt)
  const H = 330, mL = 112, mR = 120
  const X = (l: number) => mL + (l / 31) * (W - mL - mR)
  const yS = 92, yU = 196, yP0 = 300, yP1 = 232
  const larg = (v: number) => 3 + v * 16
  const segs = (vals: number[], y: number, cor: string) => vals.slice(0, -1).map((v, l) => (
    <line key={l} x1={X(l)} x2={X(l + 1)} y1={y} y2={y} stroke={cor} strokeWidth={larg((v + vals[l + 1]) / 2)} strokeLinecap="round" opacity={0.15 + 0.85 * Math.min(1, (v + vals[l + 1]) / 2 + 0.05)} />
  ))
  const transf = mixU.map((v, l) => ({ l, v })).filter((x) => x.v > 0.05)
  const area = `M${X(0)},${yP0}` + lens.map((v, l) => `L${X(l)},${yP0 - v * (yP0 - yP1)}`).join('') + `L${X(31)},${yP0}Z`
  return (
    <div className="mt-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-[15px] m-0"><b>Onde a informação “França” está, camada a camada.</b> <span className="muted">Espessura da via = quanto da resposta volta quando copiamos o estado daquele ponto do prompt da França para o da Alemanha (activation patching).</span></p>
        <p className="text-[13px] muted m-0">Clique numa estação para escolher a camada · ← → no teclado</p>
      </div>
      <div ref={ref} className="scroll-x mt-2">
        {W0 > 0 && (
          <svg width={W} height={H} role="img" aria-label="Mapa da linha: a informação sai do token França e chega ao último token entre as camadas 18 e 23; Paris aparece na camada 23" style={{ display: 'block' }}>
            {d.meta.tipos.map((t, l) => t === 'full_attention' && (
              <rect key={l} x={X(l) - 9} y={44} width={18} height={yP0 - 44} rx="9" fill="var(--panel)" />
            ))}
            <rect x={X(camada) - 13} y={34} width={26} height={yP0 - 24} rx="13" fill="none" stroke="var(--ink)" strokeWidth="1.5" />
            <text x={X(camada)} y={26} fontSize="13" fontWeight="800" textAnchor="middle" fill="var(--ink)">camada {camada}</text>
            <text x={8} y={yS + 4} fontSize="13" fontWeight="700" fill="var(--ink)">via “ França”</text>
            <text x={8} y={yS + 20} fontSize="12" fill="var(--muted)">token do sujeito</text>
            <text x={8} y={yU + 4} fontSize="13" fontWeight="700" fill="var(--ink)">via “ é”</text>
            <text x={8} y={yU + 20} fontSize="12" fill="var(--muted)">último token</text>
            <text x={8} y={yP1 + 34} fontSize="12" fill="var(--muted)">p(Paris)</text>
            <text x={8} y={yP1 + 50} fontSize="12" fill="var(--muted)">logit lens</text>
            <line x1={X(0)} x2={X(31)} y1={yS} y2={yS} stroke="var(--rule)" strokeWidth="3" />
            <line x1={X(0)} x2={X(31)} y1={yU} y2={yU} stroke="var(--rule)" strokeWidth="3" />
            {segs(s, yS, 'var(--fr)')}
            {segs(u, yU, 'var(--fr)')}
            {transf.map(({ l, v }) => (
              <g key={l}>
                <path d={`M${X(l) - 6},${yS + 8} C${X(l) - 6},${(yS + yU) / 2} ${X(l)},${(yS + yU) / 2} ${X(l)},${yU - 8}`} fill="none" stroke="var(--fr)" strokeWidth={2 + v * 10} strokeLinecap="round" opacity="0.9" />
              </g>
            ))}
            <path d={area} fill="var(--fr)" opacity="0.14" />
            <path d={lens.map((v, l) => `${l ? 'L' : 'M'}${X(l)},${yP0 - v * (yP0 - yP1)}`).join('')} fill="none" stroke="var(--fr)" strokeWidth="2" />
            <line x1={X(0)} x2={X(31)} y1={yP0} y2={yP0} stroke="var(--rule)" />
            <text x={X(31) + 14} y={yP0 - lens[31] * (yP0 - yP1) + 4} fontSize="13" fontWeight="800" fill="var(--ink)">{pct(lens[31], 0)}</text>
            <text x={X(31) + 14} y={yU + 4} fontSize="13" fontWeight="800" fill="var(--ink)">Paris</text>
            {d.meta.tipos.map((t, l) => {
              const full = t === 'full_attention'
              return (
                <g key={l} className="station" tabIndex={0} role="button" aria-label={`Camada ${l}, ${full ? 'atenção cheia' : 'atenção linear'}`}
                  onClick={() => setCamada(l)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setCamada(l) } }} style={{ cursor: 'pointer', outline: 'none' }}>
                  <rect x={X(l) - 10} y={40} width={20} height={yP0 - 40} fill="transparent" />
                  {[yS, yU].map((y) => full
                    ? <rect key={y} x={X(l) - 7} y={y - 7} width={14} height={14} rx="4" fill="var(--bg)" stroke="var(--ink)" strokeWidth="2.5" />
                    : <circle key={y} cx={X(l)} cy={y} r={l === camada ? 5.5 : 4} fill="var(--bg)" stroke="var(--ink)" strokeWidth="2" />)}
                  {(l % 4 === 3 || l === 0) && <text x={X(l)} y={yS - 18} fontSize="12" textAnchor="middle" fill="var(--muted)" className="num">{l}</text>}
                </g>
              )
            })}
            {transf.slice().sort((a, b) => b.v - a.v).slice(0, 2).sort((a, b) => a.l - b.l).map(({ l, v }, k) => (
              <g key={l}>
                <line x1={X(l) + 3} x2={X(31) - 40} y1={(yS + yU) / 2 - 12 + k * 26} y2={(yS + yU) / 2 - 12 + k * 26} stroke="var(--rule)" />
                <text x={X(31) - 36} y={(yS + yU) / 2 - 8 + k * 26} fontSize="12" fill="var(--ink)" textAnchor="start">{d.meta.tipos[l] === 'full_attention' ? 'atenção cheia' : 'DeltaNet'} {l}</text>
                <text x={X(31) - 36} y={(yS + yU) / 2 + 6 + k * 26} fontSize="12" fill="var(--muted)" className="num">{pct(v, 0)} da resposta</text>
              </g>
            ))}
          </svg>
        )}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-[13px] muted">
        <span className="inline-flex items-center gap-1.5"><svg width="14" height="14"><circle cx="7" cy="7" r="4" fill="var(--bg)" stroke="var(--ink)" strokeWidth="2" /></svg>camada de atenção linear (Gated DeltaNet)</span>
        <span className="inline-flex items-center gap-1.5"><svg width="14" height="14"><rect x="1.5" y="1.5" width="11" height="11" rx="3" fill="var(--bg)" stroke="var(--ink)" strokeWidth="2.5" /></svg>camada de atenção cheia: a “baldeação” que lê qualquer token</span>
        <span className="inline-flex items-center gap-1.5"><svg width="22" height="12"><line x1="2" y1="6" x2="20" y2="6" stroke="var(--fr)" strokeWidth="6" strokeLinecap="round" /></svg>parcela causal (patching)</span>
        <span className="inline-flex items-center gap-1.5"><svg width="16" height="14"><path d="M3,2 C3,8 13,6 13,12" fill="none" stroke="var(--fr)" strokeWidth="3" /></svg>transferência pelo misturador da camada</span>
      </div>
    </div>
  )
}

