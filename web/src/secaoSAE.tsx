import { useEffect, useMemo, useState } from 'react'
import type { Props } from './App'
import { Barras } from './charts'
import { TRADUCAO, fmtTok, num, pct, useSAE, type FeatureSAE } from './data'
import { Cartao, Formula, ListaTokens, Nota, Secao, Seg } from './ui'

type Filtro = 'todas' | 'ultimo' | 'sujeito' | 'dla' | 'franca'
const FILTROS: { v: Filtro; r: string }[] = [
  { v: 'dla', r: 'empurram “ Paris”' }, { v: 'franca', r: 'seletivas para França' },
  { v: 'sujeito', r: 'ativas no sujeito' }, { v: 'ultimo', r: 'ativas no último token' }, { v: 'todas', r: 'todas' },
]

export function SecaoSAE({ d, camada }: Props) {
  const sae = useSAE(camada)
  const [filtro, setFiltro] = useState<Filtro>('dla')
  const [sel, setSel] = useState<number | null>(null)
  const m = d.meta
  const toks = m.tokensFR
  const lista = useMemo(() => {
    if (!sae) return []
    let f = sae.features
    if (filtro !== 'todas') f = f.filter((x) => x.por.includes(filtro))
    if (filtro === 'dla') f = [...f].sort((a, b) => b.dla - a.dla)
    if (filtro === 'franca') f = [...f].sort((a, b) => (b.paises[0] - mediaOutros(b)) - (a.paises[0] - mediaOutros(a)))
    if (filtro === 'sujeito') f = [...f].sort((a, b) => b.fr[m.posSujeito] - a.fr[m.posSujeito])
    if (filtro === 'ultimo') f = [...f].sort((a, b) => b.fr[toks.length - 1] - a.fr[toks.length - 1])
    return f.slice(0, 10)
  }, [sae, filtro, m.posSujeito, toks.length])
  useEffect(() => { setSel(lista[0]?.id ?? null) }, [lista])
  const feat = sae?.features.find((f) => f.id === sel) ?? null
  const maxAt = Math.max(1e-6, ...lista.flatMap((f) => f.fr.slice(1)))

  return (
    <Secao id="sae" numero="Leitura 4" titulo="SAEs: em que ‘conceitos’ o vetor se decompõe" faixa
      pergunta="Um autoencoder esparso reescreve o vetor como a soma de poucas direções de um dicionário de 65 536. Cada direção costuma corresponder a um conceito legível. Aqui vemos quais conceitos o Qwen3.5 liga em cada camada.">
      {sae === undefined && <p className="muted">Carregando o dicionário da camada {camada}…</p>}
      {sae === null && <p className="muted">Os dados do SAE da camada {camada} ainda não foram gerados.</p>}
      {sae && (
        <>
          <div className="flex flex-wrap items-end justify-between gap-4 mb-4">
            <Seg rotulo="Filtro de features" valor={filtro} aoMudar={setFiltro} opcoes={FILTROS} />
            <dl className="flex gap-6 text-[13px]">
              <div><dt className="muted">reconstrução (cos)</dt><dd className="m-0 font-bold num text-[18px]">{num(sae.cos, 3)}</dd></div>
              <div><dt className="muted">variância explicada</dt><dd className="m-0 font-bold num text-[18px]">{pct(sae.fve, 0)}</dd></div>
              <div><dt className="muted">features ativas por token</dt><dd className="m-0 font-bold num text-[18px]">{sae.l0}</dd></div>
            </dl>
          </div>
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
            <div className="panel p-3 sm:p-4" style={{ background: 'var(--bg)' }}>
              <div className="scroll-x">
                <table className="w-full text-[13px] border-collapse min-w-[560px]">
                  <thead>
                    <tr className="text-left muted">
                      <th className="font-normal pb-2 w-[14em]">feature · o que promove</th>
                      <th className="font-normal pb-2">ativação em cada token do prompt (França)</th>
                      <th className="font-normal pb-2 text-right w-[4.5em]">→ Paris</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lista.map((f) => (
                      <tr key={f.id} onClick={() => setSel(f.id)} className="cursor-pointer" style={{ background: f.id === sel ? 'var(--panel)' : undefined }}>
                        <td className="py-1.5 pr-2 align-middle">
                          <div className="font-mono font-bold">#{f.id}</div>
                          <div className="truncate max-w-[14em]" title={f.tokens.map((t) => TRADUCAO[t] ?? t).join(' · ')}>{f.tokens.slice(0, 3).map(fmtTok).join(' · ')}</div>
                        </td>
                        <td className="py-1.5 align-middle">
                          <div className="grid gap-px" style={{ gridTemplateColumns: `repeat(${toks.length}, minmax(0,1fr))` }}>
                            {f.fr.map((v, j) => (
                              <div key={j} title={`${fmtTok(toks[j])}: ${num(v, 1)}`} className="h-5 rounded-[3px]"
                                style={{ background: j === 0 ? 'var(--neutral)' : `color-mix(in oklab, var(--fr) ${Math.round(Math.min(1, v / maxAt) * 100)}%, var(--panel))`, outline: j === m.posSujeito || j === toks.length - 1 ? '1px solid var(--ink)' : undefined }} />
                            ))}
                          </div>
                        </td>
                        <td className="py-1.5 text-right num align-middle">{f.dla > 0 ? '+' : ''}{num(f.dla, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[12px] muted mt-2">Células com contorno: o sujeito “ França” e o último token “ é”. A posição 0 (cinza) é ignorada: ela acumula ativações enormes que não carregam conteúdo (attention sink). “→ Paris” = ativação × quanto a direção aumenta o logit de Paris em relação a “{m.alvos.contraste}”.</p>
            </div>
            {feat ? <DetalheFeature f={feat} {...{ d, camada }} /> : <Cartao>Nenhuma feature neste filtro.</Cartao>}
          </div>
          <h3 className="text-[17px] font-bold mt-10 mb-1">O que os vetores de steering “querem dizer” nesta camada</h3>
          <p className="text-[15px] muted mb-4 max-w-[70ch]">Cada vetor usado nas intervenções (seções 6 e 8) comparado com as 65 536 direções do dicionário: as que mais se alinham (cosseno) dizem, em palavras, o que o vetor empurra.</p>
          <div className="grid gap-4 md:grid-cols-3">
            {([['patchSujeito', 'Vetor de steering no sujeito (França − Alemanha)'], ['patchUltimo', 'Vetor de steering no último token'], ['conceito', 'Direção de conceito “França” (usada na abliteração)']] as const).map(([k, t]) => (
              <Cartao key={k} titulo={t}>
                <ul className="m-0 p-0 list-none grid gap-2">
                  {sae.decomposicao[k].map((it) => (
                    <li key={it.id} className="grid grid-cols-[4.2em_minmax(0,1fr)_3em] gap-2 items-center text-[13px]">
                      <span className="font-mono">#{it.id}</span>
                      <span className="truncate" title={it.tokens.map((x) => TRADUCAO[x] ?? x).join(' · ')}>{it.tokens.slice(0, 3).map(fmtTok).join(' · ')}</span>
                      <span className="num text-right muted">{num(it.cos, 2)}</span>
                    </li>
                  ))}
                </ul>
              </Cartao>
            ))}
          </div>
        </>
      )}
      <div className="grid gap-6 mt-10 lg:grid-cols-2">
        <Formula titulo="SAE TopK (Qwen-Scope): codificar e decodificar"
          tex={String.raw`\begin{aligned} f &= \mathrm{TopK}_{50}\big(W_{\text{enc}}\,h + b_{\text{enc}}\big) \in \mathbb{R}^{65\,536}\\ \hat h &= b_{\text{dec}} + \sum_{i:\,f_i>0} f_i\, d_i \end{aligned}`}
          legenda={[[String.raw`f_i`, 'quanto da feature i está presente (só 50 são diferentes de zero)'], [String.raw`d_i`, 'coluna i do decoder: a direção da feature no fluxo residual'], [String.raw`\hat h`, 'reconstrução; o cosseno com h mede a fidelidade']]} />
        <Nota tom="alerta" titulo="Dois cuidados">
          Os SAEs do Qwen-Scope foram treinados no Qwen3.5-9B-<b>Base</b> e aqui são aplicados ao modelo pós-treinado; a reconstrução
          (cos ≈ 0,94 a 0,99) mostra que a transferência funciona. O rótulo de cada feature é o “logit lens” da direção (os tokens que ela promove);
          nas camadas iniciais ele é pouco informativo, e a seletividade por país é a pista melhor.
        </Nota>
      </div>
    </Secao>
  )
}

const mediaOutros = (f: FeatureSAE) => f.paises.slice(1).reduce((a, b) => a + b, 0) / (f.paises.length - 1)

function DetalheFeature({ f, d, camada }: { f: FeatureSAE; d: Props['d']; camada: number }) {
  const m = d.meta
  const ult = m.tokensFR.length - 1
  const ordem = f.paises.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v).slice(0, 8)
  const c = f.cond
  const linhas: { r: string; v: number | undefined; cor: string }[] = [
    { r: 'França (original)', v: f.fr[ult], cor: 'var(--fr)' },
    { r: `${m.paisContraste} (original)`, v: f.de[ult], cor: 'var(--de)' },
    { r: `${m.paisContraste} + steering no sujeito (camada 12)`, v: c['steer_sujeito_12']?.[1], cor: 'var(--de)' },
    { r: `${m.paisContraste} + steering no último (camada 23)`, v: c['steer_ultimo_23']?.[1], cor: 'var(--de)' },
    { r: 'França abliterada', v: c['ablit']?.[1], cor: 'var(--fr)' },
  ]
  const mx = Math.max(1e-6, ...linhas.map((l) => l.v ?? 0))
  return (
    <Cartao titulo={<>Feature #{f.id} <span className="muted font-normal">· camada {camada}</span></>}>
      <div className="text-[13px] muted mb-1">Tokens que a direção promove</div>
      <ListaTokens toks={f.tokens} />
      {f.tokens.some((t) => TRADUCAO[t]) && <p className="text-[12px] muted mt-1">{f.tokens.filter((t) => TRADUCAO[t]).map((t) => `${t.trim()} = ${TRADUCAO[t]}`).join(' · ')}</p>}
      <div className="grid gap-5 mt-4 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2">
        <div>
          <div className="text-[13px] muted mb-2">Ativação média no sujeito, por país (28 países × 6 frases)</div>
          <Barras itens={ordem.map(({ v, i }) => ({ rotulo: m.paises[i].pais, valor: v, cor: i === 0 ? 'var(--fr)' : i === 1 ? 'var(--de)' : 'var(--muted)' }))} fmt={(v) => num(v, 1)} largRotulo="6.5em" />
        </div>
        <div>
          <div className="text-[13px] muted mb-2">Ativação no último token, com e sem intervenção</div>
          <Barras itens={linhas.filter((l) => l.v !== undefined).map((l) => ({ rotulo: <span className="whitespace-normal leading-tight text-[12px]">{l.r}</span>, valor: l.v as number, cor: l.cor }))} max={mx} fmt={(v) => num(v, 1)} largRotulo="10em" />
        </div>
      </div>
    </Cartao>
  )
}
