import { useState } from 'react'
import type { Props } from './App'
import { Barras, Dispersao, GraficoLinha } from './charts'
import { TRADUCAO, fmtTok, num, pct } from './data'
import { Cartao, Formula, Nota, Secao, Seg, Token } from './ui'

const CAMADAS = Array.from({ length: 33 }, (_, i) => i - 1)
const fmtCam = (v: number) => (v === -1 ? 'emb' : String(v))

// --------------------------------------------------------------------------- 1. Logit lens
export function SecaoLente({ d, camada, setCamada }: Props) {
  const [pos, setPos] = useState<'ultimo' | 'sujeito'>('ultimo')
  const [prompt, setPrompt] = useState<'fr' | 'de'>('fr')
  const serie = d.lens[prompt][pos]
  const atual = serie[camada + 1]
  const m = d.meta
  const tokAlvo = pos === 'ultimo' ? m.tokensFR[m.tokensFR.length - 1] : (prompt === 'fr' ? m.tokensFR : m.tokensDE)[m.posSujeito]
  return (
    <Secao id="lente" numero="Leitura 1" titulo="Logit lens: o que o vetor diria se a rede parasse aqui"
      pergunta="Aplicamos a cabeça de saída do modelo ao vetor de cada camada. Assim vemos em que camada a resposta aparece e o que o vetor ‘pensa’ antes disso.">
      <div className="flex flex-wrap gap-3 mb-4">
        <Seg rotulo="Prompt" valor={prompt} aoMudar={setPrompt} opcoes={[{ v: 'fr', r: 'França → Paris' }, { v: 'de', r: `${m.paisContraste} → ${m.capitalContraste}` }]} />
        <Seg rotulo="Posição" valor={pos} aoMudar={setPos} opcoes={[{ v: 'ultimo', r: 'último token “ é”' }, { v: 'sujeito', r: 'token do sujeito' }]} />
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div>
          <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={0} y1={1} fmtY={(v) => pct(v, 0)} selecionado={camada} aoSelecionar={setCamada}
            series={[
              { id: 'p', nome: 'p(“ Paris”)', cor: 'var(--fr)', valores: serie.map((x) => x.pParis), area: true },
              { id: 'c', nome: `p(“${d.meta.alvos.contraste}”), início de “ ${m.capitalContraste}”`, cor: 'var(--de)', valores: serie.map((x) => x.pCont) },
            ]} />
          <p className="text-[14px] muted mt-2">
            {pos === 'ultimo'
              ? 'No último token a resposta é invisível até a camada 22 e aparece de uma vez na camada 23, que é uma camada de atenção cheia.'
              : 'No token do sujeito, “ Paris” com espaço quase não aparece, mas “巴黎” (Paris em chinês) domina das camadas 23 a 29: o vetor de “França” passa a carregar a capital, sem ser a palavra que viria a seguir.'}
          </p>
        </div>
        <Cartao titulo={<>Camada {camada}: top-6 do vetor de <Token t={tokAlvo} /></>}>
          <Barras itens={atual.top.map(([t, p]) => ({ rotulo: <span title={TRADUCAO[t]}>{fmtTok(t)}{TRADUCAO[t] && <span className="muted text-[12px]"> · {TRADUCAO[t]}</span>}</span>, valor: p, cor: t.includes('Paris') || t === '巴黎' ? 'var(--fr)' : 'var(--muted)' }))}
            fmt={(v) => pct(v)} largRotulo="minmax(7em, 15em)" />
          <dl className="mt-4 grid grid-cols-3 gap-2 text-[13px]">
            <div><dt className="muted">rank de Paris</dt><dd className="m-0 font-bold num text-[18px]">{atual.rankParis.toLocaleString('pt-BR')}</dd></div>
            <div><dt className="muted">logit Paris − {d.meta.alvos.contraste.trim()}</dt><dd className="m-0 font-bold num text-[18px]">{num(atual.ld, 1)}</dd></div>
            <div><dt className="muted">entropia (nats)</dt><dd className="m-0 font-bold num text-[18px]">{num(atual.entropia, 1)}</dd></div>
          </dl>
        </Cartao>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Fórmula"
          tex={String.raw`p_l(\text{token}\mid h^{(l)}) = \mathrm{softmax}\!\big(W_U\, \mathrm{RMSNorm}(h^{(l)})\big)`}
          legenda={[[String.raw`h^{(l)}`, 'o vetor do token escolhido, na saída da camada l'], [String.raw`W_U,\ \mathrm{RMSNorm}`, 'as mesmas peças que o modelo usa na saída; aqui as aplicamos cedo']]} />
        <Nota titulo="Como interpretar">
          O logit lens mostra o que já está escrito numa forma que a saída consegue ler. Antes da camada 23 o vetor não está “vazio”:
          ele carrega associações (Revolução Francesa, Lyon, “francês” em russo) que só a cabeça de saída ainda não converte em “ Paris”.
          Nas primeiras camadas a leitura é ruidosa, porque o vetor ainda não está no espaço que a saída entende.
        </Nota>
      </div>
    </Secao>
  )
}

// --------------------------------------------------------------------------- 2. Geometria / direção
export function SecaoGeometria({ d, camada, setCamada }: Props) {
  const c = d.pca.camadas[camada + 1]
  const nomes = d.pca.paises
  const destaque = new Set(['França', d.meta.paisContraste, 'Japão', 'Portugal', 'China', 'Rússia', 'Egito', 'Argentina'])
  const lSteer = d.pca.camadaSteer ?? 12
  type Pt = { x: number; y: number; r: number; cor: string; rotulo?: string; forte?: boolean; anel?: boolean; dica: string }
  const pontos: Pt[] = c.pontos.map(([x, y], i) => ({
    x, y, r: i <= 1 ? 7 : 5,
    cor: i === 0 ? 'var(--fr)' : i === 1 ? 'var(--de)' : 'var(--muted)',
    rotulo: destaque.has(nomes[i]) ? nomes[i] : undefined, forte: i <= 1,
    dica: `${nomes[i]} → ${d.meta.paises[i].capital} (média das 6 frases)`,
  }))
  if (c.steerSuj && camada >= lSteer) pontos.push({ x: c.steerSuj[0], y: c.steerSuj[1], r: 7, cor: 'var(--de)', anel: true, forte: true, rotulo: `${d.meta.paisContraste} + steering`, dica: `Prompt da ${d.meta.paisContraste} com o vetor do sujeito trocado pelo da França na camada ${lSteer} (seção 6)` })
  if (c.ablit) pontos.push({ x: c.ablit[0], y: c.ablit[1], r: 7, cor: 'var(--fr)', anel: true, forte: true, rotulo: 'França abliterada', dica: 'Prompt da França com a direção “França” removida de todas as camadas (seção 8)' })
  const g = d.dec.geometria
  return (
    <Secao id="geometria" numero="Leitura 2" titulo="A direção do vetor em cada camada" faixa
      pergunta="Rodamos as mesmas frases para 28 países e projetamos o vetor do último token nas duas direções em que os países mais diferem (PCA). Quando os pontos se separam, o vetor passou a apontar para lugares diferentes conforme o país.">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <Cartao titulo={<>Camada {camada}: o último token para 28 países <span className="muted font-normal">· as 2 direções mostradas explicam {pct(c.var[0] + c.var[1], 0)} da variação entre países</span></>}>
          <Dispersao pontos={pontos} altura={340} dica={(i) => pontos[i].dica} />
          <p className="text-[13px] muted mt-2">Cada ponto é a média de 6 frases sobre um país (o efeito da frase foi removido). Passe pelas camadas e veja a escala: até ~17 os países mal se distinguem no último token; depois eles se separam. Anéis: a {d.meta.paisContraste} com steering no sujeito (camada {lSteer}) migra para junto da França quando o último token passa a ler o sujeito; a França abliterada se afasta do próprio ponto.</p>
        </Cartao>
        <div className="grid gap-5 content-start">
          <div>
            <h3 className="text-[15px] font-bold mb-2">Cosseno entre o vetor da França e o da {d.meta.paisContraste}</h3>
            <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={Math.min(...g.map((v) => Math.min(v.cosUlt, v.cosSuj))) - 0.02} y1={1.005} fmtY={(v) => num(v, 2)} altura={200}
              selecionado={camada} aoSelecionar={setCamada}
              series={[{ id: 'u', nome: 'último token', cor: 'var(--ink)', valores: g.map((v) => v.cosUlt) }, { id: 's', nome: 'token do sujeito', cor: 'var(--fr)', valores: g.map((v) => v.cosSuj) }]} />
            <p className="text-[13px] muted mt-1">Cosseno 1 = mesma direção. O último token só começa a diferir depois da camada ~18.</p>
          </div>
          <div>
            <h3 className="text-[15px] font-bold mb-2">Tamanho (norma) do vetor</h3>
            <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={0} fmtY={(v) => num(v, 0)} altura={170} selecionado={camada} aoSelecionar={setCamada}
              series={[{ id: 'u', nome: 'último token', cor: 'var(--ink)', valores: g.map((v) => v.normaUlt) }, { id: 's', nome: 'token do sujeito', cor: 'var(--fr)', valores: g.map((v) => v.normaSuj) }]} />
          </div>
        </div>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <Formula titulo="Cosseno: comparar direções, não tamanhos"
          tex={String.raw`\cos(h_{\text{FR}}, h_{\text{DE}}) = \frac{h_{\text{FR}}\cdot h_{\text{DE}}}{\lVert h_{\text{FR}}\rVert\,\lVert h_{\text{DE}}\rVert}`} />
        <Formula titulo="PCA: as duas direções onde os países mais variam"
          tex={String.raw`\tilde h_i = \big(h_i - \bar h\big)\,[\,v_1\ \ v_2\,]`}
          legenda={[[String.raw`h_i`, 'vetor médio do último token para o país i (média das 6 frases)'], [String.raw`v_1, v_2`, 'as duas direções de maior variância entre os 28 países (componentes principais)']]} />
      </div>
    </Secao>
  )
}

// --------------------------------------------------------------------------- 3. Sondas
export function SecaoSondas({ d, camada, setCamada }: Props) {
  const s = d.meta.sondas
  const pj = d.meta.projSonda
  const atual = s[camada + 1]
  return (
    <Secao id="sondas" numero="Leitura 3" titulo="Sondas lineares: a informação está lá, em linha reta?"
      pergunta={`Treinamos, em cada camada, um classificador linear para dizer qual dos ${d.meta.paises.length} países está no prompt, só olhando o vetor. Treino em 4 frases-modelo, teste em 2 frases que a sonda nunca viu.`}>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div>
          <GraficoLinha x={CAMADAS} fmtX={fmtCam} y0={0} y1={1} fmtY={(v) => pct(v, 0)} selecionado={camada} aoSelecionar={setCamada}
            series={[
              { id: 's', nome: 'no token do sujeito', cor: 'var(--fr)', valores: s.map((x) => x.suj) },
              { id: 'u', nome: 'no último token', cor: 'var(--ink)', valores: s.map((x) => x.ult) },
              { id: 'c', nome: 'controle (rótulos embaralhados)', cor: 'var(--ctl)', valores: s.map((x) => x.ultControle), tracejado: true },
            ]} />
          <p className="text-[14px] muted mt-2">Acurácia no teste. O acaso é {pct(1 / d.meta.paises.length)}; o controle com rótulos embaralhados fica nesse nível, então a sonda não está decorando.</p>
        </div>
        <Cartao titulo={`Camada ${camada}`}>
          <dl className="grid grid-cols-2 gap-3">
            <div><dt className="text-[13px] muted">sujeito</dt><dd className="m-0 display num text-[32px]">{pct(atual.suj, 0)}</dd></div>
            <div><dt className="text-[13px] muted">último token</dt><dd className="m-0 display num text-[32px]">{pct(atual.ult, 0)}</dd></div>
            <div><dt className="text-[13px] muted">treino (último)</dt><dd className="m-0 font-bold num">{pct(atual.ultTreino, 0)}</dd></div>
            <div><dt className="text-[13px] muted">controle</dt><dd className="m-0 font-bold num">{pct(atual.ultControle, 0)}</dd></div>
          </dl>
          <Nota tom="alerta" titulo="Saber não é usar">
            <span className="block mt-1">No sujeito a sonda acerta já no embedding, porque o vetor é o próprio token do país. Isso diz que a informação existe, não que o modelo a usa. Para uso, é preciso intervir (seções 5 a 8).</span>
          </Nota>
        </Cartao>
      </div>
      <div className="grid gap-6 mt-8 lg:grid-cols-2">
        <div>
          <h3 className="text-[15px] font-bold mb-2">Projeção do último token na direção “França” aprendida pela sonda</h3>
          <GraficoLinha x={CAMADAS} fmtX={fmtCam} fmtY={(v) => num(v, 0)} altura={220} selecionado={camada} aoSelecionar={setCamada}
            series={[
              { id: 'fr', nome: 'prompt da França', cor: 'var(--fr)', valores: pj.map((x) => x.fr) },
              { id: 'de', nome: `prompt da ${d.meta.paisContraste}`, cor: 'var(--de)', valores: pj.map((x) => x.de) },
              { id: 'o', nome: 'média dos outros 27', cor: 'var(--ctl)', valores: pj.map((x) => x.outros), tracejado: true },
            ]} />
        </div>
        <Formula titulo="Sonda linear (regressão logística multinomial)"
          tex={String.raw`p(\text{país}=c \mid h^{(l)}) = \mathrm{softmax}_c\big(W h^{(l)} + b\big),\qquad \text{direção “França”} = \frac{W_{\text{França}}}{\lVert W_{\text{França}}\rVert}`}
          legenda={[[String.raw`W`, '28 vetores (um por país) aprendidos em cada camada, com regularização L2'], [String.raw`h^{(l)}`, 'vetor do sujeito ou do último token na camada l']]} />
      </div>
    </Secao>
  )
}
