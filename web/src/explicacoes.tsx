// Pop-ups explicativos: um modal acessível (<dialog>) e os textos de cada técnica e de cada parte da rede.
import { useEffect, useId, useRef, type ReactNode } from 'react'
import { pct, type Dados } from './data'
import { Formula } from './ui'

export function Modal({ aberto, titulo, subtitulo, aoFechar, children, largo = false }: {
  aberto: boolean; titulo: string; subtitulo?: string; aoFechar: () => void; children: ReactNode; largo?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const idTitulo = useId()
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (aberto && !d.open) d.showModal()
    if (!aberto && d.open) d.close()
  }, [aberto])
  return (
    <dialog ref={ref} className={`modal${largo ? ' largo' : ''}`} aria-labelledby={idTitulo} onClose={aoFechar}
      onClick={(e) => { if (e.target === ref.current) aoFechar() }}>
      <div className="modal-corpo">
        <header className="flex items-start gap-3">
          <div className="flex-1">
            {subtitulo && <div className="text-[12px] font-semibold uppercase tracking-wide" style={{ color: 'var(--accent)' }}>{subtitulo}</div>}
            <h2 id={idTitulo} className="display text-[26px] m-0 mt-0.5">{titulo}</h2>
          </div>
          <button type="button" className="btn" aria-label="Fechar explicação" onClick={aoFechar}>✕</button>
        </header>
        <div className="mt-4">{aberto && children}</div>
      </div>
    </dialog>
  )
}

// Botão (i) redondo
export function BotaoInfo({ rotulo, aoClicar, className = '' }: { rotulo: string; aoClicar: () => void; className?: string }) {
  return (
    <button type="button" className={`info ${className}`} aria-label={rotulo} title={rotulo}
      onClick={(e) => { e.stopPropagation(); aoClicar() }}>i</button>
  )
}

function Bloco({ titulo, children }: { titulo: string; children: ReactNode }) {
  return (
    <section className="mt-4 first:mt-0">
      <h3 className="text-[14px] font-bold m-0 mb-1">{titulo}</h3>
      <div className="text-[15px] leading-relaxed grid gap-2">{children}</div>
    </section>
  )
}

// Contexto da simulação atual: qual prompt está rodando e o que ele respondeu (para os textos acompanharem a escolha)
export interface Contexto {
  pais: 'fr' | 'de'; nomePais: string; capital: string; outro: string; capOutro: string
  pFinal: number; camResposta: number; resposta: string
  // medidas do sentido escolhido (vêm das condições do simulador)
  steerSujAte: number | null; steerUltDesde: number | null
  koFull: number | null; koLinear: number | null; ko16: string | null
  ablitAntes: number | null; ablitDepois: number | null; pBase: number
}

// ---------------- técnicas ----------------
export type Tecnica = 'normal' | 'steering' | 'knockout' | 'ablit'

export const NOMES_TECNICA: Record<Tecnica, string> = {
  normal: 'Passagem normal', steering: 'Activation steering', knockout: 'Bloquear a atenção', ablit: 'Abliteração',
}

export function ExplicacaoTecnica({ tec, d, ctx }: { tec: Tecnica; d: Dados; ctx: Contexto }) {
  const m = d.meta
  const outro = ctx.pais === 'fr' ? m.paisContraste : 'França'
  if (tec === 'normal') return (
    <>
      <Bloco titulo="O que é">
        <p className="m-0">O modelo lê o prompt e responde sozinho, sem nenhuma interferência. É a referência: tudo o que as outras técnicas mudam é comparado com esta passagem.</p>
        <p className="m-0">Em cada uma das 32 camadas, o vetor do último token é <b>lido</b>, a camada calcula uma correção e a <b>soma</b> de volta. A resposta é o que sobra no fim.</p>
      </Bloco>
      <Bloco titulo="A conta de cada camada">
        <Formula tex={String.raw`h^{(l)} = h^{(l-1)} + \underbrace{\mathrm{Misturador}_l(h)}_{\text{lê outros tokens}} + \underbrace{\mathrm{MLP}_l(h)}_{\text{memória}}`} />
      </Bloco>
      <Bloco titulo="O que observar">
        <ul className="m-0 pl-5 grid gap-1 list-disc">
          <li>Nas primeiras camadas o palpite não tem nada a ver com capitais: o país ainda está no token “ {ctx.nomePais}”.</li>
          <li>Depois a informação é copiada para o último token; a partir da <b>camada {ctx.camResposta}</b> “ {ctx.capital}” passa a ser o palpite.</li>
          <li>No fim, p(“ {ctx.capital}”) = <b>{pct(ctx.pFinal)}</b>. Troque para “{outro}” e veja a bússola ir para o outro lado.</li>
        </ul>
      </Bloco>
    </>
  )
  if (tec === 'steering') return (
    <>
      <Bloco titulo="O que é">
        <p className="m-0">Activation steering é <b>empurrar</b> o modelo somando um vetor ao fluxo residual numa camada. Se o vetor carrega um conceito, o modelo passa a agir como se o conceito estivesse no prompt.</p>
      </Bloco>
      <Bloco titulo="Como fazemos aqui">
        <p className="m-0">Rodamos o prompt da {ctx.nomePais} (resposta “{ctx.capital}”) e, numa única camada, somamos a diferença entre o vetor do prompt da {ctx.outro} e o da {ctx.nomePais}, na mesma posição. Você escolhe a camada e a posição: o token do país ou o último token.</p>
        <Formula tex={String.raw`h_t^{(l)} \leftarrow h_t^{(l)} + \alpha\,\big(h_{t,\text{${ctx.outro}}}^{(l)} - h_{t,\text{${ctx.nomePais}}}^{(l)}\big)`} />
        <p className="m-0 text-[14px] muted">Aqui α = 1: o vetor daquele token passa a ser exatamente o que ele teria no prompt da {ctx.outro}, só naquela camada; o resto do cálculo segue sozinho.</p>
      </Bloco>
      <Bloco titulo="O que observar">
        <ul className="m-0 pl-5 grid gap-1 list-disc">
          <li>Somado no <b>token do país</b>, {ctx.steerSujAte !== null ? <>funciona até a camada {ctx.steerSujAte}</> : 'não chega a mudar a resposta'}: depois disso o último token já copiou o país, e mexer ali chega tarde.</li>
          <li>Somado no <b>último token</b>, {ctx.steerUltDesde !== null ? <>só funciona a partir da camada {ctx.steerUltDesde}</> : 'não chega a mudar a resposta'}, quando ele passa a carregar a resposta.</li>
          <li>Arraste o controle de camada e veja a resposta virar “ {ctx.capOutro}” ou continuar “ {ctx.capital}”.</li>
        </ul>
      </Bloco>
    </>
  )
  if (tec === 'knockout') return (
    <>
      <Bloco titulo="O que é">
        <p className="m-0">Em vez de mexer no vetor, mexemos em <b>para onde o modelo olha</b> (attention steering). No caso extremo, o knockout, um token é proibido de ler outro. Se a resposta muda, aquela leitura era necessária.</p>
      </Bloco>
      <Bloco titulo="Como fazemos aqui">
        <p className="m-0">O último token é impedido de ler “ {ctx.nomePais}”. Nas 8 camadas de atenção cheia, zeramos esse peso de atenção e renormalizamos. Nas 24 camadas Gated DeltaNet, que não têm pesos por token, o token “ {ctx.nomePais}” deixa de escrever na memória recorrente.</p>
        <Formula tex={String.raw`\tilde a_{ij} = \frac{a_{ij}\, s^{[j \in S]}}{\sum_k a_{ik}\, s^{[k \in S]}}, \qquad s = 0 \;\Rightarrow\; \text{knockout}`} />
      </Bloco>
      <Bloco titulo="O que observar">
        <ul className="m-0 pl-5 grid gap-1 list-disc">
          {ctx.koFull !== null && <li>Bloquear <b>só a atenção cheia</b>: {ctx.capital} fica em {pct(ctx.koFull, 0)} (era {pct(ctx.pBase, 0)}).</li>}
          {ctx.koLinear !== null && <li>Bloquear <b>só a DeltaNet</b>: {ctx.capital} vai para {pct(ctx.koLinear, 0)}. {ctx.koLinear < ctx.koFull! ? 'A cópia passa principalmente por ela.' : ''}</li>}
          {ctx.ko16 && <li>Bloquear as duas vias <b>só nas camadas 16–27</b>: o modelo responde “{ctx.ko16.trim()}”.</li>}
        </ul>
      </Bloco>
    </>
  )
  return (
    <>
      <Bloco titulo="O que é">
        <p className="m-0">Abliteração encontra a <b>direção</b> que representa um conceito e a <b>remove</b> do fluxo residual em todas as camadas. Ficou conhecida por remover a “direção de recusa” de modelos de chat; aqui removemos a direção “{ctx.nomePais}”.</p>
      </Bloco>
      <Bloco titulo="Como fazemos aqui">
        <p className="m-0">A direção é a média dos vetores de frases sobre a {ctx.nomePais} menos a média das frases sobre os outros 27 países (camada {d.abl.camadaDirecao}). Depois, em cada camada, tiramos do vetor a parte que aponta nessa direção.</p>
        <Formula tex={String.raw`\hat r = \frac{\mu_{\text{${ctx.nomePais}}} - \mu_{\text{outros}}}{\lVert \mu_{\text{${ctx.nomePais}}} - \mu_{\text{outros}} \rVert}, \qquad h \leftarrow h - (h\cdot\hat r)\,\hat r`} />
        <p className="m-0 text-[14px] muted">Equivale a ortogonalizar os pesos que escrevem no fluxo: o modelo fica permanentemente incapaz de escrever nessa direção.</p>
      </Bloco>
      <Bloco titulo="O que observar">
        <ul className="m-0 pl-5 grid gap-1 list-disc">
          {ctx.ablitAntes !== null && ctx.ablitDepois !== null && <li>p(“ {ctx.capital}”) cai de {pct(ctx.ablitAntes)} para {pct(ctx.ablitDepois, 2)}.</li>}
          {ctx.pais === 'fr'
            ? <li>A maioria das outras capitais continua sendo respondida: a remoção é bem específica, mas não perfeita.</li>
            : <li>A mesma receita da França, aplicada à {ctx.nomePais}: a especificidade para os outros países foi medida só para a França.</li>}
        </ul>
      </Bloco>
    </>
  )
}

// ---------------- partes da rede ----------------
export type Topico = 'rede' | 'entrada' | 'fluxo' | 'camadas' | 'neuronio' | 'resposta' | 'intervencao' | 'bussola' | 'placar'

export const TOPICOS: { v: Topico; r: string }[] = [
  { v: 'rede', r: 'O que é esta rede' },
  { v: 'entrada', r: 'A entrada' },
  { v: 'fluxo', r: 'Fluxo residual' },
  { v: 'camadas', r: 'Camadas e o olho' },
  { v: 'neuronio', r: 'Os neurônios' },
  { v: 'resposta', r: 'Palpite e resposta final' },
  { v: 'intervencao', r: 'Marcas das técnicas' },
  { v: 'bussola', r: 'A bússola' },
  { v: 'placar', r: 'O placar' },
]

export interface NeuronioSel { camada: number; id: number; valor: number }

export function ExplicacaoTopico({ topico, d, neuronio, ctx }: { topico: Topico; d: Dados; neuronio?: NeuronioSel | null; ctx: Contexto }) {
  const m = d.meta
  switch (topico) {
    case 'rede': return (
      <>
        <Bloco titulo="O que você está vendo">
          <p className="m-0">Um retrato do Qwen3.5-9B calculando a resposta. Da esquerda para a direita estão as <b>32 camadas</b> do modelo; cada coluna é uma camada. A animação mostra o cálculo andando camada por camada, como acontece de verdade dentro do modelo.</p>
          <p className="m-0">As bolinhas são <b>neurônios reais</b>, medidos no modelo: em cada camada mostramos 12 dos 12 288 neurônios do MLP, no vetor do último token.</p>
        </Bloco>
        <Bloco titulo="O que é ilustração">
          <p className="m-0">As linhas finas entre as colunas são só decoração para lembrar que a informação passa de uma camada para a outra. No modelo real, as camadas não se ligam neurônio a neurônio: elas conversam pelo <b>fluxo residual</b> (veja o tópico ao lado).</p>
        </Bloco>
        <Bloco titulo="Experimente">
          <p className="m-0">Clique na entrada, numa bolinha, no olho, na caixa da resposta ou na faixa “fluxo residual” para ver a explicação de cada parte.</p>
        </Bloco>
      </>
    )
    case 'entrada': return (
      <>
        <Bloco titulo="Do texto aos números">
          <p className="m-0">O prompt é cortado em <b>tokens</b> (pedaços de palavra). O prompt desta simulação é: <span className="font-mono text-[13px]">“A capital da Itália é Roma. A capital da Espanha é Madri. A capital da {ctx.nomePais} é”</span>. Os dois primeiros exemplos mostram ao modelo o formato da resposta.</p>
          <p className="m-0">Cada token vira um vetor de <b>{m.dModel.toLocaleString('pt-BR')} números</b> (o <i>embedding</i>). É esse vetor que atravessa as camadas.</p>
        </Bloco>
        <Bloco titulo="Por que só o último token">
          <p className="m-0">Existe um vetor para cada token, mas a próxima palavra é prevista apenas a partir do vetor do <b>último token</b> (“ é”). Por isso a rede mostra esse vetor. Para responder “{ctx.capital}”, a informação “{ctx.nomePais}”, que nasce no token do país, precisa chegar até ele.</p>
        </Bloco>
      </>
    )
    case 'fluxo': return (
      <>
        <Bloco titulo="Uma esteira de números">
          <p className="m-0">O <b>fluxo residual</b> é o vetor que passa de camada em camada. Pense numa esteira: cada camada pega o vetor, calcula uma correção e <b>soma</b> de volta. Nada é apagado; o que uma camada escreve fica disponível para todas as seguintes.</p>
          <Formula tex={String.raw`h^{(l)} = h^{(l-1)} + \text{correção}_l\big(h^{(l-1)}\big)`}
            legenda={[[String.raw`h^{(l)}`, 'o vetor (4 096 números) depois da camada l']]} />
        </Bloco>
        <Bloco titulo="Por que isso importa para as técnicas">
          <ul className="m-0 pl-5 grid gap-1 list-disc">
            <li>Como tudo vai sendo somado, dá para <b>ler</b> o vetor no meio do caminho (o palpite e a bússola fazem isso).</li>
            <li>O <b>steering</b> soma um vetor nessa esteira; a <b>abliteração</b> tira dela uma direção inteira.</li>
            <li>Cada token tem sua própria esteira; o “misturador” de cada camada é o que leva informação de uma esteira para outra.</li>
          </ul>
        </Bloco>
      </>
    )
    case 'camadas': return (
      <>
        <Bloco titulo="Duas peças em cada camada">
          <p className="m-0">Toda camada tem um <b>misturador</b>, que traz informação dos outros tokens, e um <b>MLP</b>, que trabalha só no próprio token e funciona como uma memória de associações (“França” → “capital: Paris”).</p>
        </Bloco>
        <Bloco titulo="Os dois tipos de misturador">
          <p className="m-0"><b>Gated DeltaNet</b> (24 camadas): uma atenção linear, que guarda um resumo do passado numa memória recorrente. Não tem um “peso por token” para mostrar.</p>
          <p className="m-0"><b>Atenção cheia</b> (8 camadas, as colunas com o olho: 3, 7, 11, …, 31): pode olhar diretamente qualquer token anterior, com um peso para cada um.</p>
          <p className="m-0 text-[14px] muted">No Qwen3.5 o padrão se repete: três camadas DeltaNet e uma de atenção cheia.</p>
        </Bloco>
      </>
    )
    case 'neuronio': return (
      <>
        {neuronio && (
          <div className="panel p-3 mb-4 text-[14px]">
            Você clicou no <b>neurônio {neuronio.id}</b> da <b>camada {neuronio.camada}</b>: ativação relativa <b>{neuronio.valor.toFixed(2).replace('.', ',')}</b>
            {' '}({neuronio.valor >= 0 ? 'positiva, coral' : 'negativa, azul'}).
          </div>
        )}
        <Bloco titulo="O que é um neurônio aqui">
          <p className="m-0">Dentro do MLP o vetor é expandido de 4 096 para <b>12 288</b> números e depois comprimido de volta. Cada um desses 12 288 números é um “neurônio”: ele acende quando reconhece certo padrão no vetor.</p>
          <Formula tex={String.raw`\text{neurônios} = \mathrm{SiLU}(W_{\text{gate}}\,h)\odot(W_{\text{up}}\,h), \qquad \text{saída} = W_{\text{down}}\cdot\text{neurônios}`} />
        </Bloco>
        <Bloco titulo="Como ler as cores">
          <ul className="m-0 pl-5 grid gap-1 list-disc">
            <li><b>Coral</b> = ativação positiva; <b>azul</b> = negativa; <b>tamanho</b> = intensidade. Cinza = camada ainda não calculada.</li>
            <li>Os valores são relativos ao maior neurônio daquela camada; mostramos os 12 mais ativos nos prompts da França e da {m.paisContraste}.</li>
            <li>Compare técnicas: quando a intervenção funciona, o padrão de neurônios das últimas camadas muda.</li>
          </ul>
        </Bloco>
      </>
    )
    case 'resposta': return (
      <>
        <Bloco titulo="Palpite agora (durante a animação)">
          <p className="m-0">Em cada camada aplicamos ao vetor a mesma “cabeça de saída” que o modelo usa no fim. Isso se chama <b>logit lens</b>: mostra a palavra que o modelo diria se parasse naquela camada.</p>
          <Formula tex={String.raw`p_l(\text{token}) = \mathrm{softmax}\big(W_U\,\mathrm{RMSNorm}(h^{(l)})\big)`}
            legenda={[[String.raw`W_U`, `um vetor por palavra do vocabulário (${m.vocab.toLocaleString('pt-BR')} tokens)`]]} />
          <p className="m-0">Nas primeiras camadas o palpite parece aleatório (às vezes em chinês ou russo): o vetor ainda não está numa forma que a saída entenda.</p>
        </Bloco>
        <Bloco titulo="Resposta final">
          <p className="m-0">Quando a animação termina, a caixa mostra a <b>resposta</b>: o token mais provável depois da última camada, ou seja, o que o modelo realmente escreveria. Nesta simulação (prompt da {ctx.nomePais}) a resposta é “{ctx.resposta.trim()}”{ctx.resposta.trim() === ctx.capital ? <>, com {pct(ctx.pFinal)} de chance</> : null}.</p>
        </Bloco>
      </>
    )
    case 'intervencao': return (
      <Bloco titulo="As marcas sobre a rede">
        <ul className="m-0 pl-5 grid gap-2 list-disc">
          <li><b>Ponto violeta pulsando</b>: a camada que está sendo calculada agora.</li>
          <li><b>+v</b> (activation steering): a camada onde o vetor “França − {m.paisContraste}” é somado.</li>
          <li><b>✕</b> embaixo da coluna (bloquear a atenção): camada em que o último token não pode ler “ França”.</li>
          <li><b>−r̂</b> (abliteração): a direção “França” sendo apagada na saída daquela camada; acontece em todas.</li>
          <li><b>Olho</b> no topo: camada de atenção cheia.</li>
        </ul>
      </Bloco>
    )
    case 'bussola': return (
      <>
        <Bloco titulo="Para onde o vetor aponta">
          <p className="m-0">O vetor tem 4 096 dimensões; a bússola o resume em duas perguntas: quão parecido ele é com a direção que a saída usa para escrever “ Paris” (eixo →) e com a de “{m.alvos.contraste}” (eixo ↑).</p>
          <Formula tex={String.raw`x = \cos\big(g\odot \hat h,\; W_U[\text{Paris}]\big), \qquad y = \cos\big(g\odot \hat h,\; W_U[\text{${m.alvos.contraste.trim()}}]\big)`}
            legenda={[[String.raw`g\odot\hat h`, 'o vetor normalizado como a saída o enxerga (RMSNorm final)']]} />
        </Bloco>
        <Bloco titulo="Como ler">
          <p className="m-0">Cada ponto é uma camada. Abaixo da diagonal o vetor está do <b>lado Paris</b>; acima, do lado {m.capitalContraste}. Os tracejados mostram o caminho normal dos prompts da França e da {m.paisContraste}, para comparar com a técnica escolhida.</p>
        </Bloco>
      </>
    )
    case 'placar': return (
      <Bloco titulo="O placar">
        <p className="m-0">Mostra, camada a camada, a probabilidade que o modelo daria a “ Paris” (coral) e a “ {m.capitalContraste}” (azul) se parasse ali (logit lens). O tracejado é a passagem sem intervenção, para ver o efeito da técnica.</p>
        <p className="m-0">O grande número no topo é o palpite atual; quando a animação termina, a frase de baixo traz a probabilidade final de verdade.</p>
      </Bloco>
    )
  }
}
