// Versão enxuta, numa tela só: o simulador "O que você quer ver?" com explicações em pop-up.
// A versão completa (todas as seções) está no branch/tag versao-completa / v1-completa.
import { useDados, type Dados } from './data'
import { Simulador } from './simulador'
import { Protegido, Token } from './ui'

export interface Props { d: Dados; camada: number; setCamada: (c: number) => void }

export default function App() {
  const { dados, erro, prog } = useDados()

  if (erro) return <p className="band">Não foi possível carregar os dados: {erro}</p>
  if (!dados) return (
    <div className="band wrap">
      <p className="text-[17px]">Carregando as medições do Qwen3.5-9B… {Math.round(prog * 100)}%</p>
      <div className="h-1 mt-3 rounded" style={{ background: 'var(--rule)' }}><div className="h-1 rounded" style={{ width: `${prog * 100}%`, background: 'var(--accent)' }} /></div>
    </div>
  )
  const m = dados.meta
  const ult = m.tokensFR.length - 1
  return (
    <main className="tela">
      <header className="flex flex-wrap items-center gap-x-6 gap-y-1.5 flex-none px-1">
        <h1 className="display text-[clamp(22px,2.1vw,30px)] m-0">Como o Qwen3.5-9B vai de “França” até “Paris”</h1>
        <div className="tokens-pequenos flex flex-wrap gap-1 items-center" aria-label="Prompt usado">
          {m.tokensFR.map((t, i) => <Token key={i} t={t} tipo={i >= m.iniSujeito && i <= m.posSujeito ? 'fr' : i === ult ? 'last' : undefined} />)}
          <span className="mx-1 muted">→</span>
          <span className="tok fr" style={{ fontWeight: 700 }}>␣Paris</span>
        </div>
      </header>
      <Protegido nome="simulador"><Simulador d={dados} /></Protegido>
    </main>
  )
}
