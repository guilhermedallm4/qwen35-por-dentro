// Versão enxuta, numa tela só: o simulador "O que você quer ver?" com explicações em pop-up.
// A versão completa (todas as seções) está no branch/tag versao-completa / v1-completa.
import { useDados, type Dados } from './data'
import { Simulador } from './simulador'
import { Protegido } from './ui'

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
  return (
    <main className="tela">
      <Protegido nome="simulador"><Simulador d={dados} /></Protegido>
    </main>
  )
}
