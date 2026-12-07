// Versão enxuta: só o simulador "O que você quer ver?". A versão completa (todas as seções) está
// no branch/tag versao-completa / v1-completa e publicada em ./completo/.
import { useDados, type Dados } from './data'
import { Simulador } from './simulador'
import { Protegido, Token } from './ui'

export interface Props { d: Dados; camada: number; setCamada: (c: number) => void }

const REPO = 'https://github.com/guilhermedallm4/qwen35-por-dentro'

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
    <>
      <header className="border-b" style={{ borderColor: 'var(--rule)' }}>
        <div className="wrap px-4 py-3 flex flex-wrap items-center gap-x-5 gap-y-1">
          <span className="font-extrabold text-[15px]" style={{ fontFamily: 'var(--font-display)' }}>Qwen3.5 por dentro</span>
          <nav className="flex gap-4 text-[14px] ml-auto" aria-label="Links">
            <a href="./completo/" style={{ color: 'var(--muted)' }}>Versão completa</a>
            <a href={REPO} style={{ color: 'var(--muted)' }}>Código</a>
          </nav>
        </div>
      </header>
      <main className="band pt-8">
        <div className="wrap">
          <h1 className="display text-[clamp(30px,4.2vw,50px)] max-w-[22ch]">Como o Qwen3.5-9B vai de “França” até “Paris”</h1>
          <p className="mt-3 text-[17px] max-w-[70ch] muted">
            Escolha uma técnica, aperte play e veja o modelo calcular a resposta camada a camada. Toque no
            {' '}<span className="info" aria-hidden style={{ width: 22, height: 22, fontSize: 12, verticalAlign: 'middle', cursor: 'default' }}>i</span>{' '}
            de cada técnica para entender o que ela faz, ou clique em qualquer parte da rede para saber o que ela é.
          </p>
          <div className="mt-4 flex flex-wrap gap-1 items-center">
            {m.tokensFR.map((t, i) => <Token key={i} t={t} tipo={i >= m.iniSujeito && i <= m.posSujeito ? 'fr' : i === ult ? 'last' : undefined} />)}
            <span className="mx-2 muted">→</span>
            <span className="tok fr" style={{ fontWeight: 700 }}>␣Paris</span>
          </div>
          <Protegido nome="simulador"><Simulador d={dados} /></Protegido>
        </div>
      </main>
      <footer className="band" style={{ background: 'var(--panel)', color: 'var(--muted)' }}>
        <div className="wrap grid gap-2 text-[14px] md:grid-cols-2">
          <p className="m-0">Medições reais do Qwen/Qwen3.5-9B (bf16), extraídas com hooks no Hugging Face Transformers. Neurônios, probabilidades e direções vêm do modelo; as linhas entre as camadas são ilustrativas.</p>
          <p className="m-0 md:text-right"><a href="./completo/" style={{ color: 'inherit' }}>Versão completa</a>, com logit lens, sondas, SAEs, circuito e fórmulas · <a href={REPO} style={{ color: 'inherit' }}>código</a></p>
        </div>
      </footer>
    </>
  )
}
