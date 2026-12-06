import type { Props } from './App'
import { Secao, Tex } from './ui'

const LINHAS: [string, string, string, string][] = [
  ['Logit lens', 'observar', String.raw`\mathrm{softmax}(W_U\,\mathrm{RMSNorm}(h^{(l)}))`, 'O que o vetor “diria” se a rede parasse na camada l.'],
  ['Sonda linear', 'observar', String.raw`\mathrm{softmax}(W h^{(l)} + b)`, 'Se uma informação está codificada em linha reta no vetor (não prova que é usada).'],
  ['SAE', 'observar', String.raw`f=\mathrm{TopK}(W_{\text{enc}}h+b_{\text{enc}}),\ \hat h = W_{\text{dec}}f+b_{\text{dec}}`, 'Em quais conceitos (direções de um dicionário) o vetor se decompõe.'],
  ['Cosseno / PCA', 'observar', String.raw`\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}`, 'Para onde o vetor aponta e quando prompts diferentes se separam.'],
  ['Activation patching', 'causar', String.raw`h^{(l)}_t \leftarrow h^{(l)}_{t,\text{limpo}}`, 'Qual pedaço do cálculo é necessário e suficiente para a resposta.'],
  ['DLA', 'atribuir', String.raw`(g\odot \Delta W_U)\cdot o_c / \mathrm{RMS}`, 'Quanto cada componente empurra o logit diretamente.'],
  ['Activation steering', 'intervir', String.raw`h \leftarrow h + \alpha v`, 'Mudar o comportamento somando uma direção, sem treinar.'],
  ['Attention steering', 'intervir', String.raw`\tilde a_{ij} \propto a_{ij}\,s^{[j\in S]}`, 'Mudar para onde um token olha; com s = 0, bloquear um caminho.'],
  ['Abliteração', 'intervir', String.raw`h \leftarrow h - (h\cdot\hat r)\hat r`, 'Remover um conceito de todas as camadas (ou dos pesos, de vez).'],
]

export function SecaoMetodo({ d }: Props) {
  return (
    <Secao id="metodo" numero="Referência" titulo="As técnicas lado a lado"
      pergunta="Observar diz o que está no vetor; intervir diz o que o modelo usa. Uma explicação confiável precisa das duas coisas.">
      <div className="scroll-x">
        <table className="w-full text-[14px] border-collapse min-w-[720px]">
          <thead>
            <tr className="text-left" style={{ borderBottom: '2px solid var(--ink)' }}>
              <th className="py-2 pr-3">Técnica</th><th className="py-2 pr-3">Tipo</th><th className="py-2 pr-3">Fórmula</th><th className="py-2">Responde</th>
            </tr>
          </thead>
          <tbody>
            {LINHAS.map(([t, k, f, r]) => (
              <tr key={t} style={{ borderBottom: '1px solid var(--rule)' }}>
                <td className="py-2.5 pr-3 font-bold whitespace-nowrap">{t}</td>
                <td className="py-2.5 pr-3 muted whitespace-nowrap">{k}</td>
                <td className="py-2.5 pr-3"><Tex s={f} /></td>
                <td className="py-2.5 muted">{r}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid gap-8 mt-10 md:grid-cols-2">
        <div>
          <h3 className="text-[17px] font-bold">Como os dados foram gerados</h3>
          <ul className="text-[15px] mt-2 pl-5 grid gap-1.5">
            <li>Modelo {d.meta.modelo} em bf16 numa RTX 5090, Hugging Face Transformers, hooks na saída de cada uma das 32 camadas; a atenção cheia foi recalculada explicitamente para capturar e editar os pesos.</li>
            <li>Prompt principal com dois exemplos (Itália → Roma, Espanha → Madri) e contraste “{d.meta.paisContraste}”, que tem o mesmo número de tokens, para o patching posição a posição.</li>
            <li>Sondas, PCA e direção de conceito: {d.meta.paises.length} países × {d.meta.templates.length} frases-modelo. Sondas treinadas nas frases {d.meta.treino.map((t) => t + 1).join(', ')} e testadas nas {d.meta.teste.map((t) => t + 1).join(' e ')}.</li>
            <li>Intervenções só na passada que lê o prompt; a geração continua normalmente a partir daí (gulosa, 8 tokens).</li>
            <li>SAEs Qwen-Scope (TopK, k = 50, 65 536 features, resid_post), uma por camada.</li>
          </ul>
        </div>
        <div>
          <h3 className="text-[17px] font-bold">Limites desta análise</h3>
          <ul className="text-[15px] mt-2 pl-5 grid gap-1.5 muted">
            <li>É um único fato (França → Paris). Os padrões batem com a literatura de recuperação de fatos, mas não foram testados aqui em muitos fatos.</li>
            <li>O logit lens é pouco confiável nas camadas iniciais; um “tuned lens” treinado corrigiria isso.</li>
            <li>As camadas Gated DeltaNet não têm pesos de atenção por token; a passagem por elas é medida por patching e por bloqueio, não visualizada diretamente.</li>
            <li>Os SAEs foram treinados no modelo Base; os rótulos das features são automáticos (tokens que a direção promove) e devem ser lidos como pistas.</li>
            <li>Steering e abliteração mostram que uma direção é suficiente para mudar o comportamento, não que seja a única representação do conceito.</li>
          </ul>
        </div>
      </div>
    </Secao>
  )
}
