// Tipos e carregamento dos dados extraídos do Qwen3.5-9B pelo pipeline (pipeline/extrair.py e saes.py).
import { useEffect, useState } from 'react'

export type TopTok = [string, number]

export interface Meta {
  modelo: string; camadas: number; tipos: string[]; dModel: number; vocab: number
  promptFR: string; promptDE: string; paisContraste: string; capitalContraste: string
  tokensFR: string[]; tokensDE: string[]; posSujeito: number; iniSujeito: number
  alvos: { paris: string; contraste: string; roma: string }
  geracaoFR: string; geracaoDE: string
  pParisFR: number; pContDE: number; pParisDE: number; pContFR: number
  paises: { pais: string; capital: string }[]
  templates: string[]
  sondas: { camada: number; suj: number; ult: number; sujControle: number; ultControle: number; sujTreino: number; ultTreino: number }[]
  projSonda: { camada: number; fr: number; de: number; outros: number }[]
  treino: number[]; teste: number[]
}

export interface LensPonto { top: TopTok[]; pParis: number; pCont: number; rankParis: number; rankCont: number; ld: number; entropia: number }
export interface LogitLens { fr: { ultimo: LensPonto[]; sujeito: LensPonto[] }; de: { ultimo: LensPonto[]; sujeito: LensPonto[] } }

export interface Decomposicao {
  componentes: { camada: number; tipo: string; mixerDLA: number; mlpDLA: number; mixerNorm: number; mlpNorm: number; mixerSujDLA: number; mlpSujDLA: number }[]
  geometria: { camada: number; normaUlt: number; normaSuj: number; cosUlt: number; cosSuj: number; cosCamadaAnt: number; dlaAcum: number }[]
  embDLA: number; rmsFinal: number
}

export interface Patching {
  residuo: number[][]   // [camada+1][posição]
  componentes: { camada: number; tipo: string; mixerUlt: number; mixerSuj: number; mlpUlt: number; mlpSuj: number }[]
  ldFR: number; ldDE: number
  atencaoFR: Record<string, number[][]>; atencaoDE: Record<string, number[][]>
}

export interface Trajetoria { pParis: number[]; pCont: number[]; cosFR: number[]; cosDE: number[]; projConc: number[] }
export interface SteerPatch { camada: number; pParis: number; pCont: number; geracao: string; normaVetor: number; alphas: [number, number, number][]; vetorTokens: string[]; trajetoria: Trajetoria }
export interface SteerConceito { camada: number; normaVetor: number; vetorTokens: string[]; escalas: { alpha: number; pParis: number; pCont: number; geracao: string | null }[] }
export interface Steering { patch: { sujeito: SteerPatch[]; ultimo: SteerPatch[] }; conceito: SteerConceito[] }

export interface Amplificacao { fator: number; pParis: number; pRoma: number; pMadri: number; geracao: string; atencao: Record<string, number[]>; lens: number[] }
export interface CasoKO { id: string; nome: string; camadasFull: number[]; camadasLinear: number[]; pParis: number; top: TopTok[]; geracao: string; lens: number[] }
export interface Atencao {
  camadasFull: number[]; posSujeito: number[]; posRoma: number[]
  knockout: { camada: number | 'todas'; pParis: number; pRoma: number; pMadri: number; geracao: string }[]
  amplificar: { sujeito: Amplificacao[]; roma: Amplificacao[] }
  knockoutCombinado?: { casos: CasoKO[]; porCamada: { camada: number; tipo: string; pParis: number }[]; aPartirDe: { camada: number; pParis: number }[] }
}

export interface Abliteracao {
  camadaDirecao: number
  varredura: { camada: number; pParis: number; outros: number; outrosBase: number }[]
  geracaoAntes: string; geracaoDepois: string
  projAntes: number[]; projDepois: number[]; projUltAntes: number[]; projUltDepois: number[]
  lensAntes: number[]; lensDepois: number[]
  topDepois: TopTok[]
  paises: { pais: string; capital: string; antes: number; depois: number }[]
  direcaoTokens: string[]
}

export interface PCA { paises: string[]; camadaSteer?: number; camadas: { camada: number; var: number[]; pontos: [number, number][]; fr?: [number, number]; de?: [number, number]; steerSuj: [number, number] | null; ablit: [number, number] }[] }

export interface FeatureSAE {
  id: number; tokens: string[]; por: string[]; fr: number[]; de: number[]; dla: number; paises: number[]
  cond: Record<string, [number, number]>
}
export interface DecompItem { id: number; cos: number; tokens: string[] }
export interface CamadaSAE {
  camada: number; cos: number; fve: number; l0: number; ativasUltimo: number
  features: FeatureSAE[]
  decomposicao: { patchSujeito: DecompItem[]; patchUltimo: DecompItem[]; conceito: DecompItem[] }
}

export interface Dados {
  meta: Meta; lens: LogitLens; dec: Decomposicao; patching: Patching; steering: Steering
  atencao: Atencao; abl: Abliteracao; pca: PCA
}

async function json<T>(nome: string): Promise<T> {
  const r = await fetch(`./data/${nome}.json`)
  if (!r.ok) throw new Error(`${nome}: HTTP ${r.status}`)
  return r.json() as Promise<T>
}

export function useDados() {
  const [dados, setDados] = useState<Dados | null>(null)
  const [erro, setErro] = useState<string | null>(null)
  const [prog, setProg] = useState(0)
  useEffect(() => {
    const nomes = ['meta', 'logit_lens', 'decomposicao', 'patching', 'steering', 'atencao', 'abliteracao', 'pca'] as const
    let feitos = 0
    Promise.all(nomes.map((n) => json<unknown>(n).then((v) => { feitos++; setProg(feitos / nomes.length); return v })))
      .then(([meta, lens, dec, patching, steering, atencao, abl, pca]) =>
        setDados({ meta, lens, dec, patching, steering, atencao, abl, pca } as Dados))
      .catch((e) => setErro(String(e)))
  }, [])
  return { dados, erro, prog }
}

const cacheSAE = new Map<number, Promise<CamadaSAE | null>>()
export function useSAE(camada: number) {
  const [d, setD] = useState<CamadaSAE | null | undefined>(undefined)
  useEffect(() => {
    let vivo = true
    if (camada < 0) { setD(null); return }
    if (!cacheSAE.has(camada)) cacheSAE.set(camada, json<CamadaSAE>(`sae/layer_${camada}`).catch(() => null))
    setD(undefined)
    cacheSAE.get(camada)!.then((v) => { if (vivo) setD(v) })
    return () => { vivo = false }
  }, [camada])
  return d
}

// Traduções de tokens não latinos que aparecem nas leituras (para quem não lê chinês/russo/japonês)
export const TRADUCAO: Record<string, string> = {
  '巴黎': 'Paris (chinês)', '大革命': 'grande revolução (chinês): a Revolução Francesa', 'цуз': 'pedaço de “француз”, francês (russo)',
  '里昂': 'Lyon (chinês)', '法国': 'França (chinês)', '法國': 'França (chinês tradicional)', ' 파리': 'Paris (coreano)',
  'パリ': 'Paris (japonês)', ' パ': 'início de “パリ”, Paris (japonês)', 'パ': 'início de “パリ”, Paris (japonês)', 'のパ': '“de Pa(ris)” (japonês)',
  ' Франция': 'França (russo)', ' Франции': 'da França (russo)', ' Пари': 'início de “Париж”, Paris (russo)', ' француз': 'francês (russo)',
  '等其他': '“e outros” (chinês)', '等国家': '“e outros países” (chinês)', '路易': 'Luís (chinês): reis da França', '则是': '“já é” (chinês)',
  '缭绕': '“envolver” (chinês)', '不还': '“não devolver” (chinês)', '过往': '“passado” (chinês)', '洛阳市': 'Luoyang (chinês)',
  '万里': '“dez mil li” (chinês)', '名': '“nome” (chinês)', '比': '“comparar” (chinês)', '主': '“principal” (chinês)',
  '立': '“estabelecer” (chinês)', '贝': '“concha / Be-” (chinês)', '一级': '“primeiro nível” (chinês)', '近': '“perto” (chinês)',
  '卢': '“Lu-” (chinês)', '芒': '“Man-” (chinês)', '三大': '“os três grandes” (chinês)',
  '三者': '“os três” (chinês)', '这三': '“estes três” (chinês)', '这三种': '“estes três tipos” (chinês)', '这三个': '“estes três” (chinês)',
  '所在地': '“localização / sede” (chinês)', '址': '“endereço” (chinês)', '大本营': '“quartel-general” (chinês)',
  '成都': 'Chengdu (chinês)', '东京': 'Tóquio (chinês)', '北京': 'Pequim (chinês)', '零': '“zero” (chinês)',
  '的关系': '“a relação” (chinês)', 'の関係': '“a relação” (japonês)', '大餐': '“banquete” (chinês)',
  '等城市': '“e outras cidades” (chinês)', '和日本': '“e o Japão” (chinês)', '境内的': '“dentro do território de” (chinês)',
  '意大利': 'Itália (chinês)', '和上海': '“e Xangai” (chinês)', '法语': 'língua francesa (chinês)', '西班牙': 'Espanha (chinês)',
  '等国': '“e outros países” (chinês)', '和中国': '“e a China” (chinês)', '市的': '“da cidade” (chinês)', '等地的': '“de lugares como” (chinês)',
  '地理': '“geografia” (chinês)', '设在': '“sediado em” (chinês)', '设于': '“localizado em” (chinês)', '巴西': 'Brasil (chinês)',
  '行政区划': '“divisão administrativa” (chinês)', '籍': '“nacionalidade” (chinês)', '尼亚': '“-nia” (chinês, fim de nomes de país)',
  '首都': '“capital” (chinês/japonês)', '首府': '“capital” (chinês)', '城市': '“cidade” (chinês)', '国家': '“país” (chinês)',
}

export const fmtTok = (t: string | undefined) => {
  const s = (t ?? '').replace(/\n/g, '↵').replace(/\t/g, '⇥')
  return s.startsWith(' ') ? '␣' + s.slice(1) : s
}
export const pct = (v: number, casas = 1) => `${(v * 100).toFixed(casas).replace('.', ',')}%`
export const num = (v: number, casas = 2) => v.toFixed(casas).replace('.', ',')
