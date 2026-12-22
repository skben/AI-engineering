/**
 * Site configuration. Edit here — build.js and templates read everything.
 * No npm dependencies; plain CommonJS.
 */
'use strict';

const path = require('path');

/** Upstream English curriculum (read-only; never modified by this project).
 *  The Italian translations in content/ were made against `commit`: run
 *  `node scripts/fetch-upstream.mjs` to clone it into ./upstream. */
const UPSTREAM = {
  repo: 'https://github.com/rohitg00/ai-engineering-from-scratch',
  commit: 'ac53ac7987889b1889f08c5a34f339c024f314cd',
};

/** Local checkout of the upstream repo. Override with SRC_REPO=/path. */
const SRC_REPO = process.env.SRC_REPO
  ? path.resolve(process.env.SRC_REPO)
  : path.join(__dirname, 'upstream');

/** Root-relative base for all generated URLs. '/' for domain-root deploys;
 *  use '/nome-repo/' for a GitHub Pages project site. Overridable via --base. */
const BASE = '/';

/** Where build output goes. */
const DIST = path.join(__dirname, 'dist');

/** Site language. Every page is rendered in it; anything not yet
 *  translated falls back to the English source with a visible note. */
const LANG = 'it';

/** Italian lesson text: content/it/phases/<phase>/<lesson>/docs/it.md */
const IT_CONTENT = path.join(__dirname, 'content', 'it');

/** Italian quizzes, same schema as upstream phases/<phase>/<lesson>/quiz.json */
const IT_QUIZ = path.join(__dirname, 'content', 'it-quiz');

/** Italian text overlays for lesson asset SVGs, at
 *  it-figures/phases/<phase>/<lesson>/<stem>.json — a flat
 *  { "exact text in the svg": "testo italiano" } map. The build rewrites
 *  <text> content and emits <stem>.it.svg next to the English copy.
 *  Regenerate the skeletons with `node scripts/prep-it.mjs`. */
const IT_FIGURES = path.join(__dirname, 'content', 'it-figures');

/** Italian long captions for interactive figures (vendor/figures), one
 *  JSON map per provider file: scripts/fig-caps/it/<provider>.json */
const IT_FIG_CAPS = path.join(__dirname, 'scripts', 'fig-caps', 'it');

/** Italian overlays for the learning-path manifests (upstream learning-paths/). */
const IT_PATHS = path.join(__dirname, 'src', 'data', 'paths-it');

const SITE = {
  name: 'AI Engineering da zero',
  /** Short brand for the navbar corner. */
  brand: 'AI Engineering',
  description:
    '542 lezioni pratiche in 20 fasi. Costruisci ogni algoritmo partendo dalla matematica, poi esegui la stessa operazione con la libreria di produzione.',
  /** Navbar GitHub button and footer credit. */
  author: 'AI Engineering da zero — edizione italiana',
  github: 'https://github.com/rohitg00/ai-engineering-from-scratch',
  githubLabel: 'rohitg00/ai-engineering-from-scratch',
  /** Motto banner above the footer on every page. mottoBy: '' hides the
   *  attribution line; motto: '' hides the whole banner. */
  motto: 'Stay hungry, stay foolish.',
  mottoBy: 'Steve Jobs',
  /** Original curriculum the lesson content comes from (footer attribution). */
  source: {
    url: UPSTREAM.repo,
    label: 'rohitg00/ai-engineering-from-scratch',
  },
  /** Italian edition derived from the bilingual en/zh site by Musen.Lin. */
  derivedFrom: {
    url: 'https://github.com/markhunter123/AI-engineering',
    label: 'markhunter123/AI-engineering',
  },
};

/** Enhancement endpoints for progressive enhancement. Loaded lazily by
 *  enhance.js and skipped entirely when the page does not need them.
 *  Both KaTeX (vendor/katex) and mermaid (vendor/mermaid, ESM + chunks)
 *  are self-hosted — copied to assets/ at build time — so math and
 *  diagrams render with zero network access. */
const CDN = {
  katexCss: BASE + 'assets/katex/katex.min.css',
  katexJs: BASE + 'assets/katex/katex.min.js',
  mermaid: BASE + 'assets/mermaid/mermaid.esm.min.mjs',
};

/** Italian phase titles and hooks (upstream phase READMEs are English-only). */
const PHASE_IT = {
  '00-setup-and-tooling': ['Ambiente e strumenti', 'Prepara l\'ambiente per tutto quello che segue.'],
  '01-math-foundations': ['Fondamenti di matematica', 'L\'intuizione dietro ogni algoritmo di AI, attraverso il codice e non i libri di testo.'],
  '02-ml-fundamentals': ['Fondamenti di machine learning', 'Il machine learning classico è ancora la spina dorsale della maggior parte dell\'AI in produzione.'],
  '03-deep-learning-core': ['Deep learning: le basi', 'Reti neurali dai principi primi. Nessun framework finché non ne hai costruito uno tu.'],
  '04-computer-vision': ['Computer vision', 'Dai pixel alla comprensione: immagini, video e 3D.'],
  '05-nlp-foundations-to-advanced': ['NLP: dalle basi agli argomenti avanzati', 'Il linguaggio è l\'interfaccia verso l\'intelligenza. Padroneggia ogni livello.'],
  '06-speech-and-audio': ['Voce e audio', 'L\'altra metà della comunicazione umana. Ascoltare, capire, parlare.'],
  '07-transformers-deep-dive': ['Transformer in profondità', 'L\'architettura che ha cambiato tutto. Capiscine ogni layer.'],
  '08-generative-ai': ['AI generativa', 'Crea immagini, video, audio, 3D e altro ancora.'],
  '09-reinforcement-learning': ['Apprendimento per rinforzo', 'Agent che imparano facendo. Le fondamenta dell\'RLHF.'],
  '10-llms-from-scratch': ['LLM da zero', 'Costruisci, addestra e comprendi i large language model.'],
  '11-llm-engineering': ['LLM engineering', 'Metti al lavoro gli LLM in applicazioni di produzione.'],
  '12-multimodal-ai': ['AI multimodale', 'Modelli che vedono, ascoltano, leggono e ragionano su più modalità.'],
  '13-tools-and-protocols': ['Strumenti e protocolli', 'Le interfacce tra l\'AI e il mondo reale.'],
  '14-agent-engineering': ['Agent engineering', 'Il cuore dell\'AI engineering moderno. Costruisci agent dai principi primi.'],
  '15-autonomous-systems': ['Sistemi autonomi', 'Agent che funzionano senza intervento umano, in sicurezza.'],
  '16-multi-agent-and-swarms': ['Multi-agent e sciami', 'Coordinamento, comportamenti emergenti e intelligenza collettiva.'],
  '17-infrastructure-and-production': ['Infrastruttura e produzione', 'Porta l\'AI nel mondo reale. Scala, monitora, ottimizza.'],
  '18-ethics-safety-alignment': ['Etica, sicurezza e allineamento', 'Costruisci un\'AI che aiuti l\'umanità. Non è facoltativo.'],
  '19-capstone-projects': ['Progetti finali', 'Dimostra tutto ciò che hai imparato. Costruisci sistemi da portfolio.'],
};

/** Italian titles for the learning-path stage ids. */
const STAGE_IT = {
  'common-core': 'Nucleo comune',
  'role-practice': 'Pratica del ruolo',
  'proof-project': 'Progetto dimostrativo',
  'interview-readiness-evidence': 'Preparazione ai colloqui ed evidenze',
};

module.exports = {
  UPSTREAM, SRC_REPO, BASE, DIST, LANG, IT_CONTENT, IT_QUIZ, IT_FIGURES, IT_FIG_CAPS, IT_PATHS,
  SITE, CDN, PHASE_IT, STAGE_IT,
};
