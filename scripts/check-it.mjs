#!/usr/bin/env node
/**
 * check-it.mjs — validate Italian translations against the English source.
 *
 *   node scripts/check-it.mjs lesson <phase>/<lesson>
 *   node scripts/check-it.mjs quiz   <phase>/<lesson>
 *   node scripts/check-it.mjs figure <phase>/<lesson>/<stem>
 *   node scripts/check-it.mjs caps   <provider>          (e.g. figures-agents2)
 *   node scripts/check-it.mjs path   <id>
 *   node scripts/check-it.mjs all    [--quiet]           (coverage + every check)
 *
 * Prints "OK" (exit 0) or a list of problems (exit 1). Warnings never fail.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = process.env.SRC_REPO || path.join(ROOT, 'upstream');
const read = (p) => fs.readFileSync(p, 'utf8');

/* ---------------------------------------------------------------- lesson */
function splitMd(md) {
  const lines = md.replace(/\r\n/g, '\n').split('\n');
  const code = [];
  const prose = [];
  let cur = null;
  for (const line of lines) {
    if (/^\s*```/.test(line)) {
      if (cur === null) { cur = [line.trim()]; continue; }
      cur.push(line.trim());
      code.push(cur.join('\n'));
      cur = null;
      continue;
    }
    if (cur) cur.push(line);
    else prose.push(line);
  }
  if (cur) code.push(cur.join('\n') + '\n<UNCLOSED>');
  return { code, prose };
}

const metaLines = (prose) => prose.filter((l) => /^\*\*(Type|Languages?|Prerequisites|Time):\*\*/.test(l)).map((l) => l.trim());
const headings = (prose) => prose.filter((l) => /^#{1,6} /.test(l)).map((l) => l.match(/^#+/)[0].length);
const multiset = (arr) => arr.slice().sort().join('\u0000');

function urls(proseText) {
  return [...proseText.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]);
}
function displayMath(proseText) {
  return [...proseText.matchAll(/\$\$[\s\S]+?\$\$/g)].map((m) => m[0].replace(/\s+/g, ' '));
}
function englishScore(text) {
  const words = text.toLowerCase().match(/[a-zà-ù']+/g) || [];
  if (words.length < 80) return 0;
  const en = new Set(['the', 'and', 'is', 'are', 'of', 'with', 'this', 'that', 'you', 'your', 'when', 'what', 'which', 'it', 'to', 'for', 'from']);
  let hits = 0;
  for (const w of words) if (en.has(w)) hits++;
  return hits / words.length;
}

function checkLesson(id) {
  const errs = [];
  const warns = [];
  const enP = path.join(SRC, 'phases', id, 'docs', 'en.md');
  const itP = path.join(ROOT, 'content', 'it', 'phases', id, 'docs', 'it.md');
  if (!fs.existsSync(enP)) return { errs: ['sorgente inglese assente: ' + enP], warns };
  if (!fs.existsSync(itP)) return { errs: ['traduzione assente: ' + itP], warns };
  const en = splitMd(read(enP));
  const it = splitMd(read(itP));

  if (en.code.length !== it.code.length) {
    errs.push('numero di blocchi di codice diverso: en=' + en.code.length + ' it=' + it.code.length);
  } else {
    en.code.forEach((c, i) => {
      if (c !== it.code[i]) {
        const a = c.split('\n'); const b = it.code[i].split('\n');
        let j = 0; while (j < a.length && a[j] === b[j]) j++;
        errs.push('blocco di codice #' + (i + 1) + ' modificato (riga ' + (j + 1) + '): en=' + JSON.stringify((a[j] || '').slice(0, 80)) + ' it=' + JSON.stringify((b[j] || '').slice(0, 80)));
      }
    });
  }
  const mEn = metaLines(en.prose); const mIt = metaLines(it.prose);
  if (multiset(mEn) !== multiset(mIt)) errs.push('righe di metadati diverse: en=' + JSON.stringify(mEn) + ' it=' + JSON.stringify(mIt));

  const firstIt = it.prose.find((l) => l.trim());
  if (!firstIt || !/^# \S/.test(firstIt)) errs.push('la prima riga non vuota deve essere il titolo H1');

  const hEn = headings(en.prose); const hIt = headings(it.prose);
  if (hEn.join(',') !== hIt.join(',')) errs.push('struttura dei titoli diversa: en=[' + hEn.join(',') + '] it=[' + hIt.join(',') + ']');

  const pEn = en.prose.join('\n'); const pIt = it.prose.join('\n');
  const uEn = urls(pEn); const uIt = urls(pIt);
  if (multiset(uEn) !== multiset(uIt)) {
    const missing = uEn.filter((u) => !uIt.includes(u));
    const extra = uIt.filter((u) => !uEn.includes(u));
    errs.push('URL dei link diversi. mancanti: ' + JSON.stringify(missing.slice(0, 5)) + ' in più: ' + JSON.stringify(extra.slice(0, 5)));
  }
  if (multiset(displayMath(pEn)) !== multiset(displayMath(pIt))) errs.push('formule $$...$$ modificate');

  const score = englishScore(pIt.replace(/`[^`]*`/g, ' '));
  if (score > 0.06) errs.push('la prosa sembra ancora in inglese (indice ' + score.toFixed(3) + ')');
  else if (score > 0.035) warns.push('molte parole inglesi nella prosa (indice ' + score.toFixed(3) + ')');

  const ratio = pIt.length / Math.max(1, pEn.length);
  if (ratio < 0.75) errs.push('traduzione troppo corta (rapporto ' + ratio.toFixed(2) + '): manca del testo?');
  else if (ratio > 1.7) warns.push('traduzione molto più lunga dell\'originale (rapporto ' + ratio.toFixed(2) + ')');
  return { errs, warns };
}

/* ------------------------------------------------------------------ quiz */
function quizQuestions(p) {
  const parsed = JSON.parse(read(p));
  return Array.isArray(parsed) ? parsed : parsed.questions || [];
}
function checkQuiz(id) {
  const errs = []; const warns = [];
  const enP = path.join(SRC, 'phases', id, 'quiz.json');
  const itP = path.join(ROOT, 'content', 'it-quiz', 'phases', id, 'quiz.json');
  if (!fs.existsSync(enP)) return { errs: ['quiz inglese assente'], warns };
  if (!fs.existsSync(itP)) return { errs: ['traduzione assente: ' + itP], warns };
  let en; let it;
  try { en = quizQuestions(enP); } catch (e) { return { errs: ['quiz inglese non valido'], warns }; }
  try { it = quizQuestions(itP); } catch (e) { return { errs: ['JSON non valido: ' + e.message], warns }; }
  if (en.length !== it.length) errs.push('numero di domande diverso: en=' + en.length + ' it=' + it.length);
  en.forEach((q, i) => {
    const t = it[i];
    if (!t) return;
    for (const k of Object.keys(q)) {
      if (['question', 'options', 'explanation'].includes(k)) continue;
      if (JSON.stringify(q[k]) !== JSON.stringify(t[k])) errs.push('domanda ' + (i + 1) + ': campo "' + k + '" modificato');
    }
    if (typeof t.question !== 'string' || !t.question.trim()) errs.push('domanda ' + (i + 1) + ': testo mancante');
    if (!Array.isArray(t.options) || t.options.length !== (q.options || []).length) errs.push('domanda ' + (i + 1) + ': numero di opzioni diverso');
    if (q.explanation && !t.explanation) errs.push('domanda ' + (i + 1) + ': spiegazione mancante');
    if (t.question === q.question && q.question.length > 40) errs.push('domanda ' + (i + 1) + ': non tradotta');
  });
  const allIt = it.map((q) => [q.question, ...(q.options || []), q.explanation || ''].join(' ')).join(' ');
  const score = englishScore(allIt.replace(/`[^`]*`/g, ' '));
  if (score > 0.06) errs.push('il quiz sembra ancora in inglese (indice ' + score.toFixed(3) + ')');
  return { errs, warns };
}

/* ---------------------------------------------------------- dictionaries */
function checkDict(file, { allowSameRatio = 0.6 } = {}) {
  const errs = []; const warns = [];
  if (!fs.existsSync(file)) return { errs: ['file assente: ' + file], warns };
  let d;
  try { d = JSON.parse(read(file)); } catch (e) { return { errs: ['JSON non valido: ' + e.message], warns }; }
  const keys = Object.keys(d);
  let same = 0; let wordy = 0;
  for (const k of keys) {
    if (typeof d[k] !== 'string' || d[k] === '') errs.push('valore vuoto per ' + JSON.stringify(k.slice(0, 60)));
    // le etichette con codice (a=b, x_y, a.b) restano legittimamente identiche
    else if (d[k] === k && !/\w=\S|\w_\w|[a-z]\.[a-z]/.test(k) && /[a-z]{3,}\s+[a-z]{3,}/i.test(k)) { same++; wordy++; }
  }
  if (wordy > 0 && same / keys.length > allowSameRatio) errs.push(same + '/' + keys.length + ' voci con testo identico all\'inglese: non tradotte?');
  return { errs, warns, keys };
}

function checkFigure(id) {
  const file = path.join(ROOT, 'content', 'it-figures', 'phases', id + '.json');
  return checkDict(file);
}

function capsSource(provider) {
  const p = path.join(ROOT, 'scripts', 'fig-caps', 'en', provider + '.txt');
  const out = {};
  for (const line of read(p).split('\n')) {
    const tab = line.indexOf('\t');
    if (tab < 0) continue;
    out[line.slice(0, tab)] = JSON.parse(line.slice(tab + 1));
  }
  return out;
}
function checkCaps(provider) {
  const file = path.join(ROOT, 'scripts', 'fig-caps', 'it', provider + '.json');
  const r = checkDict(file, { allowSameRatio: 0.2 });
  if (r.errs.length && !r.keys) return r;
  const src = capsSource(provider);
  const missing = Object.keys(src).filter((k) => !r.keys.includes(k));
  const extra = r.keys.filter((k) => !(k in src));
  if (missing.length) r.errs.push('chiavi mancanti: ' + missing.join(', '));
  if (extra.length) r.errs.push('chiavi sconosciute: ' + extra.join(', '));
  return r;
}

function checkPath(id) {
  const errs = []; const warns = [];
  const enP = path.join(SRC, 'learning-paths', id + '.json');
  const itP = path.join(ROOT, 'src', 'data', 'paths-it', id + '.json');
  if (!fs.existsSync(itP)) return { errs: ['file assente: ' + itP], warns };
  let en; let it;
  try { en = JSON.parse(read(enP)); it = JSON.parse(read(itP)); } catch (e) { return { errs: ['JSON non valido: ' + e.message], warns }; }
  if (it.id !== en.id) errs.push('id diverso');
  if (!it.title) errs.push('title mancante');
  if (en.summary && !it.summary) errs.push('summary mancante');
  const len = (a) => (Array.isArray(a) ? a.length : 0);
  if (len(en.prerequisites) !== len(it.prerequisites)) errs.push('prerequisites: lunghezza diversa');
  if (len(en.responsibilities) !== len(it.responsibilities)) errs.push('responsibilities: lunghezza diversa');
  if (len(en.goodFitIf) !== len(it.goodFitIf)) errs.push('goodFitIf: lunghezza diversa');
  const enStages = (en.stages || []).map((s) => s.id).filter(Boolean);
  const itStages = (it.stages || []).map((s) => s && s.id);
  for (const s of enStages) if (!itStages.includes(s)) errs.push('stage mancante: ' + s);
  return { errs, warns };
}

/* ------------------------------------------------------------------- all */
function lessonIds() {
  const out = [];
  const pd = path.join(SRC, 'phases');
  for (const p of fs.readdirSync(pd).filter((d) => /^\d{2}-/.test(d)).sort()) {
    for (const l of fs.readdirSync(path.join(pd, p)).filter((d) => /^\d{2}-/.test(d)).sort()) {
      if (fs.existsSync(path.join(pd, p, l, 'docs', 'en.md'))) out.push(p + '/' + l);
    }
  }
  return out;
}

function runAll(quiet) {
  const ids = lessonIds();
  const groups = {
    lesson: ids,
    quiz: ids.filter((id) => fs.existsSync(path.join(SRC, 'phases', id, 'quiz.json'))),
    figure: [],
    caps: fs.readdirSync(path.join(ROOT, 'scripts', 'fig-caps', 'en')).map((f) => f.replace(/\.txt$/, '')),
    path: fs.readdirSync(path.join(SRC, 'learning-paths')).filter((f) => f.endsWith('.json')).map((f) => f.replace(/\.json$/, '')),
  };
  for (const id of ids) {
    const ad = path.join(SRC, 'phases', id, 'assets');
    if (!fs.existsSync(ad)) continue;
    for (const f of fs.readdirSync(ad).filter((x) => x.toLowerCase().endsWith('.svg'))) groups.figure.push(id + '/' + f.replace(/\.svg$/i, ''));
  }
  const fns = { lesson: checkLesson, quiz: checkQuiz, figure: checkFigure, caps: checkCaps, path: checkPath };
  let bad = 0;
  for (const [kind, list] of Object.entries(groups)) {
    let ok = 0; let missing = 0; const failed = [];
    for (const id of list) {
      const r = fns[kind](id);
      if (!r.errs.length) ok++;
      else if (/assente/.test(r.errs[0])) missing++;
      else failed.push([id, r.errs]);
    }
    console.log(kind.padEnd(7) + ' ok ' + ok + '/' + list.length + '  mancanti ' + missing + '  con errori ' + failed.length);
    if (!quiet) for (const [id, e] of failed) console.log('   ✗ ' + id + ': ' + e[0] + (e.length > 1 ? ' (+' + (e.length - 1) + ')' : ''));
    bad += failed.length + missing;
  }
  process.exit(bad ? 1 : 0);
}

/* ------------------------------------------------------------------ main */
const [kind, id] = process.argv.slice(2);
if (kind === 'all') runAll(process.argv.includes('--quiet'));
const fns = { lesson: checkLesson, quiz: checkQuiz, figure: checkFigure, caps: checkCaps, path: checkPath };
if (!fns[kind] || !id) {
  console.error('uso: node scripts/check-it.mjs <lesson|quiz|figure|caps|path> <id> | all');
  process.exit(2);
}
const { errs, warns } = fns[kind](id.replace(/\/$/, ''));
for (const w of warns) console.log('avviso: ' + w);
if (errs.length) {
  for (const e of errs) console.log('ERRORE: ' + e);
  process.exit(1);
}
console.log('OK');
