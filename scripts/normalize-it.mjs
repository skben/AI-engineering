#!/usr/bin/env node
/* Uniforma nelle lezioni italiane le intestazioni ricorrenti (titoli H2 fissi e
 * intestazione della tabella "Termini chiave"), abbinandole per posizione
 * all'originale inglese. Uso: node scripts/normalize-it.mjs [--dry] */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(process.env.SRC_REPO || path.join(ROOT, 'upstream'), 'phases');
const OUT = path.join(ROOT, 'content', 'it', 'phases');
const dry = process.argv.includes('--dry');

const H2 = {
  'Learning Objectives': 'Obiettivi di apprendimento', 'The Problem': 'Il problema', Problem: 'Problema',
  'The Concept': 'Il concetto', Concept: 'Concetto', 'Build It': 'Costruiscilo', 'Use It': 'Usalo',
  'Ship It': 'Mettilo in produzione', 'Verify It': 'Verificalo', Exercises: 'Esercizi', 'Key Terms': 'Termini chiave',
  'Further Reading': 'Letture consigliate', Hints: 'Suggerimenti', Summary: 'Riepilogo', 'Practice Lab': 'Laboratorio pratico',
  'Interactive Lab': 'Laboratorio interattivo', 'Capstone Connection': 'Collegamento al progetto finale',
  Prerequisites: 'Prerequisiti', Pitfalls: 'Insidie',
};
const HEAD = {
  '| Term | What people say | What it actually means |': '| Termine | Cosa si dice | Cosa significa davvero |',
  '| Term | What people say | What it means |': '| Termine | Cosa si dice | Cosa significa |',
  '| Term | Common usage | Precise meaning |': '| Termine | Uso comune | Significato preciso |',
  '| Term | What it actually means |': '| Termine | Cosa significa davvero |',
  '| Term | What it means |': '| Termine | Cosa significa |',
  '| Term | Meaning |': '| Termine | Significato |',
};
const isSep = (l) => /^\|[\s:|-]+\|?\s*$/.test(l || '');

/** Indici delle righe H2 e delle intestazioni di tabella fuori dai blocchi di codice. */
function scan(lines) {
  const h2 = []; const tables = []; let fence = null;
  lines.forEach((l, i) => {
    const m = l.match(/^\s*(`{3,}|~{3,})/);
    if (m) {
      if (!fence) fence = m[1];
      else if (m[1][0] === fence[0] && m[1].length >= fence.length && l.trim() === m[1]) fence = null;
      return;
    }
    if (fence) return;
    if (/^## /.test(l)) h2.push(i);
    if (/^\|/.test(l) && isSep(lines[i + 1])) tables.push(i);
  });
  return { h2, tables };
}

let files = 0; let changes = 0; const skipped = [];
const dirs = (d) => fs.readdirSync(d, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort();
for (const p of dirs(OUT)) {
  for (const l of dirs(path.join(OUT, p))) {
    const itP = path.join(OUT, p, l, 'docs', 'it.md');
    const enP = path.join(SRC, p, l, 'docs', 'en.md');
    if (!fs.existsSync(itP) || !fs.existsSync(enP)) continue;
    const en = fs.readFileSync(enP, 'utf8').split('\n');
    const it = fs.readFileSync(itP, 'utf8').split('\n');
    const a = scan(en); const b = scan(it);
    let n = 0;
    const apply = (ea, ib, map, key) => {
      if (ea.length !== ib.length) { skipped.push(p + '/' + l); return; }
      ea.forEach((ei, k) => {
        const to = map[key(en[ei])];
        if (to && it[ib[k]].trim() !== to) { it[ib[k]] = to; n++; }
      });
    };
    const h2 = Object.fromEntries(Object.entries(H2).map(([k, v]) => [k, '## ' + v]));
    apply(a.h2, b.h2, h2, (s) => s.slice(3).trim());
    apply(a.tables, b.tables, HEAD, (s) => s.trim().replace(/\s*\|\s*/g, ' | ').trim());
    if (n) { files++; changes += n; if (!dry) fs.writeFileSync(itP, it.join('\n')); }
  }
}
console.log((dry ? '[prova] ' : '') + changes + ' intestazioni uniformate in ' + files + ' lezioni');
if (skipped.length) console.log('Struttura diversa, saltate: ' + [...new Set(skipped)].join(', '));
