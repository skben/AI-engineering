#!/usr/bin/env node
/**
 * prep-it.mjs — prepare Italian translation work from the English source.
 *
 *   node scripts/prep-it.mjs
 *
 * 1. Creates a skeleton overlay for every lesson SVG that has translatable
 *    text: content/it-figures/phases/<phase>/<lesson>/<stem>.json, mapping
 *    each text node of the SVG to "" (to be filled). Existing files are
 *    merged: translated values are kept, keys gone from the SVG are dropped.
 * 2. Prints the lessons/quizzes/figures still to translate (see check-it.mjs
 *    for validation).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = process.env.SRC_REPO || path.join(ROOT, 'upstream');
const FIG = path.join(ROOT, 'content', 'it-figures', 'phases');

/** Same extraction the build applies: trimmed text between tags. */
export function svgTexts(svg) {
  const body = svg.replace(/<(style|script)[\s\S]*?<\/\1>/gi, '').replace(/<!--[\s\S]*?-->/g, '');
  const out = new Set();
  for (const m of body.matchAll(/>([^<>]+)</g)) {
    const t = m[1].trim();
    if (t && /[A-Za-z]/.test(t)) out.add(t);
  }
  return [...out];
}

let skeletons = 0; let keys = 0;
const phasesDir = path.join(SRC, 'phases');
for (const p of fs.readdirSync(phasesDir).filter((d) => /^\d{2}-/.test(d)).sort()) {
  for (const l of fs.readdirSync(path.join(phasesDir, p)).filter((d) => /^\d{2}-/.test(d)).sort()) {
    const ad = path.join(phasesDir, p, l, 'assets');
    if (!fs.existsSync(ad)) continue;
    for (const f of fs.readdirSync(ad).filter((x) => x.toLowerCase().endsWith('.svg'))) {
      const texts = svgTexts(fs.readFileSync(path.join(ad, f), 'utf8'));
      if (!texts.length) continue;
      const out = path.join(FIG, p, l, f.replace(/\.svg$/i, '') + '.json');
      let prev = {};
      if (fs.existsSync(out)) { try { prev = JSON.parse(fs.readFileSync(out, 'utf8')); } catch (_) { prev = {}; } }
      const dict = {};
      for (const t of texts) dict[t] = typeof prev[t] === 'string' ? prev[t] : '';
      fs.mkdirSync(path.dirname(out), { recursive: true });
      fs.writeFileSync(out, JSON.stringify(dict, null, 2) + '\n');
      skeletons++; keys += texts.length;
    }
  }
}
console.log('Figure overlays: ' + skeletons + ' files, ' + keys + ' text nodes');
