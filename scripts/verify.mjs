/**
 * verify.mjs — post-build integrity checks over dist/.
 *
 *   node build.js && node scripts/verify.mjs
 *
 * Checks:
 *  1. every internal href/src in every HTML page resolves to a file
 *  2. every lesson page is rendered and marked Italian (English fallbacks are
 *     reported as a warning)
 *  3. search/tree JSON parse and cover every lesson/phase
 *  4. quiz JSON inline blocks parse
 * Exits non-zero on any error; warnings are informational.
 */
import { promises as fs } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist');

const errors = [];
const warnings = [];

async function walk(dir, out = []) {
  for (const entry of await fs.readdir(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) await walk(full, out);
    else out.push(full);
  }
  return out;
}

function stripFencedBlocks(html) {
  // quiz-data JSON contains URLs that are not markup; drop those blocks first.
  // <pre> blocks are code shown as text: `href="` inside them is not markup.
  return html
    .replace(/<script type="application\/json"[\s\S]*?<\/script>/g, '')
    .replace(/<pre\b[\s\S]*?<\/pre>/g, '');
}

const INTERNAL = /^(?:[a-z]+:)?\/\//;

// --base=/repo/ : the site was built with node build.js --base=/repo/;
// every root-relative link must then start with that prefix.
let BASE = '/';
for (const arg of process.argv.slice(2)) {
  const m = arg.match(/^--base=(.+)$/);
  if (m) BASE = m[1].replace(/\/?$/, '/').replace(/^\/?/, '/');
}

async function main() {
  const files = await walk(root);
  const htmlFiles = files.filter((f) => f.endsWith('.html'));
  const exists = new Set(files.map((f) => path.relative(root, f).split(path.sep).join('/')));

  let linksChecked = 0;

  for (const file of htmlFiles) {
    const rel = path.relative(root, file).split(path.sep).join('/');
    const html = await fs.readFile(file, 'utf8');
    const cleaned = stripFencedBlocks(html);

    // Collect href/src candidates.
    const attrs = [...cleaned.matchAll(/\b(?:href|src)="([^"]+)"/g)].map((m) => m[1]);
    for (const raw of attrs) {
      if (!raw || raw.startsWith('#') || INTERNAL.test(raw)) continue;
      if (raw.startsWith('data:')) continue;
      linksChecked++;
      // Resolve root-relative URL against dist root, after stripping BASE.
      const clean = raw.split('#')[0].split('?')[0];
      if (!clean) continue;
      if (clean.startsWith('/') && !(clean + '/').startsWith(BASE)) {
        errors.push(rel + ' → link outside base ' + BASE + ': ' + raw);
        continue;
      }
      let target = decodeURIComponent(clean.startsWith('/') ? clean.slice(BASE.length) : clean).replace(/\/+$/, '');
      const candidates = target
        ? [target, target + '/index.html', target + '.html']
        : ['index.html'];
      if (!candidates.some((c) => exists.has(c))) {
        errors.push(rel + ' → broken link: ' + raw);
      }
    }

    // Inline anchors must exist in the same page (skip TOC-less pages).
    const anchors = new Set([...cleaned.matchAll(/id="([^"]+)"/g)].map((m) => m[1]));
    for (const m of cleaned.matchAll(/href="#([^"]+)"/g)) {
      linksChecked++;
      if (!anchors.has(m[1])) errors.push(rel + ' → broken anchor #' + m[1]);
    }
  }

  // --- lesson coverage --------------------------------------------------
  const lessonPages = (await walk(path.join(root, 'phases')))
    .filter((f) => f.endsWith('index.html'))
    .filter((f) => path.relative(path.join(root, 'phases'), f).split(path.sep).length === 3);
  const lessonCount = lessonPages.length;
  if (lessonCount < 500) errors.push('only ' + lessonCount + ' lesson pages rendered');
  let fallback = 0;
  for (const f of lessonPages) {
    const html = await fs.readFile(f, 'utf8');
    if (!html.includes('<html lang="it"')) errors.push('page not marked lang="it": ' + path.relative(root, f));
    if (html.includes('class="lesson-notice"')) fallback++;
  }
  if (fallback) warnings.push(fallback + ' lessons still shown in English (not translated yet)');

  // --- JSON assets --------------------------------------------------------
  const search = JSON.parse(await fs.readFile(path.join(root, 'assets', 'search', 'it.json'), 'utf8'));
  if (search.length < lessonCount) errors.push('search/it.json too small: ' + search.length);
  for (const entry of search) {
    if (!entry.u || !entry.t) errors.push('search/it entry missing u/t');
  }
  const tree = JSON.parse(await fs.readFile(path.join(root, 'assets', 'tree', 'it.json'), 'utf8'));
  if (Object.keys(tree).length !== 20) {
    errors.push('tree/it.json phases: ' + Object.keys(tree).length + ' (want 20)');
  }

  // --- inline quiz JSON parse ---------------------------------------------
  let quizBlocks = 0;
  for (const file of htmlFiles) {
    const html = await fs.readFile(file, 'utf8');
    for (const m of html.matchAll(/<script type="application\/json" id="quiz-data">([\s\S]*?)<\/script>/g)) {
      quizBlocks++;
      try {
        const data = JSON.parse(m[1].replace(/\\u003c/g, '<'));
        if (!data.questions || !data.questions.length) throw new Error('empty');
      } catch (e) {
        errors.push(path.relative(root, file) + ' → quiz JSON unparsable: ' + e.message);
      }
    }
  }

  // --- report ---------------------------------------------------------------
  console.log('Pages: ' + htmlFiles.length + ' | Links checked: ' + linksChecked
    + ' | Lessons: ' + lessonCount + ' (' + (lessonCount - fallback) + ' in italiano)'
    + ' | Quiz blocks: ' + quizBlocks);
  if (warnings.length) console.log('Warnings:\n  ' + warnings.join('\n  '));
  if (errors.length) {
    console.error('ERRORS (' + errors.length + '):\n  ' + errors.slice(0, 30).join('\n  '));
    if (errors.length > 30) console.error('  … and ' + (errors.length - 30) + ' more');
    process.exit(1);
  }
  console.log('verify: all checks passed');
}

main().catch((e) => { console.error(e); process.exit(1); });
