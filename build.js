/**
 * build.js — static site generator for the Italian edition. Zero npm
 * dependencies; plain Node.
 *
 *   node build.js [--base=/nome-repo/]
 *
 * Pipeline: strings → scan 542 lessons (English source + Italian overlay)
 * → assets (SVGs, Italian SVG variants) → render home/phase/paths/lesson
 * pages → search + tree JSON → figure runtime + Italian captions → 404 →
 * report. Anything not translated yet falls back to the English source.
 * The upstream repo (config.SRC_REPO) is read-only.
 */
'use strict';

const fs = require('fs');
const path = require('path');

const config = require('./config');
const md = require('./vendor/lesson-markdown');
const layout = require('./src/templates/layout');
const sidebarTpl = require('./src/templates/sidebar');
const lessonTpl = require('./src/templates/lesson');
const phaseTpl = require('./src/templates/phase');
const homeTpl = require('./src/templates/home');
const pathsTpl = require('./src/templates/paths');
const fileTpl = require('./src/templates/file');
const ICONS = require('./src/templates/icons');

const {
  SRC_REPO, DIST, LANG, IT_CONTENT, IT_QUIZ, IT_FIGURES, IT_FIG_CAPS, IT_PATHS,
  SITE, CDN, PHASE_IT, STAGE_IT,
} = config;

if (!fs.existsSync(path.join(SRC_REPO, 'phases'))) {
  console.error('Upstream curriculum not found at ' + SRC_REPO + '.\n'
    + 'Run `node scripts/fetch-upstream.mjs` first (or set SRC_REPO=/path/to/ai-engineering-from-scratch).');
  process.exit(1);
}

/** Cache-busting version stamped on every static asset URL (layout vurl +
 *  the CDN config below) so browsers re-fetch JS/CSS/JSON after a deploy
 *  instead of serving stale copies that predate a fix. */
const ASSET_VER = Date.now().toString(36);
layout.setAssetVer(ASSET_VER);

/* Lesson-source links point at the upstream curriculum repo — the phases/
 * tree lives there, not in this docs-site repo (SITE.github is the author's). */
const GITHUB_TREE = SITE.source.url + '/tree/main/';

/* ------------------------------------------------------------------ args */
let BASE = config.BASE;
for (const arg of process.argv.slice(2)) {
  const m = arg.match(/^--base=(.+)$/);
  if (m) BASE = m[1].replace(/\/?$/, '/');
}

/* Vendored KaTeX/Mermaid URLs follow --base (config.js builds them from '/'). */
for (const k of Object.keys(CDN)) {
  CDN[k] = BASE + CDN[k].slice(config.BASE.length) + '?v=' + ASSET_VER;
}

/* --------------------------------------------------------------- strings */
/** Italian UI strings, keyed by the English text. A key missing from
 *  src/data/ui-it.json renders in English and is reported by the build. */
const UI = JSON.parse(fs.readFileSync(path.join(__dirname, 'src', 'data', 'ui-it.json'), 'utf8')).strings || {};
const missingUi = new Set();

function L(key) {
  if (Object.prototype.hasOwnProperty.call(UI, key)) return UI[key];
  missingUi.add(key);
  return key;
}

/** The camelCase `t` object all templates consume. */
function makeT() {
  return {
    skipToContent: L('Skip to content'),
    openNavigation: L('Open navigation'),
    closeNavigation: L('Close navigation'),
    toggleTheme: L('Toggle theme'),
    githubRepo: L('GitHub repository'),
    search: L('Search'),
    searchShort: L('Search'),
    searchPlaceholder: L('Search lessons...'),
    searchEmpty: L('No results found'),
    searchNavigate: L('to navigate'),
    searchOpen: L('to open'),
    searchClose: L('to close'),
    closeSearch: L('Close search'),
    onThisPage: L('On this page'),
    learningMap: L('Learning Paths'),
    prev: L('← Previous'),
    next: L('Next →'),
    home: L('Home'),
    prerequisites: L('Prerequisites'),
    viewSource: L('View lesson source'),
    quizTitle: L('Quiz'),
    quizNoteEn: L('Quiz content is currently available in English only.'),
    lessonNoteEn: L('This lesson has not been translated yet: the original English text is shown below.'),
    pagerLabel: L('Lesson navigation'),
    phaseLabel: L('Phase'),
    lessons: L('Lessons'),
    allPhases: L('All Phases'),
    loading: L('Loading lesson...'),
    copied: L('Copied!'),
    footerText: 'AI Engineering',
    footerLicense: L('MIT License'),
    contentFrom: L('Content from'),
    derivedFrom: L('Italian edition based on'),
    paths: {
      title: L('AI Engineer Learning Map'),
      intro: L('Thirteen role-based routes through 542 lessons. Each is an ordered, testable path to a working portfolio — pick the role you are hiring for, or the one you want.'),
      routes: L('Routes'),
      lessons: L('lessons'),
      hours: L('hours'),
      stages: L('stages'),
      singleTrack: L('single track'),
      whatRoleDoes: L('What the role does'),
      goodFitIf: L('Good fit if'),
      prerequisites: L('Prerequisites'),
      portfolio: L('Portfolio proof'),
      ordered: L('Ordered lessons'),
    },
    files: {
      title: L('Lesson files'),
      anchor: 'file-della-lezione',
      intro: L('The code, outputs and tests of this lesson. Open a file to read it, or download it.'),
      groups: { code: L('Code'), outputs: L('Outputs'), tests: L('Tests') },
      download: L('Download'),
      back: L('Back to the lesson'),
      others: L('Other files in this lesson'),
      binary: L('Binary file: download it to use it.'),
      tooLarge: L('File too large to preview: download it.'),
      englishNote: L('Original file, in English.'),
    },
  };
}

/* ------------------------------------------------------------ scanning */
/** slug "14-agent-engineering" → "Agent Engineering" */
function slugToTitle(slug) {
  return slug
    .replace(/^\d+-/, '')
    .split('-')
    .map((w) => {
      const up = { ml: 'ML', ai: 'AI', nlp: 'NLP', llm: 'LLM', llms: 'LLMs', api: 'API' };
      return up[w.toLowerCase()] || (w.charAt(0).toUpperCase() + w.slice(1));
    })
    .join(' ');
}

function parseMeta(mdx) {
  const lines = mdx.split(/\r?\n/);
  const meta = {
    title: '',
    hook: '',
    type: '',
    languages: '',
    prerequisites: '',
    minutes: '',
    keywords: '',
  };
  let inCode = false;
  let titleSeen = false;
  const h3s = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^```/);
    if (fence) { inCode = !inCode; continue; }
    if (inCode) continue;

    if (!titleSeen) {
      const h1 = line.match(/^# (.+)/);
      if (h1) {
        const t = h1[1].trim();
        // Upstream NMT glitch guard: a title that is one short fragment
        // repeated (机器人机器人机器人…) is corruption — empty it so
        // titleFor() falls back to the English title.
        const squashed = t.replace(/\s+/g, '');
        if (/^(.{1,8}?)\1{4,}$/u.test(squashed)) meta.title = '';
        else meta.title = t;
        titleSeen = true;
        continue;
      }
    }
    if (!meta.hook && titleSeen && /^>\s/.test(line)) {
      meta.hook = line.replace(/^>\s?/, '').trim();
    }
    // Bold-label frontmatter: "**Type:** Learn". The colon sits INSIDE the
    // bold span, so the closing "**" must be consumed before the value —
    // matching "**Type:**" with a loose colon instead leaks "** " into every
    // meta chip. Accepts the "Language" singular variant some zh exports use;
    // a "--" value means "none" and hides the chip.
    const metaLine = line.match(/^\*\*(Type|Languages?|Prerequisites|Time):\*\*\s*(.+)$/);
    if (metaLine) {
      const key = metaLine[1].toLowerCase();
      const value = /^--+$/.test(metaLine[2].trim()) ? '' : metaLine[2].trim();
      if (key === 'type') meta.type = value;
      else if (key === 'languages' || key === 'language') meta.languages = value;
      else if (key === 'prerequisites') meta.prerequisites = value;
      else if (key === 'time') meta.minutes = value;
      continue;
    }
    const h3 = line.match(/^### (.+)/);
    if (h3) h3s.push(h3[1].trim());
  }
  meta.keywords = h3s.slice(0, 12).join(' ');
  return meta;
}

function scan() {
  const phasesDir = path.join(SRC_REPO, 'phases');
  const phaseSlugs = fs
    .readdirSync(phasesDir)
    .filter((d) => /^\d{2}-/.test(d))
    .sort();

  const phases = [];
  const lessons = [];
  const warnings = [];

  for (const phaseSlug of phaseSlugs) {
    const numLabel = phaseSlug.slice(0, 2);
    const phaseDir = path.join(phasesDir, phaseSlug);
    const lessonSlugs = fs
      .readdirSync(phaseDir)
      .filter((d) => /^\d{2}-/.test(d))
      .sort();

    const phase = {
      slug: phaseSlug,
      numLabel,
      title: (PHASE_IT[phaseSlug] && PHASE_IT[phaseSlug][0]) || slugToTitle(phaseSlug),
      hook: (PHASE_IT[phaseSlug] && PHASE_IT[phaseSlug][1]) || '',
      lessons: [],
    };

    for (const lessonSlug of lessonSlugs) {
      const enPath = path.join(phaseDir, lessonSlug, 'docs', 'en.md');
      const itPath = path.join(IT_CONTENT, 'phases', phaseSlug, lessonSlug, 'docs', 'it.md');
      const quizPath = path.join(phaseDir, lessonSlug, 'quiz.json');
      if (!fs.existsSync(enPath)) {
        warnings.push('missing en.md: ' + phaseSlug + '/' + lessonSlug);
        continue;
      }
      const enMd = fs.readFileSync(enPath, 'utf8');
      const hasIt = fs.existsSync(itPath);
      const itMd = hasIt ? fs.readFileSync(itPath, 'utf8') : null;
      if (!hasIt) warnings.push('missing it.md (English fallback): ' + phaseSlug + '/' + lessonSlug);

      let quiz = null;
      if (fs.existsSync(quizPath)) {
        try {
          const parsed = JSON.parse(fs.readFileSync(quizPath, 'utf8'));
          // Two upstream shapes: {questions: [...]} and a bare top-level array.
          const rawQuestions = Array.isArray(parsed) ? parsed : (parsed.questions || []);
          const questions = rawQuestions.filter(
            (q) => q && typeof q.question === 'string' && Array.isArray(q.options) && q.options.length >= 2,
          );
          if (questions.length) quiz = { questions };
        } catch (e) {
          warnings.push('bad quiz.json: ' + phaseSlug + '/' + lessonSlug);
        }
      }
      // Italian quiz (content/it-quiz, same schema); falls back to the
      // English quiz + a note when absent.
      const quizIt = itQuizQuestions(phaseSlug, lessonSlug);
      if (quiz && !quizIt) warnings.push('missing Italian quiz (English fallback): ' + phaseSlug + '/' + lessonSlug);

      const record = {
        phaseSlug,
        lessonSlug,
        numLabel: lessonSlug.slice(0, 2),
        meta: { en: parseMeta(enMd), it: hasIt ? parseMeta(itMd) : null },
        quiz,
        quizIt,
        enMd,
        itMd,
        hasIt,
        githubUrl: GITHUB_TREE + 'phases/' + phaseSlug + '/' + lessonSlug,
      };
      lessons.push(record);
      phase.lessons.push(record);
    }
    phases.push(phase);
  }

  // Phases without a curated Italian hook use the first blockquote of the
  // upstream README.md (English).
  for (const phase of phases) {
    if (phase.hook) continue;
    if (!PHASE_IT[phase.slug]) warnings.push('missing Italian phase title (config.PHASE_IT): ' + phase.slug);
    const readme = path.join(SRC_REPO, 'phases', phase.slug, 'README.md');
    if (fs.existsSync(readme)) {
      const head = fs.readFileSync(readme, 'utf8').split(/\r?\n/);
      for (const line of head) {
        if (/^>\s/.test(line)) { phase.hook = line.replace(/^>\s?/, '').trim(); break; }
      }
    }
  }

  // Global order + prev/next.
  lessons.forEach((lesson, i) => {
    lesson.order = i;
    lesson.prev = i > 0 ? lessons[i - 1] : null;
    lesson.next = i < lessons.length - 1 ? lessons[i + 1] : null;
  });

  return { phases, lessons, warnings };
}

/* --------------------------------------------------------- url helpers */
const lessonUrl = (phaseSlug, lessonSlug) => BASE + 'phases/' + phaseSlug + '/' + lessonSlug + '/';
const phaseUrl = (phaseSlug) => BASE + 'phases/' + phaseSlug + '/';

/** Italian meta when translated, else the English one. */
const metaFor = (record) => record.meta.it || record.meta.en;

/** Lesson title, falling back to English when the Italian H1 is empty. */
const titleFor = (record) => (record.meta.it && record.meta.it.title) || record.meta.en.title;

/* --------------------------------------------------- markdown pipeline */
function posixJoin(...parts) {
  const joined = path.posix.normalize(parts.join('/'));
  return joined.replace(/^\.\//, '');
}

/** Resolve one relative md target to (phase, lesson) inside the repo. */
function resolveLessonTarget(href) {
  const cleaned = href.split('#')[0].split('?')[0];
  if (!cleaned || !/\.md$/i.test(cleaned)) return null;
  if (!/docs\/(en|zh|it)\.md$/i.test(cleaned)) return null;
  const norm = path.posix.normalize(cleaned);
  const m = norm.match(/phases\/(\d{2}-[^/]+)\/(\d{2}-[^/]+)\/docs\/(?:en|zh|it)\.md$/);
  if (!m) return null;
  return { phaseSlug: m[1], lessonSlug: m[2] };
}

function preprocess(raw, record) {
  const docDir = 'phases/' + record.phaseSlug + '/' + record.lessonSlug + '/docs';

  let mdx = raw;

  // Strip the bold frontmatter lines — they render as meta chips instead.
  // Also catches the "**Language:**" singular variant found in zh exports,
  // which otherwise leaks into the article body as a stray bold line.
  mdx = mdx.replace(/^\*\*(Type|Languages?|Prerequisites|Time)\*?:.*$\n?/gm, '');

  // Rewrite markdown link/image targets.
  mdx = mdx.replace(/\]\(([^)\s]+)\)/g, (full, href) => {
    if (/^(https?:|mailto:|#)/i.test(href)) return full;
    const hashIdx = href.indexOf('#');
    const hash = hashIdx >= 0 ? href.slice(hashIdx) : '';
    const target = hashIdx >= 0 ? href.slice(0, hashIdx) : href;
    if (!target) return full;

    // Lesson-to-lesson docs links → site URL.
    const lessonTarget = resolveLessonTarget(target);
    if (lessonTarget) {
      return '](' + lessonUrl(lessonTarget.phaseSlug, lessonTarget.lessonSlug) + hash + ')';
    }

    // Everything else: resolve relative to docs/, then classify.
    let rel = target;
    if (/^\.\.\//.test(rel)) {
      rel = posixJoin(docDir, rel);
    } else if (/^\.\.\\/.test(rel)) {
      rel = posixJoin(docDir, rel.replace(/\\/g, '/'));
    } else {
      rel = posixJoin(docDir, rel);
    }
    rel = rel.replace(/^phases\/(\d{2}-[^/]+)\/(\d{2}-[^/]+)\/docs\/\.\.\//, 'phases/$1/$2/');

    // Lesson code/outputs/tests → local viewer page (or the files section).
    const fileMatch = rel.match(/^phases\/(\d{2}-[^/]+)\/(\d{2}-[^/]+)\/((?:code|outputs|tests)(?:\/.*)?)$/);
    if (fileMatch) {
      const [, fp, fl, frel] = fileMatch;
      const clean = frel.replace(/\/$/, '');
      const hit = lessonFiles(fp, fl).find((f) => f.rel === clean);
      if (hit) return '](' + fileViewUrl(fp, fl, hit.rel) + ')';
      if (lessonFiles(fp, fl).some((f) => f.rel.startsWith(clean + '/'))) {
        return '](' + lessonUrl(fp, fl) + '#' + FILES_ANCHOR + ')';
      }
    }

    // Lesson assets → copied static dir.
    const assetMatch = rel.match(/^(phases\/\d{2}-[^/]+\/\d{2}-[^/]+)\/(assets\/.+)$/);
    if (assetMatch) return '](' + BASE + 'static/' + assetMatch[1] + '/' + assetMatch[2] + ')';

    // Any other repo file/directory → GitHub.
    return '](' + GITHUB_TREE + rel.replace(/\/$/, '') + (target.endsWith('/') ? '/' : '') + ')';
  });

  return mdx;
}

function unescapeHtml(s) {
  return s
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"').replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&');
}

/** TOC extracted from the rendered body — ids match the page exactly. */
function extractToc(bodyHtml) {
  const toc = [];
  for (const m of bodyHtml.matchAll(/<h([23]) id="([^"]*)">([\s\S]*?)<\/h\1>/g)) {
    const level = Number(m[1]);
    const id = m[2];
    const text = unescapeHtml(m[3].replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim();
    if (!id || !text) continue;
    if (text.toLowerCase() === 'hints') continue;
    toc.push({ id, text, level });
  }
  return toc;
}

/** Plain searchable text from lesson markdown — prose, headings and code
 *  kept; markup syntax stripped. The caller caps its length. */
function plainBody(md) {
  let s = md.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, ''); // frontmatter
  s = s.replace(/```[^\n]*\n?/g, '\n'); // fence markers (code text kept)
  s = s.replace(/<[^>]+>/g, ' '); // inline / block html
  s = s.replace(/!\[([^\]]*)\]\(([^)]*)\)/g, '$1 $2'); // images → alt + src
  s = s.replace(/\[([^\]]*)\]\(([^)]*)\)/g, '$1 $2'); // links → text + href
  s = s.replace(/^#{1,6} /gm, ''); // heading hashes
  s = s.replace(/^>\s?/gm, ''); // blockquote markers
  s = s.replace(/^[-*]\s+/gm, ''); // list bullets
  s = s.replace(/\|/g, ' '); // table pipes
  s = s.replace(/[*`~]+/g, ''); // emphasis / inline-code marks (underscores kept — snake_case identifiers must stay searchable)
  return s.replace(/\s+/g, ' ').trim();
}

function renderMarkdown(record) {
  const raw = record.itMd || record.enMd;
  const mdx = preprocess(raw, record);
  const html = md.parseMd(mdx, {
    copyLabel: L('Copy'),
    figureNote: L('Interactive figure omitted in the static build'),
  });
  const needsMath = html.indexOf('data-math') >= 0;
  const needsMermaid = html.indexOf('mermaid-source') >= 0;
  const needsFigures = html.indexOf('class="lesson-figure"') >= 0;
  if (needsFigures) {
    for (const m of html.matchAll(/data-figure="([^"]+)"/g)) {
      // attribute may be "key {json cfg}" — the manifest indexes bare keys
      if (m[1]) figureKeys.add(m[1].trim().split(/\s+/)[0]);
    }
  }
  // Strip the first <h1> — the page header renders the title instead.
  const body = html.replace(/<h1 id="[^"]*">[\s\S]*?<\/h1>/, '');
  return { body, needsMath, needsMermaid, needsFigures, toc: extractToc(body) };
}

/* ------------------------------------------------------------- helpers */
function quizJsonFor(record) {
  const questions = record.quizIt || (record.quiz && record.quiz.questions);
  if (!questions) return null;
  return JSON.stringify({ questions }).replace(/</g, '\\u003c');
}

/** Italian quiz for a lesson, or null. Reads
 *  content/it-quiz/phases/<phase>/<lesson>/quiz.json (same validation as the
 *  upstream file). */
function itQuizQuestions(phaseSlug, lessonSlug) {
  const p = path.join(IT_QUIZ, 'phases', phaseSlug, lessonSlug, 'quiz.json');
  if (!fs.existsSync(p)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(p, 'utf8'));
    const raw = Array.isArray(parsed) ? parsed : parsed.questions || [];
    const questions = raw.filter(
      (q) => q && typeof q.question === 'string' && Array.isArray(q.options) && q.options.length >= 2,
    );
    return questions.length ? questions : null;
  } catch (e) {
    return null;
  }
}

/** Asset SVGs per lesson ('<phase>/<lesson>' -> ['name.svg', ...]); populated
 *  during the asset-copy step, consumed by diagramsHtmlFor. */
const lessonDiagrams = new Map();

/** Lesson SVGs that have an Italian variant generated from the
 *  content/it-figures overlay ('<phase>/<lesson>/<file>'). */
const itDiagrams = new Set();

/** Site typography as literal stacks for SVGs. SVGs shown via <img> are
 *  isolated documents — they cannot inherit page CSS — so the tokens.css
 *  stacks are inlined here (keep in sync with tokens.css). */
const SVG_FONT_BODY = "-apple-system, BlinkMacSystemFont, 'Segoe UI',"
  + " 'Helvetica Neue', Helvetica, Arial, sans-serif";
const SVG_FONT_CODE = "'SF Mono', 'JetBrains Mono', 'Fira Code', Consolas,"
  + " 'Liberation Mono', Menlo, Courier, monospace";

/** Rewrite every font-family in an SVG to the site's stacks — monospace
 *  families map to the code stack, everything else to the body stack. Keeps
 *  diagrams on the same typography as the page they embed in. */
function normalizeSvgFonts(svg) {
  const pick = (decl) => (/menlo|consolas|courier|mono/i.test(decl) ? SVG_FONT_CODE : SVG_FONT_BODY);
  return svg
    .replace(/font-family="([^"]*)"/g, (m, decl) => 'font-family="' + pick(decl) + '"')
    .replace(/font-family\s*:\s*([^;}]+)/g, (m, decl) => 'font-family: ' + pick(decl));
}

/** Escape a translation for SVG text content. Entities already present
 *  (the keys are raw SVG text, so they may contain &amp; etc.) are kept. */
function svgText(s) {
  return String(s)
    .replace(/&(?!(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);)/g, '&amp;')
    .replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** Translated SVG text for <stem>.svg, or null. Reads
 *  IT_FIGURES/phases/<phase>/<lesson>/<stem>.json — a flat
 *  { "exact text in the svg": "testo italiano" } map applied to text
 *  between tags. Empty values (not translated yet) keep the English. */
function itFigureSvg(phaseSlug, lessonSlug, file) {
  const stem = file.replace(/\.svg$/i, '');
  const overlay = path.join(IT_FIGURES, 'phases', phaseSlug, lessonSlug, stem + '.json');
  if (!fs.existsSync(overlay)) return null;
  let dict;
  try {
    dict = JSON.parse(fs.readFileSync(overlay, 'utf8'));
  } catch (e) {
    return null;
  }
  const svgPath = path.join(SRC_REPO, 'phases', phaseSlug, lessonSlug, 'assets', file);
  let svg;
  try {
    svg = fs.readFileSync(svgPath, 'utf8');
  } catch (e) {
    return null;
  }
  let changed = false;
  const out = svg.replace(/>([^<>]+)</g, (m, raw) => {
    const key = raw.trim();
    const val = Object.prototype.hasOwnProperty.call(dict, key) ? dict[key] : '';
    if (typeof val === 'string' && val && val !== key) {
      changed = true;
      return '>' + raw.replace(key, () => svgText(val)) + '<';
    }
    return m;
  });
  return changed ? out : null;
}

/** Gallery of the lesson's asset SVGs, appended to the article by convention
 *  (no lesson markdown references them; collected in the asset-copy step).
 *  Empty string when the lesson has none. */
function diagramsHtmlFor(record) {
  const files = lessonDiagrams.get(record.phaseSlug + '/' + record.lessonSlug);
  if (!files) return '';
  const dir = BASE + 'static/phases/' + record.phaseSlug + '/' + record.lessonSlug + '/assets/';
  const count = files.length + ' ' + (files.length === 1 ? L('figure') : L('figures'));
  let html = '<section class="lesson-diagrams">'
    + '<h2 class="lesson-diagrams-head"><span>' + L('Diagrams') + '</span>'
    + '<span class="lesson-diagrams-count">' + count + '</span></h2>'
    + '<div class="lesson-diagrams-body">';
  for (const f of files) {
    const stem = f.replace(/\.svg$/i, '');
    const it = itDiagrams.has(record.phaseSlug + '/' + record.lessonSlug + '/' + f);
    html += '<figure><img src="' + dir + stem + (it ? '.' + LANG + '.svg' : '.svg')
      + '" alt="' + L('Diagrams') + ': ' + stem + '" loading="lazy">'
      + '<figcaption>' + stem + '</figcaption></figure>';
  }
  return html + '</div></section>\n';
}

/* ----------------------------------------- lesson files (code/outputs/tests) */
function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
const LESSON_FILE_DIRS = ['code', 'outputs', 'tests'];
const FILES_ANCHOR = 'file-della-lezione';
const SKIP_LESSON_FILE = /(^|\/)(__pycache__|node_modules|\.venv|\.pytest_cache)(\/|$)|\.pyc$|(^|\/)(\.gitkeep|\.DS_Store)$/;
const PREVIEW_MAX = 400 * 1024;
const CODE_LANG = {
  py: 'python', ts: 'typescript', tsx: 'typescript', js: 'javascript', mjs: 'javascript', cjs: 'javascript',
  rs: 'rust', jl: 'julia', go: 'go', c: 'c', h: 'c', cpp: 'cpp', s: 'asm', sh: 'bash', java: 'java',
  json: 'json', jsonl: 'json', yml: 'yaml', yaml: 'yaml', toml: 'toml', html: 'html', css: 'css',
  sql: 'sql', cs: 'csharp', csproj: 'xml', plist: 'xml', xml: 'xml', lldb: 'lldb', txt: '',
};
const lessonFilesCache = new Map();

/** Files of a lesson's code/, outputs/ and tests/ folders, sorted:
 *  [{dir, rel, abs, size}] with rel like 'code/main.py'. */
function lessonFiles(phaseSlug, lessonSlug) {
  const key = phaseSlug + '/' + lessonSlug;
  if (lessonFilesCache.has(key)) return lessonFilesCache.get(key);
  const root = path.join(SRC_REPO, 'phases', phaseSlug, lessonSlug);
  const out = [];
  const walk = (abs, rel) => {
    for (const e of fs.readdirSync(abs, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const r = rel + '/' + e.name;
      if (SKIP_LESSON_FILE.test(r)) continue;
      if (e.isDirectory()) walk(path.join(abs, e.name), r);
      else if (e.isFile()) out.push({ rel: r, abs: path.join(abs, e.name), size: fs.statSync(path.join(abs, e.name)).size });
    }
  };
  for (const dir of LESSON_FILE_DIRS) {
    const abs = path.join(root, dir);
    if (!fs.existsSync(abs) || !fs.statSync(abs).isDirectory()) continue;
    const before = out.length;
    walk(abs, dir);
    for (let i = before; i < out.length; i++) out[i].dir = dir;
  }
  lessonFilesCache.set(key, out);
  return out;
}

function fileViewUrl(phaseSlug, lessonSlug, rel) {
  return lessonUrl(phaseSlug, lessonSlug) + 'file/' + rel + '.html';
}
function fileRawUrl(phaseSlug, lessonSlug, rel) {
  return BASE + 'static/phases/' + phaseSlug + '/' + lessonSlug + '/' + rel;
}
function formatSize(n) {
  if (n < 1024) return n + ' B';
  if (n < 1024 * 1024) return (n / 1024).toFixed(n < 10240 ? 1 : 0).replace('.', ',') + ' KB';
  return (n / 1048576).toFixed(1).replace('.', ',') + ' MB';
}
function isTextBuffer(buf) {
  const n = Math.min(buf.length, 8000);
  for (let i = 0; i < n; i++) if (buf[i] === 0) return false;
  return true;
}

/** "File della lezione" section appended to the article. */
function lessonFilesHtmlFor(record) {
  const files = lessonFiles(record.phaseSlug, record.lessonSlug);
  if (!files.length) return '';
  let html = '<section class="lesson-files">'
    + '<h2 id="' + FILES_ANCHOR + '">' + escapeHtml(T.files.title) + '</h2>'
    + '<p>' + escapeHtml(T.files.intro) + '</p>';
  for (const dir of LESSON_FILE_DIRS) {
    const group = files.filter((f) => f.dir === dir);
    if (!group.length) continue;
    html += '<h3 class="lesson-files-group">' + escapeHtml(T.files.groups[dir]) + ' <code>' + dir + '/</code></h3><ul class="file-list">';
    for (const f of group) {
      html += '<li><a class="file-name" href="' + fileViewUrl(record.phaseSlug, record.lessonSlug, f.rel) + '">'
        + (dir === 'outputs' ? ICONS.fileText(14) : ICONS.code(14)) + '<code>'
        + escapeHtml(f.rel.slice(dir.length + 1)) + '</code></a>'
        + '<span class="file-size">' + formatSize(f.size) + '</span>'
        + '<a class="file-dl" href="' + fileRawUrl(record.phaseSlug, record.lessonSlug, f.rel) + '" download>'
        + escapeHtml(T.files.download) + '</a></li>';
    }
    html += '</ul>';
  }
  return html + '</section>\n';
}

/** Turn inline `code/x.py` / `outputs/y.md` mentions in prose into links. */
function linkFileMentions(html, record) {
  const files = lessonFiles(record.phaseSlug, record.lessonSlug);
  if (!files.length) return html;
  const byRel = new Map(files.map((f) => [f.rel, f]));
  return html.split(/(<pre[\s\S]*?<\/pre>|<a\b[\s\S]*?<\/a>)/).map((part, i) => {
    if (i % 2) return part;
    return part.replace(/<code>((?:\.\/)?(?:code|outputs|tests)\/[^<\s]*)<\/code>/g, (m, p) => {
      const rel = p.replace(/^\.\//, '').replace(/\/$/, '');
      const icon = rel.startsWith('outputs') ? ICONS.fileText(14) : ICONS.code(14);
      if (byRel.has(rel)) {
        return '<a class="file-ref" href="' + fileViewUrl(record.phaseSlug, record.lessonSlug, rel) + '">'
          + icon + m + '<span class="file-ref-open">' + escapeHtml(L('Open')) + ' →</span></a>';
      }
      if (files.some((f) => f.rel.startsWith(rel + '/'))) {
        return '<a class="file-ref" href="#' + FILES_ANCHOR + '">' + icon + m + '</a>';
      }
      return m;
    });
  }).join('');
}

/** Copy a lesson's files to static/ and write one viewer page per file. */
function writeLessonFilePages(record, phase, title) {
  const files = lessonFiles(record.phaseSlug, record.lessonSlug);
  let n = 0;
  for (const f of files) {
    const dest = path.join(DIST, 'static', 'phases', record.phaseSlug, record.lessonSlug, f.rel);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(f.abs, dest);

    const ext = (f.rel.match(/\.([^./]+)$/) || [])[1] || '';
    let bodyHtml; let note = ''; let articleLang = '';
    let needsMath = false; let needsMermaid = false;
    const buf = fs.readFileSync(f.abs);
    if (!isTextBuffer(buf)) {
      bodyHtml = '<p>' + escapeHtml(T.files.binary) + '</p>';
    } else if (f.size > PREVIEW_MAX) {
      bodyHtml = '<p>' + escapeHtml(T.files.tooLarge) + '</p>';
    } else if (ext.toLowerCase() === 'md') {
      bodyHtml = md.parseMd(buf.toString('utf8'), { copyLabel: L('Copy'), figureNote: L('Interactive figure omitted in the static build') });
      needsMath = bodyHtml.indexOf('data-math') >= 0;
      needsMermaid = bodyHtml.indexOf('mermaid-source') >= 0;
      note = T.files.englishNote;
      articleLang = 'en';
    } else {
      const lang = ext.toLowerCase() in CODE_LANG ? CODE_LANG[ext.toLowerCase()] : ext.toLowerCase();
      bodyHtml = md.renderCodeBlock(buf.toString('utf8').replace(/\n$/, ''), lang, L('Copy'));
    }

    writePage(path.join('phases', record.phaseSlug, record.lessonSlug, 'file', f.rel + '.html'), {
      title: f.rel + ' — ' + title + ' — ' + SITE.name,
      description: title + ': ' + f.rel,
      urlPath: fileViewUrl(record.phaseSlug, record.lessonSlug, f.rel),
      sidebarHtml: sidebarHtmlFor(record.phaseSlug, null, record.lessonSlug),
      mainHtml: fileTpl.renderMain({
        base: BASE,
        t: T,
        phase: { title: phase.title, url: phaseUrl(record.phaseSlug) },
        lesson: { title, url: lessonUrl(record.phaseSlug, record.lessonSlug) },
        file: { rel: f.rel, size: formatSize(f.size), rawUrl: fileRawUrl(record.phaseSlug, record.lessonSlug, f.rel) },
        bodyHtml,
        note,
        articleLang,
        files: files.map((s) => ({ rel: s.rel, url: fileViewUrl(record.phaseSlug, record.lessonSlug, s.rel), current: s === f })),
      }),
      needsMath,
      needsMermaid,
    });
    n++;
  }
  return n;
}

function sidebarHtmlFor(currentPhaseSlug, currentLessons, currentLessonSlug, currentSpecial) {
  const phases = phasesScan.phases.map((phase) => ({
    slug: phase.slug,
    numLabel: phase.numLabel,
    title: phase.title,
    count: phase.lessons.length,
  }));
  const current = phasesScan.phases.find((p) => p.slug === currentPhaseSlug);
  return sidebarTpl.render({
    phases,
    lang: LANG,
    base: BASE,
    currentPhaseSlug,
    currentSpecial: currentSpecial || null,
    pathsCount: learningPaths.length,
    currentLessons: current
      ? current.lessons.map((l) => ({
          n: l.numLabel,
          t: titleFor(l),
          u: lessonUrl(l.phaseSlug, l.lessonSlug),
          current: l.lessonSlug === currentLessonSlug,
        }))
      : [],
    t: {
      openNavigation: L('Open navigation'),
      closeNavigation: L('Close navigation'),
      lessons: L('Lessons'),
      learningMap: L('Learning Paths'),
    },
  });
}

function write(file, content) {
  const full = path.join(DIST, file);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, content);
}

function copyDir(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dest, entry.name);
    if (entry.isDirectory()) copyDir(s, d);
    else fs.copyFileSync(s, d);
  }
}

/* ---------------------------------------------------------------- data */
let phasesScan = null;
const figureKeys = new Set();

/* ------------------------------------------------------- learning paths */
let learningPaths = [];

/** Load role-based routes from the (read-only) source repo manifests and
 *  resolve every referenced lesson against our scanned records. */
function loadLearningPaths(lessons) {
  const dir = path.join(SRC_REPO, 'learning-paths');
  if (!fs.existsSync(dir)) return [];
  const byPath = new Map();
  for (const record of lessons) byPath.set(record.phaseSlug + '/' + record.lessonSlug, record);
  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.json'));
  const routes = [];
  for (const f of files) {
    let m;
    try {
      m = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
    } catch (e) {
      console.log('Learning path skipped (bad JSON): ' + f);
      continue;
    }
    const flat = (m.lessons || [])
      .map((l) => {
        const parts = String(l.path || '').split('/').filter(Boolean);
        const rec = byPath.get(parts[1] + '/' + parts[2]);
        return rec ? { rec, minutes: l.minutes || 0 } : null;
      })
      .filter(Boolean);
    const stages = (m.stages || [])
      .filter((s) => Array.isArray(s.lessonPaths) && s.lessonPaths.length)
      .map((s) => ({
        id: s.id || '',
        titleEn: s.title || s.id || '',
        outcome: s.outcome || '',
        artifact: s.artifact || '',
        recs: s.lessonPaths
          .map((p) => {
            const parts = String(p).split('/').filter(Boolean);
            const rec = byPath.get(parts[1] + '/' + parts[2]);
            // Same shape as flat rows: row() reads r.rec/r.minutes.
            return rec ? { rec, minutes: 0 } : null;
          })
          .filter(Boolean),
      }));
    routes.push({ m, flat, stages });
  }
  return routes;
}

/** View model of every route, with the Italian overlay from
 *  src/data/paths-it/<id>.json applied field by field (English fallback). */
function localizedPaths() {
  return learningPaths.map(({ m, flat, stages }) => {
    let it = null;
    try { it = JSON.parse(fs.readFileSync(path.join(IT_PATHS, m.id + '.json'), 'utf8')); } catch (_) { it = null; }
    const itStage = (id) => (it && Array.isArray(it.stages) ? it.stages.find((s) => s && s.id === id) : null);
    const pick = (enVal, itVal) => (itVal ? itVal : enVal);
    const row = (r) => ({
      n: r.rec.numLabel,
      title: titleFor(r.rec),
      url: lessonUrl(r.rec.phaseSlug, r.rec.lessonSlug),
      minutes: r.minutes,
    });
    return {
      id: m.id,
      title: pick(m.title, it && it.title),
      titleEn: it && it.title ? m.title : '',
      summary: pick(m.summary, it && it.summary),
      decisionPrompt: pick(m.decisionPrompt, it && it.decisionPrompt),
      minutes: m.estimatedMinutes || 0,
      lessonCount: flat.length,
      prerequisites: (m.prerequisites || []).map((p, i) => ({
        title: pick(p.title, it && it.prerequisites && it.prerequisites[i] && it.prerequisites[i].title),
        description: pick(p.description, it && it.prerequisites && it.prerequisites[i] && it.prerequisites[i].description),
      })),
      responsibilities: (m.responsibilities || []).map((s, i) => pick(s, it && it.responsibilities && it.responsibilities[i])),
      goodFitIf: (m.goodFitIf || []).map((s, i) => pick(s, it && it.goodFitIf && it.goodFitIf[i])),
      portfolio: m.portfolioProof
        ? {
            title: pick(m.portfolioProof.title, it && it.portfolio && it.portfolio.title),
            description: pick(m.portfolioProof.description, it && it.portfolio && it.portfolio.description),
          }
        : null,
      stages: stages.map((st) => {
        const zs = itStage(st.id);
        return {
          id: st.id,
          title: (zs && zs.title) || STAGE_IT[st.id] || st.titleEn,
          outcome: pick(st.outcome, zs && zs.outcome),
          artifact: pick(st.artifact, zs && zs.artifact),
          lessons: st.recs.map(row),
        };
      }),
      lessons: flat.map(row),
    };
  });
}

/** Write one page through the shared layout. */
function writePage(file, o) {
  write(file, layout.render(Object.assign({
    lang: LANG,
    base: BASE,
    t: T,
    site: SITE,
    cdn: CDN,
    tocHtml: '',
    pageData: clientData(),
    needsMath: false,
    needsMermaid: false,
  }, o)));
}

/* ---------------------------------------------------------------- main */
let T = null;

function main() {
  const t0 = Date.now();
  T = makeT();
  phasesScan = scan();

  const { phases, lessons, warnings } = phasesScan;
  const quizCount = lessons.filter((l) => l.quiz).length;
  learningPaths = loadLearningPaths(lessons);
  const itCount = lessons.filter((l) => l.hasIt).length;
  const itQuizCount = lessons.filter((l) => l.quizIt).length;
  console.log(
    'Scanned ' + phases.length + ' phases, ' + lessons.length + ' lessons ('
      + itCount + ' tradotte, ' + quizCount + ' with quiz, ' + itQuizCount + ' quiz tradotti)',
  );

  // 1. clean dist
  fs.rmSync(DIST, { recursive: true, force: true });
  fs.mkdirSync(DIST, { recursive: true });

  // 2. static assets: css concat, js, favicon
  const cssDir = path.join(__dirname, 'src', 'css');
  const css = ['tokens.css', 'base.css', 'layout.css', 'content.css', 'components.css', 'lesson-diagrams.css']
    .map((f) => fs.readFileSync(path.join(cssDir, f), 'utf8'))
    .join('\n');
  write('assets/site/site.css', css);
  for (const f of ['theme.js', 'app.js', 'search.js', 'quiz.js', 'enhance.js']) {
    fs.copyFileSync(path.join(__dirname, 'src', 'js', f), path.join(DIST, 'assets', 'site', f));
  }
  fs.copyFileSync(
    path.join(__dirname, 'src', 'assets', 'favicon.svg'),
    path.join(DIST, 'assets', 'site', 'favicon.svg'),
  );

  // 2b. vendored KaTeX — math must render without any CDN access.
  copyDir(path.join(__dirname, 'vendor', 'katex'), path.join(DIST, 'assets', 'katex'));

  // 2c. vendored mermaid ESM — diagram rendering must also survive offline.
  if (fs.existsSync(path.join(__dirname, 'vendor', 'mermaid'))) {
    copyDir(path.join(__dirname, 'vendor', 'mermaid'), path.join(DIST, 'assets', 'mermaid'));
  }

  // 3. lesson images. Upstream keeps assets/*.svg unreferenced by any lesson
  // markdown (its own lesson.html never embeds them either), so SVGs are
  // additionally surfaced by convention: collect them here, and the lesson
  // renderer appends a gallery to the article.
  const phasesRoot = path.join(SRC_REPO, 'phases');
  let assetDirs = 0;
  for (const phase of phases) {
    for (const lesson of phase.lessons) {
      const assetsDir = path.join(phasesRoot, phase.slug, lesson.lessonSlug, 'assets');
      if (!fs.existsSync(assetsDir)) continue;
      copyDir(assetsDir, path.join(DIST, 'static', 'phases', phase.slug, lesson.lessonSlug, 'assets'));
      assetDirs++;
      const svgs = fs.readdirSync(assetsDir).filter((f) => f.toLowerCase().endsWith('.svg')).sort();
      if (svgs.length) lessonDiagrams.set(phase.slug + '/' + lesson.lessonSlug, svgs);
      // SVGs are rewritten onto the site typography; Italian variants from the
      // it-figures overlay are written next to the English copy.
      for (const f of svgs) {
        const svgPath = path.join(assetsDir, f);
        const rel = 'static/phases/' + phase.slug + '/' + lesson.lessonSlug + '/assets/';
        const itSvg = itFigureSvg(phase.slug, lesson.lessonSlug, f);
        if (itSvg) {
          write(rel + f.replace(/\.svg$/i, '.' + LANG + '.svg'), normalizeSvgFonts(itSvg));
          itDiagrams.add(phase.slug + '/' + lesson.lessonSlug + '/' + f);
        }
        write(rel + f, normalizeSvgFonts(fs.readFileSync(svgPath, 'utf8')));
      }
    }
  }

  // 3b. Italian captions for interactive figures (see writeFigureCaps).
  const figureCaps = writeFigureCaps();

  // 4. render pages
  let pages = 0;
  let filePages = 0;

  // home (site root)
  const startLesson = lessons[0];
  writePage('index.html', {
    title: SITE.name + ' — ' + SITE.description,
    description: SITE.description,
    urlPath: BASE,
    sidebarHtml: sidebarHtmlFor(null, null, null),
    mainHtml: homeTpl.renderMain({
      lang: LANG,
      base: BASE,
      t: T,
      site: SITE,
      hero: {
        kicker: L('Free and open source curriculum'),
        title: SITE.name,
        sub: SITE.description,
        ctaStart: L('Start the Course'),
        ctaBrowse: L('Browse all phases'),
        startUrl: lessonUrl(startLesson.phaseSlug, startLesson.lessonSlug),
        browseUrl: BASE + '#phases',
      },
      stats: [
        { num: String(phases.length), label: L('Phases') },
        { num: String(lessons.length), label: L('Lessons') },
        { num: String(quizCount), label: L('Interactive Quizzes') },
        { num: '4', label: L('Code Languages') },
      ],
      phases: phases.map((phase) => ({
        numLabel: phase.numLabel,
        title: phase.title,
        count: phase.lessons.length,
        url: phaseUrl(phase.slug),
      })),
      how: {
        title: L('How this works'),
        steps: [
          L('Pick a phase below — lessons build on each other within a phase.'),
          L('Every lesson explains the concept, builds it from raw math or code, then runs the same operation through the production library.'),
          L('Take the quiz at the end of each lesson to check your understanding.'),
        ],
      },
    }),
  });
  pages++;

  // phase landings
  for (const phase of phases) {
    writePage(path.join('phases', phase.slug, 'index.html'), {
      title: phase.title + ' — ' + SITE.name,
      description: phase.hook || SITE.description,
      urlPath: phaseUrl(phase.slug),
      sidebarHtml: sidebarHtmlFor(phase.slug, phase.lessons, null),
      mainHtml: phaseTpl.renderMain({
        lang: LANG,
        base: BASE,
        t: T,
        phase: {
          numLabel: phase.numLabel,
          title: phase.title,
          hook: phase.hook,
          url: phaseUrl(phase.slug),
        },
        lessons: phase.lessons.map((l) => ({
          n: l.numLabel,
          title: titleFor(l),
          url: lessonUrl(l.phaseSlug, l.lessonSlug),
          type: l.meta.en.type,
          minutes: l.meta.en.minutes,
          hasQuiz: !!l.quiz,
        })),
      }),
    });
    pages++;
  }

  // learning paths (the AI-engineer learning map, above phase 00 in the nav)
  writePage(path.join('learning-paths', 'index.html'), {
    title: T.paths.title + ' — ' + SITE.name,
    description: L('Thirteen role-based routes through the curriculum — pick a role, follow the ordered lessons, build the portfolio.'),
    urlPath: BASE + 'learning-paths/',
    sidebarHtml: sidebarHtmlFor(null, null, null, 'paths'),
    mainHtml: pathsTpl.renderMain({ lang: LANG, t: T, paths: localizedPaths() }),
  });
  pages++;

  // lessons
  for (const record of lessons) {
    const meta = metaFor(record);
    const title = titleFor(record);
    const rendered = renderMarkdown(record);
    const phase = phases.find((p) => p.slug === record.phaseSlug);

    const mainHtml = lessonTpl.renderMain({
      lang: LANG,
      base: BASE,
      t: T,
      lesson: {
        title,
        type: meta.type,
        languages: meta.languages,
        minutes: meta.minutes,
        prerequisites: meta.prerequisites,
        hook: meta.hook,
      },
      phase: { title: phase.title, url: phaseUrl(record.phaseSlug) },
      mdHtml: linkFileMentions(rendered.body, record) + diagramsHtmlFor(record) + lessonFilesHtmlFor(record),
      toc: lessonFiles(record.phaseSlug, record.lessonSlug).length
        ? rendered.toc.concat([{ id: FILES_ANCHOR, text: T.files.title, level: 2 }])
        : rendered.toc,
      prev: record.prev
        ? { title: titleFor(record.prev), url: lessonUrl(record.prev.phaseSlug, record.prev.lessonSlug) }
        : null,
      next: record.next
        ? { title: titleFor(record.next), url: lessonUrl(record.next.phaseSlug, record.next.lessonSlug) }
        : null,
      quizJson: quizJsonFor(record),
      githubUrl: record.githubUrl,
      quizNote: record.quiz && !record.quizIt ? T.quizNoteEn : '',
      notice: record.hasIt ? '' : T.lessonNoteEn,
      articleLang: record.hasIt ? '' : 'en',
    });

    writePage(path.join('phases', record.phaseSlug, record.lessonSlug, 'index.html'), {
      title: title + ' — ' + SITE.name,
      description: meta.hook || SITE.description,
      urlPath: lessonUrl(record.phaseSlug, record.lessonSlug),
      sidebarHtml: sidebarHtmlFor(record.phaseSlug, null, record.lessonSlug),
      mainHtml,
      tocHtml: lessonTpl.renderToc(lessonFiles(record.phaseSlug, record.lessonSlug).length
        ? rendered.toc.concat([{ id: FILES_ANCHOR, text: T.files.title, level: 2 }])
        : rendered.toc),
      needsMath: rendered.needsMath,
      needsMermaid: rendered.needsMermaid,
      needsFigures: rendered.needsFigures,
      figureCaps: rendered.needsFigures && figureCaps,
    });
    pages++;
    filePages += writeLessonFilePages(record, phase, title);
  }
  console.log('Lesson files: ' + filePages + ' viewer pages (code/, outputs/, tests/)');

  // 5. search + tree JSON
  const search = [];
  for (const phase of phases) {
    search.push({
      u: phaseUrl(phase.slug),
      t: phase.title,
      s: phase.hook || '',
      k: '',
      p: L('Phase'),
      y: '',
    });
  }
  for (const record of lessons) {
    const meta = metaFor(record);
    search.push({
      u: lessonUrl(record.phaseSlug, record.lessonSlug),
      t: titleFor(record),
      s: (meta.hook || '').slice(0, 140),
      // English title kept searchable: readers often know the English term.
      k: meta.keywords + (record.hasIt ? ' ' + record.meta.en.title : ''),
      p: phases.find((p) => p.slug === record.phaseSlug).title,
      y: meta.type,
      b: plainBody(record.itMd || record.enMd).slice(0, 20000),
    });
  }
  write(path.join('assets', 'search', LANG + '.json'), JSON.stringify(search));

  const tree = {};
  for (const phase of phases) {
    tree[phase.slug] = phase.lessons.map((l) => ({
      n: l.numLabel,
      t: titleFor(l),
      u: lessonUrl(l.phaseSlug, l.lessonSlug),
    }));
  }
  write(path.join('assets', 'tree', LANG + '.json'), JSON.stringify(tree));

  // 6. figure runtime: providers + lazy-load manifest (absolute URLs so the
  //    runtime's relative injection works from any page depth)
  const figDir = path.join(__dirname, 'vendor', 'figures');
  if (figureKeys.size) {
    fs.mkdirSync(path.join(DIST, 'assets', 'figures'), { recursive: true });
    const runtimeSrc = fs.readFileSync(path.join(figDir, 'lesson-figures.js'), 'utf8');
    fs.copyFileSync(path.join(figDir, 'lesson-figures.js'), path.join(DIST, 'assets', 'figures', 'lesson-figures.js'));
    const providerFiles = fs.readdirSync(figDir).filter((f) => /^figures-.*\.js$/.test(f)).sort();
    const providerSources = providerFiles.map((f) => ({
      file: f,
      src: fs.readFileSync(path.join(figDir, f), 'utf8'),
    }));
    const hash = (s) => {
      let h = 0;
      for (let i = 0; i < s.length; i++) h = ((h * 31) + s.charCodeAt(i)) >>> 0;
      return h.toString(36);
    };
    const versions = {};
    const providerUrls = [];
    for (const p of providerSources) {
      const url = BASE + 'assets/figures/' + p.file;
      versions[url] = hash(p.src);
      providerUrls.push(url);
      fs.copyFileSync(path.join(figDir, p.file), path.join(DIST, 'assets', 'figures', p.file));
    }
    const providersByFigure = {};
    const unresolved = [];
    for (const key of [...figureKeys].sort()) {
      const quoted = new RegExp("['\"]" + key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + "['\"]");
      const providers = providerSources.filter((p) => quoted.test(p.src)).map((p) => BASE + 'assets/figures/' + p.file);
      if (providers.length) providersByFigure[key] = providers;
      else if (!quoted.test(runtimeSrc)) unresolved.push(key);
    }
    if (unresolved.length) {
      console.log('Figure keys with no provider (placeholder card kept): ' + unresolved.slice(0, 8).join(', ')
        + (unresolved.length > 8 ? ' …' : ''));
    }
    const manifest = '// Auto-generated by build.js from figure fences and provider registrations.\n'
      + '// Provider order is significant: later registrations override earlier ones.\n'
      + 'window.AIFS_FIGURE_PROVIDER_ORDER=' + JSON.stringify(providerUrls) + ';\n'
      + 'window.AIFS_FIGURE_PROVIDER_VERSIONS=' + JSON.stringify(versions) + ';\n'
      + 'window.AIFS_FIGURE_PROVIDERS=' + JSON.stringify(providersByFigure) + ';\n';
    write(path.join('assets', 'figures', 'figure-manifest.js'), manifest);
    console.log('Figures: ' + figureKeys.size + ' keys, ' + providerFiles.length + ' providers, '
      + Object.keys(providersByFigure).length + ' resolved');
  }

  // 7. 404 (the home page is the site root)
  write('404.html', notFoundHtml());

  // 8. report
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log('Rendered ' + pages + ' pages, ' + assetDirs + ' lesson asset dirs, '
    + itDiagrams.size + ' Italian SVG variants');
  if (missingUi.size) console.log('UI strings without Italian text (src/data/ui-it.json): ' + [...missingUi].join(' | '));
  if (warnings.length) {
    console.log('Warnings (' + warnings.length + '):');
    warnings.slice(0, 10).forEach((w) => console.log('  - ' + w));
    if (warnings.length > 10) console.log('  … and ' + (warnings.length - 10) + ' more');
  }
  console.log('Build complete in ' + elapsed + 's → ' + DIST);
}

/** Merge scripts/fig-caps/it/*.json into assets/figures/figure-caps.it.js
 *  (window.AIFS_FIG_CAPS: figure key → Italian long caption), which
 *  lesson-figures.js swaps in after a figure mounts. Returns whether any
 *  caption was written. */
function writeFigureCaps() {
  if (!fs.existsSync(IT_FIG_CAPS)) return false;
  const caps = {};
  for (const f of fs.readdirSync(IT_FIG_CAPS).filter((x) => x.endsWith('.json')).sort()) {
    try {
      const d = JSON.parse(fs.readFileSync(path.join(IT_FIG_CAPS, f), 'utf8'));
      for (const [k, v] of Object.entries(d)) if (typeof v === 'string' && v) caps[k] = v;
    } catch (e) {
      console.log('Figure captions skipped (bad JSON): ' + f);
    }
  }
  if (!Object.keys(caps).length) return false;
  write(path.join('assets', 'figures', 'figure-caps.' + LANG + '.js'),
    '// Auto-generated by build.js from scripts/fig-caps/' + LANG + '/*.json\n'
    + 'window.AIFS_FIG_CAPS=' + JSON.stringify(caps).replace(/</g, '\\u003c') + ';\n');
  return true;
}

/** Client-side string subset for app/search/quiz/enhance. */
function clientData() {
  return {
    t: {
      copied: T.copied,
      loading: T.loading,
      searchEmpty: T.searchEmpty,
      searchLoading: L('Loading search index…'),
      searchNavigate: T.searchNavigate,
      searchOpen: T.searchOpen,
      searchClose: T.searchClose,
      quiz: {
        stages: {
          pre: L('Pre-Lesson Check'),
          check: L('Mid-Lesson Check'),
          post: L('Post-Lesson Quiz'),
        },
        score: L('Score'),
        retry: L('Retry this check'),
        perfect: L('Perfect score!'),
        great: L('Great work!'),
        keep: L('Keep studying!'),
      },
    },
  };
}

function notFoundHtml() {
  const boot = '(function(){try{var s=localStorage.getItem("ae-theme");'
    + 'var d=s?s==="dark":!!(window.matchMedia&&matchMedia("(prefers-color-scheme: dark)").matches);'
    + 'if(d)document.documentElement.setAttribute("data-ds-dark-theme","");'
    + 'document.documentElement.style.colorScheme=d?"dark":"light";}catch(e){}})();';
  return '<!DOCTYPE html>\n<html lang="' + LANG + '">\n<head>\n'
    + '<meta charset="utf-8">\n'
    + '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    + '<title>404 — ' + SITE.name + '</title>\n'
    + '<link rel="icon" type="image/svg+xml" href="' + BASE + 'assets/site/favicon.svg">\n'
    + '<script>' + boot + '</scr' + 'ipt>\n'
    + '<link rel="stylesheet" href="' + BASE + 'assets/site/site.css">\n'
    + '<script defer src="' + BASE + 'assets/site/theme.js"></scr' + 'ipt>\n'
    + '</head>\n<body>\n'
    + '<div class="center-page"><div class="center-box">'
    + '<div class="code-404">404</div>'
    + '<h1>' + L('Page not found') + '</h1>'
    + '<p>' + L('The page you requested does not exist.') + '</p>'
    + '<div class="lang-choice">'
    + '<a class="btn btn-primary" href="' + BASE + '">' + L('Back to Home') + '</a>'
    + '</div>'
    + '</div></div>\n</body>\n</html>\n';
}

main();
