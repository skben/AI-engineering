/**
 * paths.js — the AI-engineer learning map: 13 role-based routes rendered
 * from the upstream learning-paths manifests (read-only source), localized
 * via src/data/paths-it overlays. Sits above phase 00 in the sidebar.
 */
'use strict';

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function chip(text) {
  return '<span class="path-chip">' + esc(text) + '</span>';
}

function lessonRow(l) {
  return '<li><a href="' + esc(l.url) + '">'
    + '<span class="path-lesson-num">' + esc(l.n) + '</span>'
    + '<span class="path-lesson-title">' + esc(l.title) + '</span>'
    + (l.minutes ? '<span class="path-lesson-min">' + esc(l.minutes + ' min') + '</span>' : '')
    + '</a></li>';
}

/**
 * @param {object} o {lang, t (t.paths: page labels), paths: [route]}
 */
function renderMain(o) {
  const L = o.t.paths;

  let h = '<div class="content paths-page">';
  h += '<h1>' + esc(L.title) + '</h1>';
  h += '<p class="motto">' + esc(L.intro) + '</p>';

  // quick jump
  h += '<nav class="path-jump" aria-label="' + esc(L.routes) + '">';
  for (const p of o.paths) {
    h += '<a href="#path-' + esc(p.id) + '">' + esc(p.title) + '</a>';
  }
  h += '</nav>';

  for (const p of o.paths) {
    const hours = p.minutes ? Math.round(p.minutes / 60) : null;
    h += '<section class="path-card" id="path-' + esc(p.id) + '">';
    h += '<header class="path-head">';
    h += '<h2>' + esc(p.title) + '</h2>';
    if (p.titleEn && p.titleEn !== p.title) h += '<p class="path-title-en">' + esc(p.titleEn) + '</p>';
    if (p.decisionPrompt) h += '<p class="path-decision">' + esc(p.decisionPrompt) + '</p>';
    h += '<div class="path-meta">'
      + chip(p.lessonCount + ' ' + L.lessons)
      + (hours ? chip('~' + hours + ' ' + L.hours) : '')
      + chip(p.stages.length > 1 ? p.stages.length + ' ' + L.stages : L.singleTrack)
      + '</div>';
    h += '</header>';

    if (p.summary) h += '<p class="path-summary">' + esc(p.summary) + '</p>';

    if (p.responsibilities && p.responsibilities.length) {
      h += '<h3>' + esc(L.whatRoleDoes) + '</h3><ul class="path-list">';
      for (const s of p.responsibilities) h += '<li>' + esc(s) + '</li>';
      h += '</ul>';
    }
    if (p.goodFitIf && p.goodFitIf.length) {
      h += '<h3>' + esc(L.goodFitIf) + '</h3><ul class="path-list">';
      for (const s of p.goodFitIf) h += '<li>' + esc(s) + '</li>';
      h += '</ul>';
    }
    if (p.prerequisites && p.prerequisites.length) {
      h += '<h3>' + esc(L.prerequisites) + '</h3><ul class="path-list path-prereq">';
      for (const s of p.prerequisites) h += '<li><strong>' + esc(s.title) + '</strong> — ' + esc(s.description) + '</li>';
      h += '</ul>';
    }
    if (p.portfolio) {
      h += '<div class="path-portfolio"><h3>' + esc(L.portfolio) + '</h3>'
        + '<p><strong>' + esc(p.portfolio.title) + '</strong> — ' + esc(p.portfolio.description) + '</p></div>';
    }

    if (p.stages.length > 1) {
      for (const st of p.stages) {
        h += '<h3 class="path-stage-title">' + esc(st.title) + '</h3>';
        if (st.outcome) h += '<p class="path-stage-outcome">' + esc(st.outcome) + '</p>';
        if (st.lessons.length) h += '<ol class="path-lessons">' + st.lessons.map(lessonRow).join('') + '</ol>';
        if (st.artifact) h += '<p class="path-artifact">' + esc(st.artifact) + '</p>';
      }
    } else if (p.lessons.length) {
      h += '<h3>' + esc(L.ordered) + '</h3>';
      h += '<ol class="path-lessons">' + p.lessons.map(lessonRow).join('') + '</ol>';
    }

    h += '</section>';
  }

  h += '</div>';
  return h;
}

module.exports = { renderMain };
