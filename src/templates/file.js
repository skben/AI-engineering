/**
 * file.js — viewer page for one file of a lesson (code/, outputs/, tests/):
 * breadcrumb, file header with download, rendered content, sibling files.
 */
'use strict';

var ICONS = require('./icons.js');

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

/**
 * @param {object} o {base, t, phase {title,url}, lesson {title,url},
 *   file {rel, size, rawUrl}, bodyHtml, articleLang, note, files [{rel,url,current}]}
 */
function renderMain(o) {
  var t = o.t;
  var f = o.file;
  var html = '<nav class="breadcrumb" aria-label="Breadcrumb">'
    + '<a href="' + o.base + '">' + esc(t.home || 'Home') + '</a><span class="sep">/</span>'
    + '<a href="' + o.phase.url + '">' + esc(o.phase.title) + '</a><span class="sep">/</span>'
    + '<a href="' + o.lesson.url + '">' + esc(o.lesson.title) + '</a><span class="sep">/</span>'
    + '<span class="here">' + esc(f.rel) + '</span></nav>\n';

  html += '<header class="lesson-header file-header">'
    + '<h1 class="lesson-title file-title">' + esc(f.rel) + '</h1>\n'
    + '<div class="lesson-meta">'
    + '<span class="meta-chip">' + ICONS.code() + esc(f.size) + '</span>'
    + '<a class="meta-chip file-action" href="' + f.rawUrl + '" download>' + esc(t.files.download) + '</a>'
    + '<a class="meta-chip file-action" href="' + o.lesson.url + '#' + t.files.anchor + '">'
    + ICONS.arrowLeft() + esc(t.files.back) + '</a>'
    + '</div></header>\n';

  if (o.note) html += '<p class="lesson-notice" role="note">' + esc(o.note) + '</p>\n';
  html += '<article class="content file-content"' + (o.articleLang ? ' lang="' + esc(o.articleLang) + '"' : '') + '>\n'
    + o.bodyHtml + '\n</article>\n';

  if (o.files && o.files.length > 1) {
    html += '<nav class="file-siblings" aria-label="' + esc(t.files.others) + '">'
      + '<h2>' + esc(t.files.others) + '</h2><ul>';
    for (var i = 0; i < o.files.length; i++) {
      var s = o.files[i];
      html += '<li>' + (s.current
        ? '<span aria-current="page">' + esc(s.rel) + '</span>'
        : '<a href="' + s.url + '">' + esc(s.rel) + '</a>') + '</li>';
    }
    html += '</ul></nav>\n';
  }
  return html;
}

module.exports = { renderMain: renderMain };
