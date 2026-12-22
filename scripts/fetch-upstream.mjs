#!/usr/bin/env node
/**
 * fetch-upstream.mjs — clone the English curriculum into ./upstream at the
 * commit the Italian translation was made against (config.UPSTREAM.commit).
 *
 *   node scripts/fetch-upstream.mjs            # pinned commit
 *   node scripts/fetch-upstream.mjs --latest   # current main (then run
 *                                              # `node scripts/check-it.mjs all`
 *                                              # to see what needs updating)
 *
 * Needs git. Re-running moves an existing checkout to the requested commit.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const { UPSTREAM } = createRequire(import.meta.url)(path.join(ROOT, 'config.js'));
const dir = path.join(ROOT, 'upstream');
const latest = process.argv.includes('--latest');
const git = (...args) => execFileSync('git', args, { cwd: dir, stdio: 'inherit' });

if (!fs.existsSync(path.join(dir, '.git'))) {
  fs.mkdirSync(dir, { recursive: true });
  git('init', '-q');
  git('remote', 'add', 'origin', UPSTREAM.repo);
}
if (latest) {
  git('fetch', '--depth', '1', 'origin', 'main');
} else {
  git('fetch', '--depth', '1', 'origin', UPSTREAM.commit);
}
git('checkout', '-q', '--force', 'FETCH_HEAD');
console.log('upstream ready at ' + dir + (latest ? ' (latest main)' : ' (' + UPSTREAM.commit.slice(0, 7) + ')'));
