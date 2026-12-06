// Development: when the qi-runtime repo is checked out next to this one (../runtime), use it in place of the copy npm
// installed from GitHub (package.json pins a commit for production builds), so runtime changes show up here at once.
// QI_RUNTIME_LOCAL=0 keeps npm's copy.

import { existsSync, lstatSync, rmSync, symlinkSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '../..');
const local = join(root, '..', 'runtime');
const target = join(root, 'node_modules', 'qi-runtime');
if (process.env.QI_RUNTIME_LOCAL !== '0' && existsSync(join(local, 'package.json'))) {
  if (!(existsSync(target) && lstatSync(target).isSymbolicLink())) {
    rmSync(target, { recursive: true, force: true });
    symlinkSync(relative(dirname(target), local), target, 'dir');
  }
  console.log('tools/runtime/link.mjs: using ../runtime for qi-runtime');
}
