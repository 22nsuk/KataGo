#!/usr/bin/env python3
"""Check that writetrainingdata's workers can open their first NPZ files at the same time.

libzip before 1.9.0 (Ubuntu 24.04 has 1.7.3) fills two statics in zip_open_from_source without a lock
(nih-at/libzip#289). A thread that comes in between the two sees a new file as read-only, and opening it fails with
"Read-only archive". writetrainingdata's workers save their last buffers together, so test_fox_sgf_filter failed
now and then. KataGo's ZipFile now opens one file at a time.

The window is a few instructions wide. A library preloaded here (LD_PRELOAD) replaces the libzip function that
zip_open_from_source calls between the two stores with one that does the same and, when called from there, sleeps
first, so a run without the lock fails every time. With the lock, libzip before 1.9.0 calls it from there once.
It needs Linux, a C compiler, libzip's header (libzip-dev) and an engine that loads libzip as a shared library.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from test_fox_sgf_filter import MOVE_COUNT, run_case, sgf

SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <zip.h>

static void note(const char* line) {
  const char* path = getenv("ZIP_OPEN_TEST_LOG");
  FILE* f = path != NULL ? fopen(path, "a") : NULL;
  if(f != NULL) {
    fprintf(f, "%s\n", line);
    fclose(f);
  }
}

__attribute__((constructor)) static void start(void) {
  char line[128];
  snprintf(line, sizeof(line), "libzip %s", zip_libzip_version());
  note(line);
}

static int calledFromOpen(void* caller) {
  Dl_info info;
  return dladdr(caller, &info) != 0 && info.dli_sname != NULL && strcmp(info.dli_sname, "zip_open_from_source") == 0;
}

/* libzip's own function, which zip_open_from_source calls between its two stores; other libzip functions also call
   it for the write commands, and those calls are left alone. */
zip_int64_t zip_source_make_command_bitmap(zip_source_cmd_t cmd0, ...) {
  zip_int64_t bitmap = ZIP_SOURCE_MAKE_COMMAND_BITMASK(cmd0);
  va_list ap;
  va_start(ap, cmd0);
  for(;;) {
    int cmd = va_arg(ap, int);
    if(cmd < 0)
      break;
    bitmap |= ZIP_SOURCE_MAKE_COMMAND_BITMASK(cmd);
  }
  va_end(ap);
  if(cmd0 == ZIP_SOURCE_BEGIN_WRITE && calledFromOpen(__builtin_return_address(0))) {
    const char* delay = getenv("ZIP_OPEN_TEST_DELAY_US");
    note("delayed");
    usleep(delay != NULL ? (useconds_t)atoi(delay) : 0);
  }
  return bitmap;
}
"""

WORKERS = 8
RECORDS = 16
DELAY_US = 200000


def shared_libzip(engine: Path) -> str:
    """The libzip the engine loads, or an error."""
    out = subprocess.run(['ldd', str(engine)], capture_output=True, text=True, check=True).stdout
    match = re.search(r'^\s*(libzip\.so\S*)\s+=>\s+(\S+)', out, re.M)
    if match is None:
        raise SystemExit(f'{engine} does not load libzip as a shared library, so nothing can be preloaded:\n{out}')
    return match[2]


def build_shim(root: Path) -> Path:
    compiler = shutil.which('cc') or shutil.which('gcc')
    if compiler is None:
        raise SystemExit('needs a C compiler (cc)')
    source, shim = root / 'shim.c', root / 'shim.so'
    source.write_text(SHIM, encoding='utf-8')
    proc = subprocess.run([compiler, '-O2', '-shared', '-fPIC', '-o', str(shim), str(source), '-lzip'],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f'cannot build the preloaded library (libzip-dev installed?):\n{proc.stderr}')
    return shim


def version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r'[0-9]+', text)[:3])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; must not exist')
    args = parser.parse_args()
    engine, model, root = args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    libzip = shared_libzip(engine)
    shim = build_shim(root)
    log = root / 'shim.log'
    # Only the engine runs after this, and it is the process the library is for.
    os.environ.update({'LD_PRELOAD': str(shim), 'ZIP_OPEN_TEST_LOG': str(log),
                       'ZIP_OPEN_TEST_DELAY_US': str(DELAY_US)})
    # Rows stay under the file size, so every worker saves its first and only file after the last record, together.
    observed = run_case(engine, model, root, 'first-saves-together', 'fox', [sgf('0', '6.5', 'Japanese')] * RECORDS,
                        {'Used': RECORDS}, MOVE_COUNT * RECORDS, workers=WORKERS, max_rows=MOVE_COUNT * RECORDS + 1)
    lines = log.read_text(encoding='utf-8').splitlines()
    loaded = [line for line in lines if line.startswith('libzip ')]
    assert len(loaded) == 1, lines
    delayed = lines.count('delayed')
    assert observed['npz_files'] >= 2, f'{observed["npz_files"]} worker saved a file; two must open one together'
    if version(loaded[0]) < (1, 9):
        # The first open fills the statics; with the lock no other open comes in before, so none calls it again.
        assert delayed == 1, f'{loaded[0]}: {delayed} delayed calls from zip_open_from_source, expected one'
    result = {'status': 'PASS', 'libzip': loaded[0], 'libzip_path': libzip, 'delayed_calls': delayed,
              'delay_us': DELAY_US, 'workers': WORKERS, 'case': observed}
    (root / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
