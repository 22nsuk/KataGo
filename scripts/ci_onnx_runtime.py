#!/usr/bin/env python3
"""Check the ONNX Runtime files that CI is about to build with against the lock.

.github/actions/onnx-prepare-ort restores a cache or downloads a release, and neither is trusted
until every file under the locked directories matches ci_onnx_runtime.lock.json. The check runs on
each build, so a cache hit gets the same scrutiny as a download. ONNX Runtime built from source
(OpenVINO, TensorRT) is pinned by commit instead and has no entry here. See docs/KG_CI.md.

--write regenerates one target's entry from a directory you have already checked by other means.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

LOCK = Path(__file__).with_name('ci_onnx_runtime.lock.json')


def tree_hashes(deps: Path, roots: list[str]) -> dict[str, str]:
    # Links are followed: what matters is the content a build would read through each name.
    found = {}
    for root in roots:
        for path in sorted((deps / root).rglob('*')):
            if not path.is_dir():
                found[path.relative_to(deps).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def problems(entry: dict, deps: Path, version: str) -> list[str]:
    if version != entry['version']:
        return [f"version {version} is not the locked {entry['version']}"]
    expected, found = entry['files'], tree_hashes(deps, entry['roots'])
    return ([f'missing: {name}' for name in sorted(expected.keys() - found.keys())]
            + [f'not in the lock: {name}' for name in sorted(found.keys() - expected.keys())]
            + [f'content differs: {name}' for name in sorted(expected.keys() & found.keys())
               if expected[name] != found[name]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', required=True, help='<runner OS>-<execution provider>, e.g. Linux-cpu')
    parser.add_argument('--version', required=True, help='ONNX Runtime version the workflow asked for')
    parser.add_argument('--deps', type=Path, default=Path('deps'))
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    entry = lock['targets'].get(args.target)
    if entry is None:
        print(f'::error::{args.target} has no entry in {LOCK.name}')
        return 1
    if args.write:
        entry['version'], entry['files'] = args.version, tree_hashes(args.deps, entry['roots'])
        LOCK.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8', newline='\n')
        return 0
    found = problems(entry, args.deps, args.version)
    for problem in found:
        print(f'::error::{args.target}: {problem}')
    if not found:
        print(f"{args.target}: all {len(entry['files'])} files match ONNX Runtime {args.version} in the lock")
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
