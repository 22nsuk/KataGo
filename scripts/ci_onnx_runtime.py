#!/usr/bin/env python3
"""Check the ONNX Runtime files that CI is about to build with against the lock.

.github/actions/onnx-prepare-ort restores a cache or downloads a release, and neither is trusted
until it matches ci_onnx_runtime.lock.json. --archive checks a download before it is extracted.
Without it, every file under the locked directories is checked, on each build, so a cache hit gets
the same scrutiny as a download. ONNX Runtime built from source (OpenVINO, TensorRT) is pinned by
commit instead and has no entry here. See docs/KG_CI.md.

--write regenerates one target's entry from a directory you have already checked by other means.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

LOCK = Path(__file__).with_name('ci_onnx_runtime.lock.json')


def sha256(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def tree_hashes(deps: Path, roots: list[str]) -> tuple[dict[str, str], list[str]]:
    """The hash of each file, and what a build could read through that the hashes would not show."""
    deps = deps.resolve()
    found, bad, links = {}, [], []

    def add_directory(path: Path) -> None:
        name = path.relative_to(deps).as_posix()
        # A link or a Windows junction resolves elsewhere. The walk does not enter one, but a compiler does.
        if path.resolve() != path:
            bad.append(f'directory link: {name}')
        elif not any(path.iterdir()):
            bad.append(f'empty directory: {name}')  # CMake prefers include/onnxruntime if it merely exists

    for root in roots:
        if not (deps / root).is_dir():
            bad.append(f'missing directory: {root}')  # otherwise --write would lock an empty list
            continue
        add_directory(deps / root)
        for folder, directories, files in os.walk(deps / root):
            for directory in directories:
                add_directory(Path(folder, directory))
            for file in files:
                path = Path(folder, file)
                name = path.relative_to(deps).as_posix()
                if not path.is_file():
                    bad.append(f'broken link or special file: {name}')
                    continue
                if path.is_symlink():
                    links.append(path)
                found[name] = sha256(path)
    checked = {deps / name for name in found} - set(links)
    bad += [f'link to a file that is not checked: {path.relative_to(deps).as_posix()}'
            for path in links if path.resolve() not in checked]
    return dict(sorted(found.items())), sorted(bad)


def problems(entry: dict, deps: Path) -> list[str]:
    expected = entry['files']
    found, bad = tree_hashes(deps, entry['roots'])
    return (bad + [f'missing: {name}' for name in sorted(expected.keys() - found.keys())]
            + [f'not in the lock: {name}' for name in sorted(found.keys() - expected.keys())]
            + [f'content differs: {name}' for name in sorted(expected.keys() & found.keys())
               if expected[name] != found[name]])


def archive_problems(entry: dict, archive: Path, asset: str) -> list[str]:
    expected = [item['sha256'] for item in entry['assets'] if item['url'].endswith('/' + asset)]
    if len(expected) != 1:
        return [f'{asset} is not an asset in the lock']
    if not archive.is_file():
        return [f'{asset} was not downloaded']
    return [] if sha256(archive) == expected[0] else [f'{asset} does not have the locked SHA-256']


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--target', required=True, help='<runner OS>-<execution provider>, e.g. Linux-cpu')
    parser.add_argument('--version', required=True, help='ONNX Runtime version the workflow asked for')
    parser.add_argument('--deps', type=Path, default=Path('deps'))
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--archive', nargs=2, metavar=('FILE', 'ASSET'),
                        help='check only this download, by the file name in its locked URL')
    action.add_argument('--write', action='store_true')
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    entry = lock['targets'].get(args.target)
    if entry is None:
        found = [f'no entry in {LOCK.name}']
    elif args.write:
        entry['version'] = args.version
        entry['files'], found = tree_hashes(args.deps, entry['roots'])
        if not found:
            LOCK.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8', newline='\n')
    elif args.version != entry['version']:
        found = [f"version {args.version} is not the locked {entry['version']}"]
    elif args.archive:
        found = archive_problems(entry, Path(args.archive[0]), args.archive[1])
    else:
        found = problems(entry, args.deps)
    for problem in found:
        print(f'::error::{args.target}: {problem}')
    if not found:
        print(f"{args.target}: {args.archive[1]} matches the lock" if args.archive else
              f"{args.target}: all {len(entry['files'])} files of ONNX Runtime {args.version} "
              + ('written to the lock' if args.write else 'match the lock'))
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
