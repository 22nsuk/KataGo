#!/usr/bin/env python3
"""Exercise real Eigen handle startup, benchmark barriers, and server respawns."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


def run(engine: Path, model: Path, root: Path):
    root.mkdir(parents=True, exist_ok=False)
    config = Path(__file__).resolve().parents[1] / 'cpp/configs/gtp_example.cfg'
    common = ['-config', str(config), '-model', str(model)]
    quiet = 'logFile=,logDir=,logAllGTPCommunication=false,logSearchInfo=false'

    def execute(name, arguments):
        stdout = root / f'{name}.stdout'
        stderr = root / f'{name}.stderr'
        with stdout.open('w', encoding='utf-8') as out, stderr.open('w', encoding='utf-8') as err:
            subprocess.run([str(engine), *arguments], stdout=out, stderr=err,
                           check=True, timeout=120, cwd=root)
        return stdout.read_text(encoding='utf-8')

    for threads in (1, 4):
        # warmup=0 skips optional timing warmups, not the handle's startup warmup.
        # Four real NN workers must all leave startup before the timing barrier opens.
        output = execute(f'forward-{threads}', [
            'benchmarknn', *common, '-batch-size', '2', '-iterations', '2',
            '-warmup', '0', '-boardsize', '9,13', '-json',
            '-override-config', f'{quiet},numEigenThreadsPerModel={threads}',
        ])
        result = json.loads(output)
        if not result['revision'].endswith('-eigen'):
            raise AssertionError('This regression requires an Eigen engine')
        for key, expected in {'numThreads': threads, 'batchSize': 2,
                              'numIterations': 2, 'boardSizes': [9, 13]}.items():
            if result[key] != expected:
                raise AssertionError((key, expected, result[key]))
        for key in ('perThreadMedianMs', 'perThreadNNEvalsPerSec'):
            values = result[key]
            if len(values) != threads or not all(math.isfinite(value) and value > 0 for value in values):
                raise AssertionError((key, values))
        for key in ('actualWallSeconds', 'actualWallNNEvalsPerSec', 'sumMedianNNEvalsPerSec'):
            if not math.isfinite(result[key]) or result[key] <= 0:
                raise AssertionError((key, result[key]))

    # Eigen's search benchmark kills and respawns NN workers for each search-thread
    # count. Actual NN worker counts are also bounded by the machine's CPU count.
    # Both timing policies must retain startup ordering through each respawn.
    for name, timing_args in (
        ('respawn', []),
        ('respawn-no-timing-warmup', ['-no-timing-warmup']),
    ):
        output = execute(name, [
            'benchmark', *common, '-threads', '1,4,2', '-visits', '16', '-numpositions', '1',
            '-boardsize', '9', '-no-half-batch-size-test', '-no-server-thread-test',
            *timing_args, '-override-config', quiet,
        ])
        completed = re.findall(
            r'numSearchThreads\s*=\s*(\d+):\s*1 / 1 positions,\s*visits/s = (\S+)'
            r'\s+nnEvals/s = (\S+)\s+nnBatches/s = (\S+)', output)
        if [int(row[0]) for row in completed] != [1, 4, 2]:
            raise AssertionError((name, 'Missing completed search benchmark', completed))
        if not all(math.isfinite(float(value)) and float(value) > 0
                   for row in completed for value in row[1:]):
            raise AssertionError((name, 'Invalid completed search measurements', completed))

    (root / 'result.json').write_text(json.dumps({
        'status': 'PASS', 'scope': 'Eigen startup and respawn; no GPU validation',
        'engineSha256': hashlib.sha256(engine.read_bytes()).hexdigest(),
        'modelSha256': hashlib.sha256(model.read_bytes()).hexdigest(),
        'forwardNNThreads': [1, 4], 'respawnSearchThreads': [1, 4, 2],
        'respawnTimingWarmup': [True, False],
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; must not exist')
    args = parser.parse_args()
    run(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve())
    print('Eigen NN startup and respawn: PASS')
