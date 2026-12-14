#!/usr/bin/env python3
"""Exercise Fox exclusion through writetrainingdata, including NPZ output and accounting.

Use an Eigen build and the repository's small test model. Fixtures are synthetic
30-move records, not evidence that additional real-world Fox handicaps are safe.
Run with assertions enabled; optimized Python is rejected before creating evidence.
"""

import argparse
import ast
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import zipfile


# Assertions are part of this verifier's acceptance contract, including when imported.
if not __debug__:
    raise RuntimeError('Run the verifier without -O, -OO, or PYTHONOPTIMIZE; its checks require assertions.')


MOVE_COUNT = 30


def sgf(handicap: str | None, komi: str, rules: str, *, app: bool = True,
        placements: str = "", result: str = "?") -> str:
    # Two separated groups grow down opposite sides; no passes or captures.
    points = [(column, row) for column in range(2) for row in range(9)][:15]
    moves = "".join(
        f";B[{chr(97 + x)}{chr(97 + y)}];W[{chr(105 - x)}{chr(97 + y)}]"
        for x, y in points
    )
    return (
        "(;GM[1]FF[4]SZ[9]PB[filter-test-black]PW[filter-test-white]"
        # GC is required by the OGS positive control and ignored by Fox.
        f"BR[1d]WR[1d]DT[2024-01-01]TM[600]GC[ranked]RE[{result}]"
        + ("AP[foxwq]" if app else "")
        + (f"HA[{handicap}]" if handicap is not None else "")
        + f"KM[{komi}]RU[{rules}]" + placements + moves + ")\n"
    )


def npy_header(data) -> dict:
    assert data.read(6) == b"\x93NUMPY", "Invalid NPY magic"
    version = tuple(data.read(2))
    assert version in ((1, 0), (2, 0)), version
    size_format = "<H" if version == (1, 0) else "<I"
    length = struct.unpack(size_format, data.read(struct.calcsize(size_format)))[0]
    assert length <= 65536, "Unexpectedly large test-output header"
    return ast.literal_eval(data.read(length).decode("latin1"))


def npz_rows(path: Path) -> int:
    # Check row count and absent search-Q targets without a numpy dependency.
    with zipfile.ZipFile(path) as archive:
        with archive.open("globalInputNC") as data:
            shape = npy_header(data)["shape"]
            assert len(shape) == 2 and shape[0] > 0, (path, shape)
            rows = shape[0]
        with archive.open("qValueTargetsNCMove") as data:
            header = npy_header(data)
            assert header["shape"] == (rows, 3, 82), (path, header)
            assert header["descr"] == "<i2", (path, header)
            expected_bytes = rows * 3 * 82 * 2
            assert data.read(expected_bytes + 1) == bytes(expected_bytes), (
                path, "Human SGFs must not fabricate Q values or Q visits"
            )
        return rows


def check_zero_komi_correction(directory: Path) -> None:
    signs = {False: 0, True: 0}
    for path in directory.glob("*.npz"):
        with zipfile.ZipFile(path) as archive, archive.open("globalInputNC") as data:
            header = npy_header(data)
            rows, channels = header["shape"]
            assert channels == 19 and header["descr"] == "<f4" and not header["fortran_order"], header
            payload = data.read()
            assert len(payload) == rows * channels * 4, (path, len(payload), header)
            for row in struct.iter_unpack("<19f", payload):
                # V7 input 5 is current-player komi / 20. Territory scoring adds
                # one point after each Black move, then removes it after White.
                self_komi = row[5] * 20
                expected = 7.5 if self_komi > 0 else -6.5
                assert abs(self_komi - expected) < 1e-6, (path, self_komi, expected)
                signs[self_komi > 0] += 1
    assert signs == {False: MOVE_COUNT // 2, True: MOVE_COUNT // 2}, signs


def done_counts(log: str) -> dict[str, int]:
    counts = {}
    reading = False
    for line in log.splitlines():
        if line.endswith("Counts by done"):
            reading = True
        elif reading:
            if "==========" in line:
                return counts
            match = re.search(r"\b([A-Za-z][A-Za-z0-9]+): ([0-9]+)$", line)
            assert match is not None, f"Unexpected done-count line: {line}"
            assert match[1] not in counts, line
            counts[match[1]] = int(match[2])
    raise AssertionError("Missing complete Counts by done section")


def run_case(engine: Path, model: Path, root: Path, name: str, source: str,
             records: list[str] | dict[str, str], expected: dict[str, int], expected_rows: int | range, *,
             workers: int | str | None = None, max_files: int | None = None,
             ordered_files: bool = False, max_rows: int = 32, max_visits: int = 2,
             extra_config: str = "", kgs_csv: Path | None = None, keep_prob: float = 1) -> dict:
    directory = root / name
    inputs = directory / "sgfs"
    inputs.mkdir(parents=True)
    named_records = records.items() if isinstance(records, dict) else (
        (f"{index:02d}.sgf", record) for index, record in enumerate(records)
    )
    for filename, record in named_records:
        path = inputs / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record, encoding="utf-8")
    empty = directory / "empty-users.txt"
    empty.write_text("", encoding="utf-8")
    config = directory / "test.cfg"
    config.write_text(
        "dataBoardLen = 9\nallowedBoardSizes = 9-9\n"
        f"maxApproxRowsPerTrainFile = {max_rows}\n"
        "nnMaxBatchSize = 8\n"
        "nnCacheSizePowerOfTwo = 10\n"
        + (f"numWorkerThreads = {workers}\n" if workers is not None else "") + extra_config,
        encoding="utf-8",
    )
    output = directory / "data"
    command = [
        str(engine), "writetrainingdata", "-model", str(model), "-config", str(config),
        "-what-data-source", source, "-output-dir", str(output),
        "-no-train-users-file", str(empty), "-no-game-users-file", str(empty),
        "-is-bot-users-file", str(empty), "-keep-prob", str(keep_prob), "-max-visits", str(max_visits),
    ]
    # Explicit file arguments preserve order without relying on directory traversal.
    for path in sorted(inputs.rglob('*.sgf')) if ordered_files else [inputs]:
        command += ["-sgfdir", str(path)]
    if kgs_csv is not None:
        command += ["-kgs-csv", str(kgs_csv)]
    if max_files is not None:
        command += ["-max-files-to-load", str(max_files)]
    (directory / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    process_log = directory / "process.log"
    try:
        with process_log.open("w", encoding="utf-8") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=120)
    except subprocess.CalledProcessError:
        print(process_log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        raise
    log = (output / "log.log").read_text(encoding="utf-8")
    counts = done_counts(log)
    totals = re.findall(r"\bTotal rows: ([0-9]+)", log)
    assert len(totals) == 1, (name, totals)
    archives = sorted(output.glob("*.npz"))
    rows = sum(npz_rows(path) for path in archives)
    observed = {"case": name, "records": len(records), "done": counts,
                "logged_rows": int(totals[0]), "npz_rows": rows, "npz_files": len(archives)}
    (directory / "observed.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    assert counts == expected, f"{name}: completion counts {counts} != {expected}"
    expected_processed = len(records) if max_files is None else min(len(records), max_files)
    assert sum(counts.values()) == expected_processed, (name, counts)
    assert int(totals[0]) == rows, (name, observed)
    allowed_rows = expected_rows if isinstance(expected_rows, range) else (expected_rows,)
    assert rows in allowed_rows, (name, observed, expected_rows)
    assert not list(output.glob("*.tmp")), f"{name}: incomplete output archive"
    if expected_rows == 0:
        assert not archives, f"{name}: excluded records produced NPZ output"
    print(json.dumps(observed), flush=True)
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory; must not exist")
    parser.add_argument("--case", choices=("rejected", "accepted", "mixed", "non-fox",
                                         "rule-spellings", "normalized-zero-komi",
                                         "normalized-handicap", "unsupported-rules"), action="append")
    args = parser.parse_args()
    engine, model, root = args.engine.resolve(strict=True), args.model.resolve(strict=True), args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)

    rejected = [sgf("1", komi, rules) for rules, komi in (
        ("Japanese", "6.5"), ("Chinese", "7.5"), ("Japanese", "325"),
        ("Chinese", "750"), ("Japanese", "275"), ("Chinese", "700"),
    )]
    accepted = [sgf(handicap, komi, rules) for rules, handicap, komi in (
        ("Japanese", "0", "0"), ("Japanese", "1", "0"),
        ("Japanese", "0", "6.5"), ("Japanese", "0", "7.5"),
        ("Chinese", "1", "0"), ("Chinese", "0", "7.5"),
    )] + [sgf("0", "325", "Japanese", app=False), sgf("0", "750", "Chinese", app=False)]
    # Preserve the separate handicap exclusion policy (including missing HA).
    skipped = [sgf("2", "0", "Chinese", placements="AB[cc][gg]"),
               sgf("2", "0", "Chinese"), sgf(None, "7.5", "Chinese")]
    rule_spellings = [sgf(handicap, komi, rules) for rules, handicap, komi in (
        ("chinese", "0", "375"), (" \tCHINESE \t ", "0", "750"),
        (" ChInEsE ", "1", "0"), (" japanese ", "1", "0"),
        ("JAPANESE", "0", "6.5"), (" jApAnEsE ", "0", "7.5"),
    )] + [sgf("0", "325", " japanese ", app=False),
          sgf("0", "750", " chinese ", app=False)]
    normalized_handicap = [sgf("1", komi, rules) for rules, komi in (
        (" japanese ", "325"), (" CHINESE ", "700"),
        ("jApAnEsE", "275"), ("chinese", "375"),
    )]
    unsupported_rules = [sgf("0", komi, rules) for rules, komi in (
        ("Chinese", "700"), (" chinese ", "700"),
        ("Japanese", "275"), (" JAPANESE ", "275"),
        ("Korean", "6.5"), ("AGA", "7.5"),
    )]
    cases = [
        ("rule-spellings", "fox", rule_spellings, {"Used": len(rule_spellings)},
         MOVE_COUNT * len(rule_spellings)),
        ("normalized-zero-komi", "fox", [sgf("0", "0", " \tJaPaNeSe \t ")], {"Used": 1}, MOVE_COUNT),
        ("normalized-handicap", "fox", normalized_handicap,
         {"GameHandicap1MismatchKomi": len(normalized_handicap)}, 0),
        ("unsupported-rules", "fox", unsupported_rules, {"GameBadRules": len(unsupported_rules)}, 0),
        ("rejected", "fox", rejected, {"GameHandicap1MismatchKomi": len(rejected)}, 0),
        ("accepted", "fox", accepted, {"Used": len(accepted)}, MOVE_COUNT * len(accepted)),
        ("mixed", "fox", rejected + accepted + skipped,
         {"GameHandicap1MismatchKomi": len(rejected), "Used": len(accepted),
          "GameSkipHandicap": len(skipped)}, MOVE_COUNT * len(accepted)),
        ("non-fox", "ogs", [sgf("1", "6.5", "Japanese", app=False),
                              sgf("1", "7.5", "Chinese", app=False)], {"Used": 2}, 2 * MOVE_COUNT),
    ]
    results = []
    for case in cases:
        if args.case is not None and case[0] not in args.case:
            continue
        results.append(run_case(engine, model, root, *case))
        if case[0] == "normalized-zero-komi":
            check_zero_komi_correction(root / case[0] / "data")
    (root / "result.json").write_text(
        json.dumps({"status": "PASS", "cases": results}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
