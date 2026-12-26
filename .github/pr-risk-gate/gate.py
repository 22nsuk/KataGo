#!/usr/bin/env python3
"""pr-risk-gate: PR을 건드린 경로로 분류한다. 허용 목록에 든 변경만 자동, 나머지는 사람.

Python 3.11+ (표준 라이브러리만). 로컬 명령은 Git, GitHub 명령은 로그인된 gh가 필요하다.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timedelta, timezone
from itertools import takewhile
from pathlib import Path
from urllib.parse import quote

VERSION = "1.9.2"
MARKER = "<!-- pr-risk-gate -->"
OWN_DIR = ".github/pr-risk-gate/"
# Actions가 pull_request로 깨운 실행. 이때 워크플로 파일은 PR이 고칠 수 있는 사본이라 머지(merge 명령)는 하지 않는다.
UNTRUSTED_EVENT = os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
BOT = os.environ.get("PR_GATE_BOT", "github-actions[bot]")
# 분류 워크플로와 병합 워크플로의 job 이름과 파일. CI 통과를 볼 때 게이트 자신은 세지 않는다.
OWN_CHECKS = ("pr-risk-gate", "pr-risk-gate-merge")
OWN_WORKFLOWS = (".github/workflows/pr-risk-gate.yml", ".github/workflows/pr-risk-gate-merge.yml")
# paths.critical_except로도 critical에서 뺄 수 없는 곳(소문자로 비교). 게이트 자신의 파일, CI가 무엇을 돌릴지 정하는
# 워크플로와 워크플로가 부르는 저장소 안 액션(.github/actions/), 리뷰 규칙이 사는 REVIEW.md. 넓은 예외(".github/**")를 적어도 남는다.
# 에이전트가 읽고 따르는 설정과 글(.claude/, Copilot의 지침·에이전트), 작성자가 표식(gate:sensitive)을 다는 PR 템플릿도 그렇다.
# 이것들은 형식이 문서라서 예외로 빠지면 문서 허용 목록(**/*.md)으로 auto가 된다. review 목록에 더하지 않고 여기서 막는 것은,
# 설치된 저장소는 자기 config.toml의 paths.review를 쓰고 그 목록이 기본값을 대신하기 때문이다(merged).
# 모두 기본 critical 규칙(.github/**, .claude/**) 안이라, 예외를 적지 않은 저장소의 등급은 그대로다.
NO_EXCEPTION = (OWN_DIR, ".github/workflows/", ".github/actions/", ".claude/",
                ".github/instructions/", ".github/agents/", ".github/chatmodes/", ".github/pull_request_template/")
NO_EXCEPTION_FILES = ("review.md", ".github/copilot-instructions.md", ".github/pull_request_template.md")
REPO_NAME = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
# enforce에서 auto인 PR의 코멘트. 분류 워크플로는 머지하지 않고, 병합 워크플로가 곧 이 자리를 실제 상태로 바꾼다.
MERGE_PENDING = "CI가 모두 통과하고 막는 리뷰가 없으면 머지해요. 병합 워크플로(`pr-risk-gate-merge`)가 CI가 끝날 때마다 다시 분류해서 확인해요."
TIERS = {
    "auto": ("🟢", "자동 머지 가능", "gate:auto", "2da44e"),
    "review": ("🟠", "사람이 훑어볼 PR", "gate:review", "d4a72c"),
    "critical": ("🔴", "사람이 꼼꼼히 볼 PR", "gate:critical", "cf222e"),
}
STEPS = {"intent": "의도", "necessity": "필요성", "design": "설계", "code": "코드", "tests": "테스트"}
VERDICTS = {"ok": "문제 없음", "concern": "확인 필요", "block": "막음"}
SEVERITIES = {"block": "막음", "fix": "고치면 좋음", "note": "참고"}

DEFAULTS = {
    "version": 1,
    "mode": "observe",
    "paths": {
        "critical": [
            ".github/**", ".claude/**", "REVIEW.md", "**/CODEOWNERS", ".gitattributes", ".gitmodules",
            "**/.mcp.json", "**/*.sql", "**/Dockerfile*", "**/*.tf", "**/.env*",
            "**/package.json", "**/package-lock.json", "**/pnpm-lock.yaml", "**/yarn.lock",
            "**/requirements*.txt", "**/pyproject.toml", "**/poetry.lock", "**/uv.lock",
            "**/go.mod", "**/go.sum", "**/Cargo.toml", "**/Cargo.lock", "**/Gemfile*",
            "**/Pipfile*", "**/setup.py", "**/pom.xml", "**/build.gradle*", "**/*.csproj",
            "**/composer.json", "**/composer.lock", "**/CMakeLists.txt", "**/*.cmake",
        ],
        # critical 경로 규칙 안에서 빼는 좁은 부분(이슈 양식, CI 스크립트의 테스트 등). 걸린 파일은 경로 규칙만 건너뛰고
        # 키워드부터 나머지 규칙을 그대로 받는다. 조건부 허용 코드와 함께 온 테스트도 기존 규칙대로 본다.
        "critical_except": [],
        "critical_keywords": [
            "auth", "oauth", "login", "signin", "signup", "sso", "saml", "jwt", "session", "password",
            "passwd", "credential", "secret", "token", "crypto", "security", "csrf", "cors",
            "permission", "rbac", "acl", "admin", "payment", "billing", "checkout", "refund",
            "invoice", "payout", "subscription", "migrat", "schema", "deploy", "infra", "terraform",
            "helm", "k8s", "kube", "docker", "webhook",
        ],
        "ignore_tokens": ["author", "authors", "authored", "tokenize", "tokenizer", "tokenizers"],
        "keyword_exempt": ["**/*.md", "**/*.mdx", "**/*.rst",
                           "**/*.png", "**/*.jpg", "**/*.jpeg", "**/*.gif", "**/*.webp"],
        # 에이전트가 읽고 따르는 글. 형식은 문서지만 바뀌면 에이전트의 동작이 바뀐다.
        "review": ["**/CLAUDE.md", "**/AGENTS.md", "**/SKILL.md", "**/skills/**", "**/prompts/**",
                   ".agents/**", ".codex/**", ".cursor/**"],
        "safe": ["**/*.md", "**/*.mdx", "**/*.rst",
                 "docs/**/*.png", "docs/**/*.jpg", "docs/**/*.jpeg", "docs/**/*.gif", "docs/**/*.webp"],
        "safe_with_tests": [],
        # authors.auto_bots의 봇이 올린 PR에서만 safe로 보는 파일. critical보다 먼저 본다.
        "bot_updates": [],
        "hotspots": [],
        # 경로 낱말(test, spec 등)로 알아보지 못하는 테스트 파일. 테스트 실행기나 테스트 스크립트를 적는다.
        "tests": [],
        # CI가 이름으로 찾아 돌리는 테스트 위치. 조건부 통로는 여기 맞는 새 테스트 파일만 근거로 센다.
        # 그 밖의 새 테스트 파일은 워크플로나 빌드 파일에 등록해야 돌아서, 더했다는 것만으로는 돌았다는 근거가 못 된다.
        "discovered_tests": [],
    },
    "limits": {"auto_max_lines": 300, "auto_max_files": 15, "with_tests_max_lines": 120,
               "large_lines": 600, "large_files": 25},
    "authors": {"trusted": ["OWNER", "MEMBER", "COLLABORATOR"], "auto_bots": []},
    "checks": {"commands": [], "timeout_seconds": 900},
    "merge": {"method": "squash", "hold_label": "gate:hold"},
    "notes": {"content": True},
    # 머지된 PR의 본문에 남은 "다음에도 지킬 것" 줄이 이만큼 쌓이면 코멘트 꼬리말에서 알린다. 0이면 알리지 않는다.
    "upkeep": {"lessons": 5},
}

CONTENT_NOTES = [
    # 종류를 지정한 except(except KeyError:)는 정상이다. 전부 잡는 것과 잡고 버리는 것만 본다.
    (r"^\s*except\s*:|^\s*except\s+\(?\s*(Base)?Exception\b[^:]*:|^\s*except\b[^:]*:\s*pass\s*$", "예외를 삼킬 수 있음"),
    (r"catch\s*(\([^)]*\))?\s*\{\s*\}", "빈 catch"),
    (r"\btime\.sleep\(|\bThread\.sleep\(", "sleep으로 타이밍을 맞춤"),
    # 주석 머리에 오거나 콜론·괄호가 붙은 표시만. 설명문 속의 낱말 TODO는 잡지 않는다.
    (r"(#|//|/\*|<!--|--|;)\s*(TODO|FIXME|HACK|XXX)\b|\b(TODO|FIXME|HACK|XXX)\s*[:(]", "미완 표시"),
    (r"@ts-ignore|@ts-nocheck|eslint-disable|#\s*type:\s*ignore|#\s*noqa|//\s*nolint", "검사를 끔"),
    # 테스트 프레임워크의 건너뛰기만. Java 스트림이나 이터레이터의 .skip(n)은 건너뛴 테스트가 아니다.
    (r"\b(?:it|test|describe|context|suite|this)\.skip\(|\bxit\(|\bxdescribe\(|@pytest\.mark\.skip|@unittest\.skip"
     r"|\bt\.Skip\(|@Disabled\b|@Ignore\b|\bassumeTrue\(\s*false|\bassumeFalse\(\s*true", "테스트를 건너뜀"),
    # 화면이 없으면 건너뛰는 테스트. 화면 없는 CI에서는 통과로 끝나서, 화면이 있는 작업에 등록됐는지 사람이 본다.
    (r"\bassume(?:True|False)\(\s*!?\s*(?:java\.awt\.)?GraphicsEnvironment\.isHeadless\(\)"
     r"|@(?:Enabled|Disabled)IfSystemProperty\(\s*named\s*=\s*\"java\.awt\.headless\"", "화면이 없으면 건너뜀"),
    (r"--no-verify|verify\s*=\s*False|rejectUnauthorized\s*:\s*false", "검증을 끔"),
]
CONTENT_NOTES = [(re.compile(pattern), label) for pattern, label in CONTENT_NOTES]
# 명령 자리에 온 gh pr create만 잡는다. 커밋 메시지 속의 같은 글자는 잡지 않는다.
PR_CREATE = re.compile(r"(?:^|[;&|(]\s*)(?:\w+=\S*\s+)*(?:\S*[\\/])?gh(?:\.exe)?\s+pr\s+create\b", re.MULTILINE)
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
TEST_TOKENS = {"test", "tests", "spec", "specs", "e2e"}
# 문서는 이름에 test가 들어도 테스트가 아니다(KG_LOCAL_TESTS.md). 테스트로 세면 진짜 테스트 없이 조건부 통로가 열린다.
DOC_SUFFIXES = (".md", ".mdx", ".rst")
# 새로 생긴 파일. CI가 이름으로 찾는 곳(paths.discovered_tests)이 아니면 등록해야 돈다.
NEW_FILE = ("added", "renamed", "copied")
# PR 본문의 표식. 템플릿(assets/pull_request_template.md)이 줄 끝에 주석으로 달아 두고, 사람은 그 줄만 채운다.
#   - [x] 비밀값을 다룬다 <!-- gate:sensitive -->   작성자가 민감하다고 표시한 변경. auto가 되지 않는다
#   - 후속 수정 대상: #12 <!-- gate:follows -->      앞선 PR의 문제를 고치는 PR. 백테스트가 그 PR의 신호로 센다
#   - 다음에도 지킬 것 <!-- gate:lesson -->          learn이 REVIEW.md에 넣을 후보로 모은다
MARKED = re.compile(r"^(.*?)<!--\s*gate:(sensitive|follows|lesson)\s*-->", re.MULTILINE)
# REVIEW.md에 적는 표식. 이 시각까지 머지된 PR의 "다음에도 지킬 것"은 규칙으로 넣었든 버렸든 검토를 마쳤다는 뜻이다.
# 시간대가 적힌 시각만 읽는다. upkeep은 한국 시각(+09:00)으로 적고, Z로 끝나는 예전 출력도 읽는다. 비교는 시각으로 바꿔서 한다.
# 표식은 한 줄 안에서만 읽는다. 같은 줄에서 닫지 않은 표식이 뒤의 표식을 삼키지 않게. 쓰지 않은 표식은 upkeep이 알린다.
LESSONS_MARK = re.compile(r"<!--[ \t]*gate:lessons-through\b(?:(.*?)-->|(.*))")
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})")
DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")
# 표식에 적고 사람에게 보이는 시각의 시간대. GitHub이 주는 시각(merged_at 등)은 UTC다.
KST = timezone(timedelta(hours=9))
# 막는 독립 리뷰. 리뷰 봇이 PR 작성자와 같은 계정을 쓰면 GitHub의 "변경 요청"을 낼 수 없어, 의견(COMMENTED) 리뷰의 글에서 읽는다.
# <!-- gate:review block --> 표식이 있거나, 자동 리뷰의 표식(dot-automatic-review)이 있고 [P0]~[P2] 지적이 있으면 막는다. [P3]은 막지 않는다.
# 같은 커밋에 뒤이어 올리는 보충 리뷰는 표식의 이름이 dot-automatic-review-supplement다.
# 표식은 본문의 맨 앞이나 맨 끝에 한 줄로 적은 것만 읽는다(주석 줄이 이어지면 모두). 사용법을 설명하는 예문은 글 가운데나 코드 블록 안에 있어서,
# Markdown을 해석하지 않아도 섞이지 않는다.
BLOCK_MARK = re.compile(r"<!--\s*gate:review\s+block\b.*-->")
AUTO_REVIEW_MARK = re.compile(r"<!--\s*dot-automatic-review(?:-supplement)?:.*-->")
COMMENT_LINE = re.compile(r"<!--.*-->\s*")
BLOCKING_FINDING = re.compile(r"\[(P[0-2])\b[^\]\n]*\]")
# 잠시 뒤 다시 하면 되는 실패. 읽기만 다시 한다(쓰기는 이미 됐을 수 있다). 4xx는 다시 해도 같아서 넣지 않는다.
TRANSIENT = re.compile(r"HTTP 5\d\d|unexpected end of JSON input|unexpected EOF|connection reset|i/o timeout"
                       r"|TLS handshake timeout|error connecting to", re.IGNORECASE)
# 리뷰가 막은 PR의 코멘트 끝에 적는 말. 기준의 전체는 스킬의 references/github-setup.md "P2를 후속 작업으로 넘길 때".
BY_HAND = ("P0·P1, 이 PR 때문에 데이터 손실·비밀값 노출·기능 고장이 생기는 지적, 어느 쪽인지 분명하지 않은 지적은 먼저 고쳐요. "
           "틀린 지적이거나, 이슈나 후속 PR로 남긴 P2(전부터 있었고 이 PR이 더 나쁘게 하지 않은 문제, 드물고 되돌리기 쉬운 문제)면 "
           "CI가 통과한 뒤 사람이 직접 머지해도 돼요.")
ANSWER_LIMIT = 5000  # 코멘트에 싣는 GitHub의 답. 코멘트는 65536자까지라, 넘으면 실행 기록에 전체를 남긴다
RETRY_WAITS = (2, 5)  # 초. 다시 하는 횟수만큼 적는다
CHECKED = re.compile(r"^\s*[-*]\s*\[[xX]\]\s*(.+)$")
ITEM = re.compile(r"^\s*[-*]\s*(?:\[[ xX]\]\s*)?(.*)$")
# 등급이 틀렸다고 사람이 알리는 라벨. 등급을 바꾸지 않는다. 백테스트(learn.py audit)가 모아서 보여 준다.
FEEDBACK = {"gate:too-strict": "pr-risk-gate: 등급이 필요 이상으로 엄격했음",
            "gate:too-loose": "pr-risk-gate: 등급이 더 엄격했어야 함"}
# 조건부 허용 통로에 넣은 파일 가운데 사람이 한 번 열어 볼 것을 찾는 무늬(paths 명령). 이름만 보는 규칙이 놓치는 곳이다.
LANE_CALLS = [(label, re.compile(pattern)) for label, pattern in (
    ("프로세스 실행", r"ProcessBuilder|Runtime\.getRuntime\(\)\.exec|\bsubprocess\.|\bos\.(system|popen)\(|child_process"
                r"|\bexecSync\(|exec\.Command\(|Process\.Start\(|\bsystem\(|\bpopen\(|CreateProcess"),
    ("네트워크", r"HttpURLConnection|HttpClient|\bopenConnection\(|new (Server)?Socket\(|WebSocket(Client|Server)\b|new WebSocket\("
             r"|\brequests\.(get|post|put|delete|Session)"
             r"|\burllib\.request|\bhttpx\.|\bfetch\(|\baxios\b|http\.(Get|Post|NewRequest)\(|curl_easy"),
    ("비밀값·암호", r"\bCipher\b|SecretKey|KeyStore|getPassword\(|\bcrypto\.(create|subtle|randomBytes)|\bhmac\.|\bbcrypt\b"
               r"|private[_-]?key|api[_-]?key"),
    ("압축 풀기·역직렬화", r"ZipInputStream|\bzipfile\.|\btarfile\.|ObjectInputStream|\bpickle\.loads?\(|yaml\.load\("),
)]


class GateError(Exception):
    """사용자에게 그대로 보여 줄 수 있는 오류."""


# ---------------------------------------------------------------- 설정

def glob_re(pattern):
    """`**`는 여러 폴더, `*`는 한 구간, `?`는 한 글자. 저장소 루트 기준, 대소문자 무시."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE)


def merged(base, extra, where="설정"):
    result = {}
    unknown = set(extra) - set(base)
    if unknown:
        # 오타 난 키를 조용히 무시하면 엄격하게 쓴 줄이 통째로 빠진다.
        raise GateError(f"{where}에 모르는 키가 있어요: {', '.join(sorted(unknown))}")
    for key, default in base.items():
        value = extra.get(key, default)
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise GateError(f"{where}.{key}는 표(table)여야 해요.")
            value = merged(default, value, f"{where}.{key}")
        elif isinstance(default, list):
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise GateError(f"{where}.{key}는 문자열 목록이어야 해요.")
        elif type(value) is not type(default):
            raise GateError(f"{where}.{key}의 값 종류가 달라요.")
        result[key] = value
    return result


class Config:
    def __init__(self, data=None, source="기본값"):
        self.data = merged(DEFAULTS, data or {})
        self.source = source
        if self.data["version"] != 1:
            raise GateError("설정의 version은 1이어야 해요.")
        if self.data["mode"] not in ("observe", "enforce"):
            raise GateError("설정의 mode는 observe 또는 enforce여야 해요.")
        if self.data["merge"]["method"] not in ("squash", "merge", "rebase"):
            raise GateError("merge.method는 squash, merge, rebase 중 하나여야 해요.")
        paths = self.data["paths"]
        self.mode = self.data["mode"]
        self.critical = [(glob, glob_re(glob)) for glob in paths["critical"]]
        self.critical_except = [(glob, glob_re(glob)) for glob in paths["critical_except"]]
        self.review = [(glob, glob_re(glob)) for glob in paths["review"]]
        self.safe = [(glob, glob_re(glob)) for glob in paths["safe"]]
        self.with_tests = [(glob, glob_re(glob)) for glob in paths["safe_with_tests"]]
        self.bot_updates = [(glob, glob_re(glob)) for glob in paths["bot_updates"]]
        self.exempt = [glob_re(glob) for glob in paths["keyword_exempt"]]
        self.hotspots = [(glob, glob_re(glob)) for glob in paths["hotspots"]]
        self.tests = [glob_re(glob) for glob in paths["tests"]]
        self.discovered = [glob_re(glob) for glob in paths["discovered_tests"]]
        self.keywords = [word.lower() for word in paths["critical_keywords"]]
        self.ignore = {word.lower() for word in paths["ignore_tokens"]}
        self.limits = self.data["limits"]
        self.trusted = set(self.data["authors"]["trusted"])
        self.auto_bots = set(self.data["authors"]["auto_bots"])
        self.checks = self.data["checks"]
        self.method = self.data["merge"]["method"]
        self.hold_label = self.data["merge"]["hold_label"]
        self.content_notes = self.data["notes"]["content"]
        self.remind_lessons = self.data["upkeep"]["lessons"]


def load_config(path):
    path = Path(path)
    if not path.is_file():
        return Config(source="기본값(설정 파일 없음)")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise GateError(f"설정 파일을 읽지 못했어요({path.name}): {error}") from error
    return Config(data, source=path.as_posix())


def load_config_at(repo, base, relative):
    """로컬 명령은 기준 브랜치의 설정을 쓴다. 리뷰할 브랜치가 고친 사본은 등급도 검사 명령도 바꾸지 못한다."""
    try:
        text = git(repo, "show", f"{base}:{relative}")
    except GateError:
        cfg = load_config(Path(repo, relative))  # 아직 기준 브랜치에 올리지 않은 첫 설치
        cfg.source += " (작업 폴더 사본)"
        return cfg
    try:
        return Config(tomllib.loads(text), source=f"{relative}@{base}")
    except tomllib.TOMLDecodeError as error:
        raise GateError(f"{base}의 설정 파일을 읽지 못했어요: {error}") from error


# ---------------------------------------------------------------- 분류

def tokens(path):
    """경로를 낱말로 쪼갠다. AuthService.ts -> auth, service, ts (+ 쪼개기 전 조각)."""
    found = []
    for part in re.split(r"[^A-Za-z0-9]+", path):
        if not part:
            continue
        found.append(part.lower())
        found += [piece.lower() for piece in
                  re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", part)]
    return found


def is_test(path, cfg=None):
    """테스트 파일인가. 경로 낱말(test, spec 등)이나 설정의 paths.tests로만 정한다.

    조건부 허용 통로는 함께 온 테스트를 통로의 일부로 보고 크기 한도에서 뺀다. 그래서 여기를 넓히면 등급이 느슨해진다.
    이름에 test가 든 것만으로 테스트라고 정하지 않는다(latest.py). 그런 이름은 안내 문구에만 쓴다.
    문서(.md 등)는 테스트가 아니다. 테스트 목록을 설명하는 문서를 고친 줄이 테스트 추가로 세어지면 안 된다.
    """
    path = path.replace("\\", "/")
    if path.lower().endswith(DOC_SUFFIXES):
        return False
    return bool(TEST_TOKENS & set(tokens(path))) or bool(cfg and any(pattern.match(path) for pattern in cfg.tests))


def marked(body, kind):
    """PR 본문에서 그 표식(<!-- gate:kind -->)이 달린 줄의 글. 목록 기호와 체크 칸은 뗀다."""
    return [ITEM.match(line).group(1).strip() for line, found in MARKED.findall(body or "") if found == kind]


def declared_sensitive(body):
    """작성자가 체크한 '민감한 곳' 항목. 체크하지 않은 줄은 세지 않는다."""
    return [match.group(1).strip() for line, found in MARKED.findall(body or "")
            if found == "sensitive" and (match := CHECKED.match(line))]


def classify_path(path, cfg, bot=False):
    """(분류, 이유). critical, review, safe 순서로 본다. bot이면 봇 업데이트 통로를 맨 먼저 본다."""
    path = path.replace("\\", "/")
    for glob, pattern in cfg.bot_updates if bot else ():
        if pattern.match(path):
            return "safe", f"봇 업데이트 `{glob}`"
    # 예외는 경로 규칙에만 듣는다. 예외로 빠진 파일의 근거에는 어느 예외였는지를 함께 적는다.
    fixed = path.lower().startswith(NO_EXCEPTION) or path.lower() in NO_EXCEPTION_FILES
    excepted = "" if fixed else next(
        (f"critical 예외 `{glob}` · " for glob, pattern in cfg.critical_except if pattern.match(path)), "")
    for glob, pattern in cfg.critical:
        if pattern.match(path):
            if excepted:
                break
            return "critical", f"경로 규칙 `{glob}`"
    else:
        excepted = ""  # 어느 경로 규칙에도 걸리지 않은 파일. 예외가 한 일이 없으니 근거에 적지 않는다
    if not any(pattern.match(path) for pattern in cfg.exempt):
        for token in tokens(path):
            if token in cfg.ignore:
                continue
            for word in cfg.keywords:
                if token.startswith(word):
                    return "critical", f"{excepted}키워드 `{word}`"
    for glob, pattern in cfg.review:
        if pattern.match(path):
            return "review", f"{excepted}항상 리뷰 `{glob}`"
    for glob, pattern in cfg.safe:
        if pattern.match(path):
            return "safe", f"{excepted}허용 목록 `{glob}`"
    for glob, pattern in cfg.with_tests:
        if pattern.match(path):
            return "conditional", f"{excepted}조건부 허용 `{glob}`"
    return "normal", f"{excepted}허용 목록에 없음"


def diff_rows(patch):
    old = new = None
    for text in (patch or "").split("\n"):
        match = HUNK.match(text)
        if match:
            old, new = map(int, match.groups())
        elif old is None:
            continue
        elif text.startswith("+"):
            yield "add", new, text[1:]
            new += 1
        elif text.startswith("-"):
            yield "del", old, text[1:]
            old += 1
        elif text.startswith(" "):
            old += 1
            new += 1


def code(text, limit=80):
    text = " ".join(str(text).split()).replace("`", "'")
    return "`" + (text[:limit] + "…" if len(text) > limit else text) + "`"


def classify(pr, cfg, *, local=False):
    """PR 하나의 등급과 근거. auto는 막는 이유가 하나도 없을 때만 나온다."""
    rank = {"safe": 0, "conditional": 1, "normal": 2, "review": 3, "critical": 4}
    rows, notes = [], []
    # 봇 통로는 PR의 커밋이 전부 그 봇의 것일 때만 연다. 봇 브랜치에 사람이 얹은 커밋은 봇의 변경이 아니다.
    by_bot = not local and pr.get("author") in cfg.auto_bots and pr.get("bot_only") is not False
    for file in pr["files"]:
        names = [file["filename"]] + ([file["previous_filename"]] if file.get("previous_filename") else [])
        cls, why = max((classify_path(name, cfg, by_bot and pr.get("bot_only") is True) for name in names),
                       key=lambda item: rank[item[0]])
        hot = next((glob for name in names for glob, pattern in cfg.hotspots if pattern.match(name)), None)
        rows.append({"path": file["filename"], "class": cls, "why": why, "hotspot": hot,
                     "test": is_test(file["filename"], cfg), "status": file.get("status", "modified"),
                     "added": file["additions"], "deleted": file["deletions"],
                     "lines": file["additions"] + file["deletions"]})
        # 게이트 자신의 파일은 찾을 무늬를 글자 그대로 담고 있어서 훑지 않는다(어차피 critical이다).
        if cfg.content_notes and cls != "safe" and not file["filename"].startswith(OWN_DIR):
            for kind, line, text in diff_rows(file.get("patch")):
                if kind != "add" or len(notes) >= 12:
                    continue
                label = next((label for pattern, label in CONTENT_NOTES if pattern.search(text)), None)
                if label:
                    notes.append({"path": file["filename"], "line": line, "label": label, "text": text.strip()})

    lines = sum(row["lines"] for row in rows)
    limits = cfg.limits
    critical = [row for row in rows if row["class"] == "critical"]
    conditional = [row for row in rows if row["class"] == "conditional"]
    for row in rows:  # 조건부 허용 코드와 함께 온 테스트 파일은 그 통로의 일부로 본다
        if conditional and row["class"] == "normal" and row["test"]:
            row["class"], row["why"] = "conditional", row["why"].replace("허용 목록에 없음", "조건부 허용 코드의 테스트")
    normal = [row for row in rows if row["class"] == "normal"]
    always = [row for row in rows if row["class"] == "review"]
    hot = [row for row in rows if row["hotspot"]]
    tests = [row for row in rows if row["test"]]
    test_add = sum(row["added"] for row in tests)
    test_del = sum(row["deleted"] for row in tests)
    # 조건부 통로의 근거가 되는 테스트 추가 줄. 새 테스트 파일은 CI가 이름으로 찾아 돌리는 곳(paths.discovered_tests)에
    # 있을 때만 센다. 등록해야 도는 저장소에서 등록을 잊은 테스트는 CI를 통과해도 한 번도 돌지 않았다.
    unregistered = [row for row in tests if row["status"] in NEW_FILE and row["added"]
                    and not any(pattern.match(row["path"]) for pattern in cfg.discovered)]
    evidence = test_add - sum(row["added"] for row in unregistered)
    # 그 근거 줄은 전체 크기에서도 뺀다. 테스트를 충실히 쓴 PR이 그 때문에 먼저 떨어지지 않게. 지운 줄은 그대로 센다.
    counted = lines - (evidence if conditional else 0)
    held = cfg.hold_label in pr.get("labels", [])

    blockers, kinds, attention = [], [], []  # auto를 막는 이유 / 그 종류(집계용) / 사람이 먼저 볼 곳

    def block(kind, text):
        kinds.append(kind)
        blockers.append(text)

    if not rows:
        block("파일 목록", "변경된 파일이 없음")
    if pr.get("incomplete"):
        block("파일 목록", "GitHub이 준 파일 목록이 완전하지 않음")
    if always:
        block("항상 사람이 보는 파일", f"항상 사람이 보는 파일 {len(always)}개: " + ", ".join(code(row["path"]) for row in always[:3])
                        + (" 외" if len(always) > 3 else ""))
    if normal:
        block("허용 목록 밖 파일", f"허용 목록 밖 파일 {len(normal)}개")
    if counted > limits["auto_max_lines"]:
        block("크기 한도", f"변경 {counted}줄 (자동 한도 {limits['auto_max_lines']}줄"
              + (f", 조건부 통로의 테스트 추가 {lines - counted}줄은 빼고 셈)" if counted != lines else ")"))
    elif lines > limits["large_lines"]:
        # 테스트 줄을 빼고 세는 것은 큰 변경 기준 안에서만. 큰 변경은 나눌 수 있는지 사람이 먼저 본다.
        block("크기 한도", f"변경 {lines}줄 (큰 변경 {limits['large_lines']}줄 넘음. 테스트 추가 줄을 빼고 세도 자동으로 보내지 않음)")
    if len(rows) > limits["auto_max_files"]:
        block("크기 한도", f"파일 {len(rows)}개 (자동 한도 {limits['auto_max_files']}개)")
    if not local:
        if pr.get("fork"):
            block("작성자", "포크에서 온 PR")
        if pr.get("author") in cfg.auto_bots and not by_bot:
            block("작성자", f"{pr.get('author')}의 PR에 다른 커밋이 섞여 있음 (봇 통로를 쓰지 않음)")
        elif pr.get("association") not in cfg.trusted and not by_bot:
            block("작성자", f"작성자 {pr.get('author')}가 신뢰 목록에 없음 ({pr.get('association')})")
    if hot:
        text = f"최근 되돌림·수정 이력이 있는 파일 {len(hot)}개"
        block("hotspot", text)
        attention.append(text + ": " + ", ".join(code(row["path"]) for row in hot[:5]))
    removed_tests = [row for row in tests if row["status"] == "removed"]
    if removed_tests:
        text = f"테스트 파일 삭제 {len(removed_tests)}개"
        block("테스트 감소", text)
        attention.append(text + ": " + ", ".join(code(row["path"]) for row in removed_tests[:5]))
    elif test_del >= 10 and test_del > 2 * test_add:
        # 어느 파일에서 줄었는지 적는다. 테스트 폴더의 건너뛰기 목록이 줄면 테스트는 오히려 늘어난다. 사람이 보고 판단한다.
        shrunk = sorted((row for row in tests if row["deleted"] > row["added"]), key=lambda row: row["added"] - row["deleted"])
        text = (f"테스트로 보는 파일에서 줄이 줄어듦 (-{test_del} / +{test_add}줄): "
                + ", ".join(f"{code(row['path'])} (-{row['deleted']} / +{row['added']})" for row in shrunk[:3]))
        block("테스트 감소", text)
        attention.append(text)
    # 경로 규칙은 이름만 본다. 평범한 이름의 파일에서 비밀값이나 외부 실행을 건드렸는지는 작성자가 안다.
    # 표시는 등급을 올리기만 한다(auto를 막는다). 내리는 표시는 없다.
    declared = [] if local else declared_sensitive(pr.get("body"))
    if declared:
        text = "작성자가 민감한 변경이라고 표시함: " + ", ".join(code(item, 60) for item in declared[:4])
        block("작성자 표시", text)
        attention.append(text)
    if conditional:
        unmet = []
        if not evidence:
            unmet.append(("새 테스트 파일은 CI가 이름으로 찾는 곳(`paths.discovered_tests`) 밖이라 등록해야 돌아요. 근거로 세지 않음: "
                          + ", ".join(code(row["path"]) for row in unregistered[:3])) if unregistered else "테스트 추가 없음")
        # 테스트 줄은 세지 않는다. 테스트는 이 통로의 근거라서, 그것까지 세면 테스트를 충실히 쓴 PR이 먼저 떨어진다.
        # 전체 크기(auto_max_lines)도 근거인 테스트 추가 줄을 빼고 위에서 따로 막는다.
        code_lines = sum(row["lines"] for row in conditional if not row["test"])
        if code_lines > limits["with_tests_max_lines"]:
            unmet.append(f"테스트를 뺀 코드 {code_lines}줄 (조건부 한도 {limits['with_tests_max_lines']}줄)")
        if notes:
            unmet.append(f"먼저 볼 줄 {len(notes)}곳")
        if unmet:
            block("조건부 허용의 조건", "조건부 허용의 조건을 못 채움: " + ", ".join(unmet))
    if lines > limits["large_lines"] or len(rows) > limits["large_files"]:
        attention.append(f"큰 변경: {len(rows)}개 파일 {lines}줄. 나눌 수 있는지 먼저 확인")
    # 글과 그림 형식(keyword_exempt)만 바뀐 PR에는 테스트를 묻지 않는다.
    if not tests and any(not any(pattern.match(row["path"]) for pattern in cfg.exempt)
                         for row in normal + conditional + always):
        # 테스트 실행기(runtests.cpp)처럼 이름에 test가 들었지만 낱말 규칙에 안 걸리는 파일이 있으면 "없음"이라고 단정하지 않는다.
        named = [row["path"] for row in rows if "test" in row["path"].lower() and not row["path"].lower().endswith(DOC_SUFFIXES)]
        if named:
            attention.append("코드가 바뀌었는데 테스트로 알아본 파일이 없음. 이름에 test가 든 파일: "
                             + ", ".join(code(path) for path in named[:3])
                             + ". 테스트라면 설정의 `paths.tests`에 적어 주세요")
        else:
            attention.append("코드가 바뀌었는데 테스트 변경이 없음")

    reasons = []
    if held:
        reasons.append(f"보류 라벨 `{cfg.hold_label}`이 붙어 있음")
    if critical:
        reasons.append(f"민감 파일 {len(critical)}개")
    tier = "critical" if critical or held else "review" if blockers else "auto"
    if tier == "auto":
        reasons.append("코드는 조건부 허용 경로 안이고 테스트가 함께 바뀌었으며 크기 한도 안" if conditional
                       else f"커밋이 전부 {pr.get('author')}의 것이고 파일이 봇 업데이트 경로 안, 크기 한도 안"
                       if any(row["why"].startswith("봇 업데이트") for row in rows)
                       else "모든 파일이 허용 목록 안이고 크기 한도 안")
    return {
        "tier": tier, "reasons": reasons, "blockers": blockers, "blocked_by": sorted(set(kinds)),
        "attention": attention, "declared": declared,
        "notes": notes, "files": rows, "stats": {"files": len(rows), "lines": lines},
        "mode": cfg.mode, "config": cfg.source,
    }


def sensitive_summary(rows):
    """민감 파일을 걸린 규칙별로 묶은 줄. 파일 하나하나는 접힌 표의 맨 위에 있다."""
    groups = {}
    for row in rows:
        groups.setdefault(row["why"], []).append(row["path"])
    return [f"  - {why} {len(paths)}개: " + ", ".join(code(path) for path in paths[:3])
            + (f" 외 {len(paths) - 3}개" if len(paths) > 3 else "") for why, paths in groups.items()]


def render(result, *, merge_note=None, upkeep=None):
    icon, title, _, _ = TIERS[result["tier"]]
    stats = result["stats"]
    out = [MARKER, f"### {icon} {title} · `{result['tier']}`", "",
           f"파일 {stats['files']}개 · 변경 {stats['lines']}줄 · 모드 `{result['mode']}`"]
    if merge_note:
        out += ["", f"**자동 머지:** {merge_note}"]
    # 사람이 실제로 읽는 것은 등급과 이 목록이다. 길어질 수 있는 근거보다 앞, 등급 바로 아래에 둔다.
    if result["attention"] or result["notes"]:
        out += ["", "**먼저 볼 곳**"] + [f"- {item}" for item in result["attention"]]
        out += [f"- {code(note['path'] + ':' + str(note['line']))} {note['label']}: {code(note['text'], 60)}"
                for note in result["notes"]]
    out += ["", "**이 등급인 이유**"] + [f"- {reason}" for reason in result["reasons"]]
    out += sensitive_summary([row for row in result["files"] if row["class"] == "critical"])
    if result["tier"] != "auto":
        out += [f"- 자동이 아닌 이유: {blocker}" for blocker in result["blockers"]]
    # 표는 사람이 봐야 할 순서로: 민감 파일, 항상 리뷰, 허용 목록 밖, 조건부, 허용. 같은 분류 안에서는 PR의 순서 그대로.
    order = {"critical": 0, "review": 1, "normal": 2, "conditional": 3, "safe": 4}
    listed = sorted(result["files"], key=lambda row: order.get(row["class"], 2))
    out += ["", "<details><summary>파일별 분류 (민감한 것부터)</summary>", "",
            "| 파일 | 분류 | 근거 | 줄 |", "| --- | --- | --- | --- |"]
    # 테스트로 본 파일을 표시한다. 게이트가 무엇을 테스트로 셌는지 보여야 "테스트 없음" 같은 말을 사람이 검증할 수 있다.
    out += [f"| {code(row['path'])} | {row['class']}{' · 테스트' if row.get('test') else ''} | {row['why']} | {row['lines']} |"
            for row in listed[:100]]
    if len(listed) > 100:
        out.append(f"| 외 {len(listed) - 100}개 | | | |")
    out += ["", "</details>", "",
            f"<sub>pr-risk-gate {VERSION} · 설정 {result['config']} · 경로와 크기만 본 분류이고, 코드가 맞는지는 판단하지 않아요. "
            "등급이 맞지 않았다면 <code>gate:too-strict</code>나 <code>gate:too-loose</code> 라벨로 남길 수 있어요."
            + (f"<br>{upkeep}" if upkeep else "") + "</sub>"]
    return "\n".join(out)


# ---------------------------------------------------------------- Git / GitHub

def run(args, *, data=None, cwd=None):
    try:
        done = subprocess.run(args, input=data, capture_output=True, cwd=cwd)
    except FileNotFoundError as error:
        name = "GitHub CLI(gh)" if args[0] == "gh" else args[0]
        raise GateError(f"{name}를 찾을 수 없어요. 설치하고 PATH에 넣어 주세요.") from error
    if done.returncode:
        lines = [line.strip() for line in done.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
        if args[0] == "gh" and len(lines) > 1:
            # GitHub이 여러 줄로 답하면 gh의 마지막 줄에는 "(HTTP 405)"만 남는다. 이유가 적힌 앞줄부터 싣는다.
            lines = [" ".join(lines)]
        said = lines[-1] if lines else "출력 없음"
        more = [text for text in error_details(done.stdout) if text not in said] if args[0] == "gh" else []
        raise GateError(f"{args[0]} 실패 (exit {done.returncode}): {said}" + (f" ({'; '.join(more)})" if more else ""))
    return done.stdout


def error_details(body):
    """GitHub의 오류 응답(JSON)에 적힌 이유. gh는 errors의 항목에 message가 없으면(resource·field·code만 있으면) stderr에 적지 않는다."""
    try:
        errors = json.loads(body)["errors"]
    except (ValueError, KeyError, TypeError):
        return []
    details = []
    for error in errors if isinstance(errors, list) else [errors]:
        if isinstance(error, dict):
            error = error.get("message") or " ".join(str(error[key]) for key in ("resource", "field", "code") if error.get(key))
        if error:
            details.append(" ".join(str(error).split()))
    return details


def git(repo, *args):
    return run(["git", "--no-pager", "--literal-pathspecs", "-C", str(repo), *args]).decode("utf-8", "replace")


def local_pr(repo, base, head="HEAD"):
    try:
        base_sha = git(repo, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
        head_sha = git(repo, "rev-parse", "--verify", "--end-of-options", f"{head}^{{commit}}").strip()
        fork_point = git(repo, "merge-base", base_sha, head_sha).strip()
    except GateError as error:
        raise GateError(f"base({base})나 head({head})를 찾지 못했어요. 브랜치 이름과 fetch 상태를 확인하세요.") from error
    options = ("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color")
    status = git(repo, "diff", *options, "--name-status", "-z", fork_point, head_sha).split("\0")[:-1]
    states = {"A": "added", "D": "removed"}
    status = {path: states.get(code_, "modified") for code_, path in zip(status[::2], status[1::2])}
    files = []
    for record in git(repo, "diff", *options, "--numstat", "-z", fork_point, head_sha).split("\0")[:-1]:
        plus, minus, path = record.split("\t", 2)
        patch = "" if plus == "-" else git(repo, "diff", *options, "--unified=0", fork_point, head_sha, "--", path)
        start = re.search(r"^@@ ", patch, re.MULTILINE)
        files.append({"filename": path, "status": status.get(path, "modified"),
                      "additions": 0 if plus == "-" else int(plus), "deletions": 0 if minus == "-" else int(minus),
                      "patch": patch[start.start():] if start else ""})
    return {"number": 0, "title": git(repo, "log", "-1", "--format=%s", head_sha).strip(),
            "head": head_sha, "base_sha": base_sha, "base": base, "labels": [], "files": files}


def gh(endpoint, *, paginate=None, method="GET", data=None):
    args = ["gh", "api", "--method", method, endpoint]
    if paginate:
        args += ["--paginate", "--slurp"]
    if data is not None:
        args += ["--input", "-"]
    for wait in (*(RETRY_WAITS if method == "GET" else ()), None):
        try:
            output = run(args, data=None if data is None else json.dumps(data).encode())
            break
        except GateError as error:
            if wait is None or not TRANSIENT.search(str(error)):
                raise
            time.sleep(wait)
    result = json.loads(output) if output.strip() else None
    if paginate:
        return [item for page in result for item in (page[paginate] if isinstance(paginate, str) else page)]
    return result


def pull_endpoint(repo, number):
    if not REPO_NAME.fullmatch(repo) or number < 1:
        raise GateError("OWNER/REPO 형식의 저장소 이름과 1 이상의 PR 번호가 필요해요.")
    return f"repos/{repo}/pulls/{number}"


def normalize(raw, files):
    head_repo = (raw["head"].get("repo") or {}).get("full_name")
    return {
        "number": raw["number"], "title": raw["title"], "body": raw.get("body") or "",
        "state": raw["state"], "draft": raw.get("draft", False), "merged_at": raw.get("merged_at"),
        "author": (raw.get("user") or {}).get("login", ""), "association": raw.get("author_association", "NONE"),
        "labels": [label["name"] for label in raw.get("labels", [])],
        "fork": head_repo != raw["base"]["repo"]["full_name"],
        "head": raw["head"]["sha"], "base_sha": raw["base"]["sha"], "base_ref": raw["base"].get("ref"),
        "default_branch": raw["base"]["repo"].get("default_branch"), "node_id": raw.get("node_id"),
        "auto_merge": raw.get("auto_merge"), "incomplete": len(files) != raw.get("changed_files", len(files)),
        "files": [{"filename": f["filename"], "previous_filename": f.get("previous_filename"),
                   "status": f.get("status", "modified"), "additions": f.get("additions", 0),
                   "deletions": f.get("deletions", 0), "patch": f.get("patch") or ""} for f in files],
    }


def bot_only(commits, login):
    """PR의 커밋이 전부 그 봇의 것인가. GitHub이 서명한 커밋만 믿는다(작성자 이름은 누구나 적을 수 있다).

    '브랜치 업데이트' 버튼이 만든 병합 커밋(부모 둘, GitHub 서명)은 봇의 변경을 바꾸지 않으므로 허용한다.
    """
    def ok(item):
        committer = (item.get("committer") or {}).get("login")
        if not ((item.get("commit") or {}).get("verification") or {}).get("verified"):
            return False
        if (item.get("author") or {}).get("login") == login and committer in ("web-flow", login):
            return True
        return committer == "web-flow" and len(item.get("parents") or []) == 2
    # GitHub은 PR의 커밋을 250개까지만 준다. 그보다 많으면 못 본 커밋이 있을 수 있어 봇의 것으로 치지 않는다.
    return 0 < len(commits) < 250 and all(ok(item) for item in commits)


def fetch_pr(repo, number, raw=None):
    endpoint = pull_endpoint(repo, number)
    pr = normalize(raw or gh(endpoint), gh(endpoint + "/files?per_page=100", paginate=True))
    if pr["author"].endswith("[bot]"):  # 봇 PR일 때만 한 번 더 부른다
        pr["bot_only"] = bot_only(gh(endpoint + "/commits?per_page=100", paginate=True), pr["author"])
    return pr


def refreshed(repo, pr):
    """쓰기 직전의 PR. 그 사이 바뀔 수 있는 라벨, 본문, 상태만 다시 받는다. head나 base가 바뀌었으면 None.

    파일 목록은 처음 받은 것을 쓴다. head가 같으니 같은 변경이고, 다시 받다가 그 사이 올라온 커밋의 파일이 섞이지 않는다.
    """
    fresh = normalize(gh(pull_endpoint(repo, pr["number"])), pr["files"])
    if fresh["head"] != pr["head"] or fresh["base_sha"] != pr["base_sha"]:
        return None
    return fresh | ({"bot_only": pr["bot_only"]} if "bot_only" in pr else {})


def ci_status(repo, sha, ignore=OWN_CHECKS):
    """그 커밋의 CI. passed는 성공한 것이 하나 이상 있고 실패·대기가 없을 때만.

    체크와 커밋 상태에 더해 Actions 실행 목록도 본다. 막 만들어져 아직 체크가 붙지 않은 워크플로를 '없음'으로 치지 않으려고.
    같은 워크플로가 같은 이벤트로 다시 돌았으면(PR을 닫았다 다시 열기 등) 마지막 실행만 센다. 체크의 filter=latest와 같은 기준이라,
    동시 실행 설정이 취소한 앞 실행이 머지를 영영 막지 않는다. 게이트 자신의 체크와 워크플로는 세지 않는다.
    """
    try:
        checks = gh(f"repos/{repo}/commits/{sha}/check-runs?filter=latest&per_page=100", paginate="check_runs")
        runs = gh(f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100", paginate="workflow_runs")
        combined = gh(f"repos/{repo}/commits/{sha}/status")
    except (GateError, KeyError, TypeError, ValueError):
        return "unknown"
    items = [(item.get("status"), item.get("conclusion")) for item in checks if item.get("name") not in ignore]
    newest = {}
    for item in runs:
        key = ((item.get("path") or "").split("@")[0], item.get("event"))
        if key[0] not in OWN_WORKFLOWS and (key not in newest or (item.get("id") or 0) > (newest[key].get("id") or 0)):
            newest[key] = item
    items += [(item.get("status"), item.get("conclusion")) for item in newest.values()]
    done = {conclusion for status, conclusion in items if status == "completed"}
    state = combined.get("state") if combined.get("total_count") else None
    if done - {"success", "neutral", "skipped"} or state in ("error", "failure"):
        return "failed"
    if any(status != "completed" for status, _ in items) or state == "pending":
        return "pending"
    return "passed" if "success" in done or state == "success" else "unknown"


def changes_requested(reviews):
    """리뷰어마다 마지막 승인·변경 요청·철회만 보고, 변경 요청이 남아 있는가."""
    latest = {}
    for review in reviews:
        if review.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            latest[(review.get("user") or {}).get("login")] = review["state"]
    return "CHANGES_REQUESTED" in latest.values()


def edge_marks(body):
    """본문의 맨 앞과 맨 끝에 이어서 적은 주석 줄. 빈 줄은 건너뛴다."""
    lines = [line for line in body.splitlines() if line.strip()]
    return [line for side in (lines, reversed(lines)) for line in takewhile(COMMENT_LINE.fullmatch, side)]


def review_finding(review, trusted):
    """이 리뷰가 막는 이유. 지적의 심각도("P1, P2")나 표식만 있으면 "". 막지 않으면 None. 신뢰하는 작성자의 리뷰만 읽는다."""
    body = review.get("body") or ""
    if review.get("author_association") not in trusted or review.get("state") in ("DISMISSED", "PENDING"):
        return None
    found = ", ".join(sorted(set(BLOCKING_FINDING.findall(body))))
    marks = edge_marks(body)
    return found if any(map(BLOCK_MARK.match, marks)) or (found and any(map(AUTO_REVIEW_MARK.match, marks))) else None


def moved_on(repo, base, old, new, seen):
    """old를 본 리뷰 뒤에 PR이 커밋을 더했는가. 비교하지 못하면 아니라고 본다(그러면 막음이 남는다).

    리뷰 뒤에 생겼고 기본 브랜치에는 없는 커밋을 찾는다. 병합 커밋은 세지 않지만, 그 커밋이 다른 브랜치에서 가져온 수정은 센다.
    seen에 비교한 답을 적어 두고 다시 쓴다. 그래서 리뷰가 여럿이어도 모두 같은 때의 기본 브랜치와 비교한다.
    """
    def added(since):
        if since not in seen:
            commits = gh(f"repos/{repo}/compare/{quote(since, safe='/')}...{new}?per_page=100", paginate="commits")
            seen[since] = {commit["sha"] for commit in commits if len(commit["parents"]) == 1}
        return seen[since]
    try:
        return old != new and bool(added(old) & added(base))
    except (GateError, KeyError, TypeError):
        return False


def review_block(repo, pr, reviews, trusted, seen):
    """지금 PR을 막고 있는 독립 리뷰. (리뷰, 이유) 또는 None.

    막힌 뒤 PR에 새 커밋이 올라오면 지적을 고친 것으로 보고 다시 CI만 본다. 푸는 데 새 리뷰가 필요하지 않다.
    리뷰가 늘 달리는 것은 아니어서, 필요하게 하면 고친 PR이 멈춘다. 기본 브랜치를 합친 커밋은 고친 것이 아니어서 막음이 남는다.
    """
    for review in reversed(reviews):
        why = review_finding(review, trusted)
        if why is not None and not moved_on(repo, pr["base_ref"], review.get("commit_id"), pr["head"], seen):
            return review, why
    return None


def review_stop(repo, pr, cfg, seen):
    """리뷰가 이 PR의 머지를 막는가. (sweep 표에 적을 짧은 말, 코멘트에 적을 메모) 또는 None."""
    reviews = gh(pull_endpoint(repo, pr["number"]) + "/reviews?per_page=100", paginate=True)
    if changes_requested(reviews):
        return "변경 요청 있음", "변경 요청 리뷰가 남아 있어서 머지하지 않아요. 풀리려면 리뷰어가 승인하거나 철회해야 해요. " + BY_HAND
    held = review_block(repo, pr, reviews, cfg.trusted, seen)
    if not held:
        return None
    review, why = held
    link = f"[독립 리뷰]({review['html_url']})" if review.get("html_url") else "독립 리뷰"
    return "리뷰가 막음", (f"{link}가 막고 있어서 머지하지 않아요{f' ({why} 지적)' if why else ''}. "
                       "고친 커밋을 올리면 막음이 풀리고, CI가 통과하면 머지해요(기본 브랜치를 합친 커밋은 세지 않아요). "
                       + BY_HAND)


def merge_ready(repo, pr, cfg, ci=None):
    """auto인 PR을 지금 머지해도 되는가. (준비됨, sweep 표에 적을 짧은 말, 코멘트에 적을 메모)"""
    stop = review_stop(repo, pr, cfg, {})  # CI를 기다리는 동안에도 막혔다고 알리려고 먼저 본다. 머지 직전에 merge_now가 다시 본다
    if stop:
        return False, *stop
    ci = ci or ci_status(repo, pr["head"])
    if ci == "pending":
        return False, f"CI {ci}", "CI를 기다려요. CI가 끝날 때마다 다시 확인해서, 모두 통과하면 머지해요."
    if ci == "failed":
        # 러너를 못 받아 취소된 작업도 실패로 센다. 그럴 때는 고칠 것 없이 실패한 작업만 다시 돌리면 된다.
        return False, f"CI {ci}", "CI가 실패해서 머지하지 않아요. 실패한 작업을 다시 돌려 통과하거나 고친 커밋을 올리면 다시 확인해요."
    if ci != "passed":
        return False, f"CI {ci}", "통과한 CI가 없어서 머지하지 않아요. 자동 머지는 이 커밋의 CI가 하나 이상 통과해야 해요."
    return True, "머지 가능", None


def refusal(repo, pr, answer):
    """GitHub이 거절한 머지. (sweep 표에 적을 짧은 말, 코멘트에 적을 이유와 할 일). 막힌 까닭은 PR의 mergeable_state로 고른다."""
    try:
        now = gh(pull_endpoint(repo, pr["number"])) or {}
    except GateError:
        now = {}
    answer = re.sub(r"^gh 실패 \(exit \d+\):\s*(?:gh:\s*)?", "", str(answer))
    if len(answer) > ANSWER_LIMIT:
        print(f"GitHub의 답 전체: {answer}")
        answer = f"{answer[:ANSWER_LIMIT]} … 전체는 이 실행의 기록에 있어요"
    state, base = now.get("mergeable_state"), pr.get("base_ref") or "기본 브랜치"
    if now.get("merged"):
        return "이미 머지됨", "다른 곳에서 먼저 머지했어요."
    if (now.get("head") or {}).get("sha", pr["head"]) != pr["head"]:
        short, todo = "새 커밋이 올라옴", "그 사이 새 커밋이 올라왔어요. 새 커밋의 CI가 끝나면 다시 확인해요."
    elif state == "behind":
        # 워크플로 토큰으로 갱신하면 새 커밋의 CI가 승인을 기다리며 멈춘다. 그래서 여기서 갱신하지 않고 명령을 알려 준다.
        short = "브랜치가 뒤처짐"
        todo = (f"브랜치가 `{base}`보다 뒤처졌고, 저장소 규칙은 최신 상태를 요구해요. PR의 Update branch 단추를 누르거나 "
                f"`gh api -X PUT {pull_endpoint(repo, pr['number'])}/update-branch`를 사용자 계정으로 실행하세요. "
                "새 커밋의 CI가 통과하면 다시 머지해요.")
    elif state == "dirty":
        short, todo = "충돌", f"`{base}`와 충돌해요. 충돌을 풀어 올리면 새 커밋을 다시 확인해요."
    elif state == "blocked":
        short = "규칙이 막음"
        todo = "브랜치 규칙이 막았어요(필수 체크, 승인, 풀리지 않은 대화 가운데 하나일 수 있어요). 조건을 채운 뒤 직접 머지해 주세요."
    else:
        short, todo = "머지 실패", "이유를 확인한 뒤 직접 머지해 주세요."
    return short, f"머지하지 못했어요. {todo} (GitHub의 답: {answer})"


def merge_now(repo, pr, cfg, *, post=True):
    """분류한 그 커밋을 머지한다. (다시 읽은 PR, 머지함, sweep 표에 적을 짧은 말, 코멘트에 적을 메모). PR이 바뀌어 그만두면 PR 자리는 None.
    post가 거짓이면 다시 읽기만 하고 머지하지 않는다.

    CI와 커밋을 보는 사이 라벨, 본문, 리뷰, 기본 브랜치가 바뀌었을 수 있어 요청 바로 앞에서 다시 읽는다. 막음이 풀렸는지 커밋을 비교했으면
    그사이에도 바뀔 수 있어 처음부터 다시 읽는다. 그래서 마지막에는 기본 브랜치와의 비교(막는 리뷰가 있었을 때만), PR 읽기, 리뷰 읽기,
    머지 요청만 이어진다. merge_ready가 비교한 답은 쓰지 않는다.
    """
    seen, compared, changed = {}, None, "머지 직전에 바뀌어 건너뜀"
    while compared != len(seen):
        if seen:  # 두 번째부터. 리뷰가 본 커밋과의 비교는 그대로지만 기본 브랜치는 움직였을 수 있어 새로 비교해 둔다
            del seen[pr["base_ref"]]
            moved_on(repo, pr["base_ref"], pr["base_ref"], pr["head"], seen)
        compared = len(seen)
        fresh = refreshed(repo, pr)
        if not fresh or fresh["state"] != "open" or fresh["draft"] or fresh["base_ref"] != fresh.get("default_branch"):
            return None, False, changed, None
        if classify(fresh, cfg)["tier"] != "auto":
            return fresh, False, changed, None  # 부른 쪽이 새 등급과 그 이유를 적는다
        stop = review_stop(repo, fresh, cfg, seen)
        if stop:
            return fresh, False, *stop
    if not post:
        return fresh, False, "머지 가능", "CI가 모두 통과했어요. --post로 돌면 이 커밋을 머지해요."
    try:  # head SHA를 실어 보내서, 그사이 새 커밋이 오면 GitHub이 거절한다
        done = gh(pull_endpoint(repo, pr["number"]) + "/merge", method="PUT",
                  data={"sha": pr["head"], "merge_method": cfg.method})
    except GateError as error:
        return fresh, False, *refusal(repo, fresh, error)
    if not (done or {}).get("merged"):
        return fresh, False, *refusal(repo, fresh, (done or {}).get("message") or "응답 없음")
    return fresh, True, "머지함", f"CI가 모두 통과해서 머지했어요 (`{cfg.method}`)."


# 1.6까지 enforce가 켜던 GitHub 자동 머지를 끄는 데만 쓴다. 켜 둔 채로는 새 커밋이 다시 분류되기 전에 머지될 수 있다.
AUTO_OFF = "mutation($id: ID!) { disablePullRequestAutoMerge(input: {pullRequestId: $id}) { clientMutationId } }"


def graphql(query, **variables):
    args = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        args += ["-f", f"{key}={value}"]
    return run(args)


def set_labels(repo, number, tier, current):
    wanted = TIERS[tier][2]
    ours = {label for _, _, label, _ in TIERS.values()}
    if wanted not in current:
        existing = {item["name"] for item in gh(f"repos/{repo}/labels?per_page=100", paginate=True)}
        # 피드백 라벨도 같이 만들어 둔다. 사람이 고르기만 하면 되게.
        for name, color, about in [(wanted, TIERS[tier][3], "pr-risk-gate")] + [(name, "8b949e", about)
                                                                                for name, about in FEEDBACK.items()]:
            if name in existing:
                continue
            try:
                gh(f"repos/{repo}/labels", method="POST", data={"name": name, "color": color, "description": about})
            except GateError:
                pass  # 다른 PR의 작업이 같은 라벨을 먼저 만들었을 수 있다. 아래 호출이 실패하면 그때 알린다.
        gh(f"repos/{repo}/issues/{number}/labels", method="POST", data={"labels": [wanted]})
    for old in sorted((set(current) & ours) - {wanted}):
        try:
            gh(f"repos/{repo}/issues/{number}/labels/{old.replace(':', '%3A')}", method="DELETE")
        except GateError as error:
            if "HTTP 404" not in str(error):  # 다른 실행이 먼저 뗀 라벨이면 할 일이 끝난 것이다
                raise


def upsert_comment(repo, number, body):
    comments = gh(f"repos/{repo}/issues/{number}/comments?per_page=100", paginate=True)
    mine = next((item for item in comments if (item.get("user") or {}).get("login") == BOT
                 and (item.get("body") or "").startswith(MARKER)), None)
    if mine and mine["body"] == body:
        return
    if mine:
        gh(f"repos/{repo}/issues/comments/{mine['id']}", method="PATCH", data={"body": body})
    else:
        gh(f"repos/{repo}/issues/{number}/comments", method="POST", data={"body": body})


def step_summary(text):
    """GitHub Actions의 실행 요약에 덧붙인다. Actions 밖에서는 아무 일도 하지 않는다."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def run_ci(repo, number, head, cfg, *, post):
    """분류 워크플로의 본체. 라벨과 코멘트만 쓰고 머지는 하지 않는다(병합 워크플로의 일)."""
    pr = fetch_pr(repo, number)
    if pr["state"] != "open" or pr["draft"] or pr["head"] != head:
        print("건너뜀: 닫혔거나 draft이거나 더 새 커밋이 있는 PR.")
        return None
    if not post:
        result = classify(pr, cfg)
        print(render(result))
        return result
    # 쓰기 직전의 라벨과 본문으로 분류한다. 받는 사이 붙은 보류 라벨이나 민감 표시를 놓치지 않게.
    fresh = refreshed(repo, pr)
    if not fresh or fresh["state"] != "open" or fresh["draft"]:
        print("건너뜀: 분류하는 동안 PR이 바뀜.")
        return None
    result = classify(fresh, cfg)
    note = MERGE_PENDING if cfg.mode == "enforce" and result["tier"] == "auto" else None
    try:
        publish(repo, number, result, fresh["labels"], merge_note=note, cfg=cfg)
    except GateError as error:
        if "HTTP 403" not in str(error):
            raise
        # pull_request 이벤트로 받은 포크 PR은 토큰이 읽기 전용이다. 실패로 끝내지 않고 실행 요약에 남긴다.
        step_summary(render(result) + "\n\n" + "> 이 실행의 토큰에 쓰기 권한이 없어 라벨과 코멘트는 달지 못했어요.")
        print(f"PR #{number}: {result['tier']} · 쓰기 권한이 없어 라벨과 코멘트는 건너뜀 (실행 요약에 적음)")
        return result
    print(f"PR #{number}: {result['tier']}")
    return result


def moment(text):
    """GitHub의 시각(…Z)이나 표식의 시각(…+09:00)."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def kst(at):
    """표식에 적고 사람에게 보이는 꼴. 2026-11-22T19:00:00+09:00"""
    return at.astimezone(KST).isoformat(timespec="seconds")


def lesson_marks(review_text, now=None):
    """REVIEW.md의 교훈 표식. (쓸 표식의 시각 또는 None, 쓰지 않은 표식들 [{"mark", "why"}]).

    표식이 여럿이면 가장 늦은 것을 쓴다. 시간대가 적힌 시각만 쓴다. 날짜만 적은 표식은 그날 적은 뒤에 머지된 PR까지 덮고,
    어느 시간대의 하루인지도 알 수 없다. 아직 오지 않은 때의 표식도 쓰지 않는다. 예시로 적은 2099년 표식 하나가 알림을
    영영 끄지 않게.
    """
    now = now or datetime.now(timezone.utc)
    used, skipped = [], []
    for match in LESSONS_MARK.finditer(review_text or ""):
        closed = match.group(1)
        stamp = (match.group(2) if closed is None else closed).strip()
        why = None
        if closed is None:
            why = "닫는 `-->`가 없어요. 표식은 한 줄 안에서 닫아요"
        elif DATE_ONLY.fullmatch(stamp):
            why = "날짜만 적은 표식은 그날 적은 뒤 머지된 PR까지 덮게 돼요. upkeep이 출력한 시각 표식을 적어요"
        elif not STAMP.fullmatch(stamp):
            why = "시간대가 적힌 시각(예: 2026-12-11T20:21:36+09:00)이 아니에요"
        else:
            try:
                at = moment(stamp)
            except ValueError:
                why = "없는 날짜나 시각이에요"
            else:
                if at > now:
                    why = f"아직 오지 않은 때예요(지금 {kst(now)})"
                else:
                    used.append(at)
        if why:
            skipped.append({"mark": match.group(0).strip(), "why": why})
    return max(used, default=None), skipped


def lessons_through(review_text, now=None):
    """REVIEW.md의 표식 가운데 쓸 것의 시각(lesson_marks). 표식이 없거나 쓸 것이 없으면 None."""
    return lesson_marks(review_text, now)[0]


def lessons_after(pulls, through):
    """through(시각) 뒤에 머지된 PR의 본문에 남은 '다음에도 지킬 것' 줄. 오래된 것부터. through가 없으면 받은 PR 전부를 본다."""
    rows = []
    for item in pulls:
        merged_at = item.get("merged_at") or ""
        if not merged_at or (through and moment(merged_at) <= through):
            continue
        rows += [{"number": item["number"], "title": item.get("title") or "", "merged_at": merged_at, "text": text}
                 for text in marked(item.get("body"), "lesson") if text]
    return sorted(rows, key=lambda row: (row["merged_at"], row["number"]))


def recently_closed(repo):
    """최근에 닫힌 PR 100건(본문 포함). 교훈을 세는 데는 이 한 번의 호출로 충분하다."""
    return gh(f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=100")


def default_review(repo, ref=""):
    """기본 브랜치(ref를 주면 그 커밋)의 REVIEW.md. 파일이 없으면 빈 문자열이고, 그 밖의 읽기 오류는 그대로 올린다."""
    try:
        found = gh(f"repos/{repo}/contents/REVIEW.md" + (f"?ref={ref}" if ref else ""))
    except GateError as error:
        if "HTTP 404" not in str(error):
            raise
        return ""  # REVIEW.md가 아직 없는 저장소. 교훈은 하나도 옮겨지지 않았다.
    return base64.b64decode((found or {}).get("content") or "").decode("utf-8", "replace")


def upkeep_note(repo, cfg):
    """REVIEW.md로 옮기지 않은 교훈이 쌓였으면 코멘트 꼬리말에 붙일 한 줄, 아니면 None.

    알림일 뿐이다. 읽지 못하면 조용히 건너뛰고 분류는 그대로 간다. 교훈의 글은 옮기지 않고 개수만 적는다.
    """
    if cfg.remind_lessons < 1:
        return None
    try:
        review = default_review(repo, os.environ.get("PR_GATE_REF", ""))
        through, skipped = lesson_marks(review)
        rows = lessons_after(recently_closed(repo), through)
    except Exception:  # 라벨을 단 뒤(병합 워크플로에서는 머지한 뒤)에 돈다. 알림 때문에 실행이 실패해 코멘트가 낡으면 안 된다
        return None
    if len(rows) < cfg.remind_lessons:
        return None
    # 표식을 쓰지 않은 탓에 줄이 많아 보일 수 있다. 표식의 글은 옮기지 않고 개수만 적는다. 이유는 upkeep이 보인다.
    unused = f" REVIEW.md의 표식 {len(skipped)}개는 쓰지 않았어요(이유는 upkeep 출력에 나와요)." if skipped else ""
    # upkeep은 그 폴더의 REVIEW.md와 learn.py를 쓴다. 기능 브랜치나 오래된 체크아웃이면 이 알림과 다른 답이 나온다.
    return (f"머지된 PR {len({row['number'] for row in rows})}건에 적힌 '다음에도 지킬 것' {len(rows)}줄이 아직 REVIEW.md로 옮겨지지 않았어요.{unused} "
            f"(최근 갱신된 닫힌 PR 최대 100건 기준) 최신 기본 브랜치를 받은 저장소 루트에서 모아 보기: "
            f"<code>python {OWN_DIR}learn.py upkeep --repo {repo} --git .</code>")


def publish(repo, number, result, labels, *, merge_note=None, cfg=None):
    """라벨과 코멘트를 쓴다. labels는 지금 PR에 붙은 라벨 이름들."""
    set_labels(repo, number, result["tier"], labels)
    body = render(result, merge_note=merge_note, upkeep=upkeep_note(repo, cfg) if cfg else None)
    upsert_comment(repo, number, body)
    step_summary(body)


def skip_reason(pr, head):
    """병합 워크플로가 이 PR을 건너뛸 이유. 없으면 None."""
    if pr["state"] != "open" or pr["draft"]:
        return "닫혔거나 draft인 PR"
    if pr["head"] != head:
        return "더 새 커밋이 있음"
    if pr["fork"]:
        return "포크에서 온 PR은 머지하지 않음"
    if pr["base_ref"] != pr.get("default_branch"):
        return "기본 브랜치로 가는 PR이 아님"
    return None


def run_merge(repo, head, cfg, *, post):
    """병합 워크플로(workflow_run)의 본체. head가 이 커밋인 열린 PR을 기본 브랜치의 gate.py와 설정으로 다시 분류한다.

    enforce이고 auto이며 이 커밋의 CI가 모두 통과했고 막는 리뷰가 없으면 이 커밋을 머지한다. review와 critical은 라벨과 코멘트만 바로잡는다.
    GitHub의 자동 머지(enablePullRequestAutoMerge)는 쓰지 않는다. 쓰기 권한이 있는 사람이 커밋을 더 올려도 켜진 채로 남아서,
    다시 분류하기 전에 CI가 끝나면 새 커밋이 머지될 수 있다. 여기서는 판정한 커밋만 머지한다.
    """
    if UNTRUSTED_EVENT:
        raise GateError("merge는 pull_request 이벤트에서 돌지 않아요. 그때 워크플로 파일은 PR 쪽 사본이에요. "
                        "병합 워크플로(workflow_run)에서 부르세요.")
    if not REPO_NAME.fullmatch(repo) or not re.fullmatch(r"[0-9a-f]{40}", head):
        raise GateError("OWNER/REPO 형식의 저장소 이름과 커밋 SHA 40자리가 필요해요.")
    numbers = sorted(item["number"] for item in gh(f"repos/{repo}/commits/{head}/pulls?per_page=100")
                     if item.get("state") == "open" and (item.get("head") or {}).get("sha") == head)
    if not numbers:
        print(f"건너뜀: head가 {head[:12]}인 열린 PR이 없음.")
    return [merge_pr(repo, number, head, cfg, post=post) for number in numbers]


def merge_pr(repo, number, head, cfg, *, post):
    pr = fetch_pr(repo, number)
    skip = skip_reason(pr, head)
    if skip:
        print(f"PR #{number}: 건너뜀 ({skip})")
        return None
    result = classify(pr, cfg)
    notes, merged = [], False
    if post and ((pr.get("auto_merge") or {}).get("enabled_by") or {}).get("login") == BOT:
        try:
            graphql(AUTO_OFF, id=pr["node_id"])
            notes.append("예전 판이 켠 GitHub 자동 머지를 껐어요. 이제는 이 워크플로가 커밋마다 확인해서 머지해요.")
        except GateError as error:
            notes.append(f"예전 판이 켠 GitHub 자동 머지를 끄지 못했어요. 직접 꺼 주세요. ({error})")
    if cfg.mode == "enforce" and result["tier"] == "auto":
        ready, _, note = merge_ready(repo, pr, cfg)
        if ready:
            pr, merged, _, note = merge_now(repo, pr, cfg, post=post)
            if not pr:
                print(f"PR #{number}: 머지 직전에 PR이 바뀌어 건너뜀")
                return None
            result = classify(pr, cfg)
        if note:
            notes.append(note)
    merge_note = " ".join(notes) or None
    if not post:
        print(render(result, merge_note=merge_note))
        return result
    publish(repo, number, result, pr["labels"], merge_note=merge_note, cfg=cfg)
    print(f"PR #{number}: {result['tier']}" + (" · 머지함" if merged else "") + (f" · {merge_note}" if merge_note else ""))
    return result


# ---------------------------------------------------------------- 로컬 리뷰 기록

def validate_review(raw, pr):
    """리뷰 JSON의 모양을 확인한다. (통과 여부, 문제 목록, 정리된 리뷰)"""
    problems = []
    if not isinstance(raw, dict):
        return False, ["리뷰는 JSON 객체여야 해요."], {}

    def text(value, name, limit=2000):
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name}이(가) 비어 있어요.")
            return ""
        return value.strip()[:limit]

    review = {"summary": text(raw.get("summary"), "summary"), "steps": {}, "findings": []}
    steps = raw.get("steps") if isinstance(raw.get("steps"), dict) else {}
    for key, label in STEPS.items():
        item = steps.get(key) if isinstance(steps.get(key), dict) else {}
        verdict = item.get("verdict")
        if verdict not in VERDICTS:
            problems.append(f"steps.{key}.verdict는 ok, concern, block 중 하나여야 해요.")
        review["steps"][key] = {"verdict": verdict, "note": text(item.get("note"), f"steps.{key}.note ({label})", 600)}
    changed = {file["filename"] for file in pr["files"]}
    for index, item in enumerate(raw.get("findings") or []):
        if not isinstance(item, dict) or item.get("severity") not in SEVERITIES:
            problems.append(f"findings[{index}].severity는 block, fix, note 중 하나여야 해요.")
            continue
        if item.get("path") not in changed:
            problems.append(f"findings[{index}].path가 이 변경에 없는 파일이에요: {item.get('path')}")
            continue
        review["findings"].append({
            "severity": item["severity"], "path": item["path"],
            "line": item.get("line") if type(item.get("line")) is int else None,
            "rule": item.get("rule") if isinstance(item.get("rule"), str) else None,
            "body": text(item.get("body"), f"findings[{index}].body", 800), "resolved": item.get("resolved") is True,
        })
    plan = [entry for entry in raw.get("test_plan") or [] if isinstance(entry, str) and entry.strip()]
    if not plan:
        problems.append("test_plan에 실제로 확인한 방법을 한 줄 이상 적어 주세요.")
    review["test_plan"] = plan
    # 기존 JSON과 호환된다. 제공된 증거는 버리지 않고, 잘못된 형식은 통과시키지 않는다.
    if "revision" in raw:
        revision = raw["revision"]
        if (not isinstance(revision, dict)
                or not all(isinstance(revision.get(key), str) and revision[key] == pr.get(key)
                           for key in ("head", "base_sha"))):
            problems.append("revision의 head/base_sha가 실제 검토 대상과 달라요. 최신 SHA로 리뷰를 갱신하세요.")
        else:
            review["revision"] = {key: revision[key] for key in ("head", "base_sha")}
    for name in ("contracts", "verification_limits", "integrations"):
        if name not in raw:
            continue
        entries = raw[name]
        if not isinstance(entries, list) or any(not isinstance(entry, str) or not entry.strip() for entry in entries):
            problems.append(f"{name}은 비어 있지 않은 문자열의 배열이어야 해요.")
        else:
            review[name] = [entry.strip() for entry in entries]
    review["evidence"] = [entry for entry in raw.get("evidence") or [] if isinstance(entry, str) and entry.strip()]
    # 아래 셋은 없어도 된다. PR 본문의 표식 줄이 되어 게이트와 백테스트가 읽는다.
    review["follows"] = [number for number in raw.get("follows") or [] if type(number) is int and number > 0]
    for name in ("sensitive", "lessons"):
        review[name] = [" ".join(entry.split())[:300] for entry in raw.get(name) or [] if isinstance(entry, str) and entry.strip()]
    blocked = [f"{STEPS[key]} 단계가 '막음'" for key, item in review["steps"].items() if item["verdict"] == "block"]
    blocked += [f"풀리지 않은 '막음' 지적: {item['path']}" + (f":{item['line']}" if item["line"] else "")
                + f" · {item['body'][:60]}" for item in review["findings"]
                if item["severity"] == "block" and not item["resolved"]]
    return not problems and not blocked, problems + blocked, review


def record_path(repo, sha):
    return Path(repo, git(repo, "rev-parse", "--git-path", "pr-risk-gate").strip()) / f"{sha}.json"


def record_matches_refs(repo, record):
    """로컬 ref 일치만 확인한다. 원격 최신성이나 검사의 충분성은 판단하지 않는다."""
    try:
        return (git(repo, "rev-parse", "HEAD").strip() == record["head"]
                and git(repo, "rev-parse", "--verify", "--end-of-options",
                        f"{record['base']}^{{commit}}").strip() == record["base_sha"])
    except (GateError, KeyError, TypeError):
        return False


def preflight(repo, base, cfg, *, review_file=None, waive=None, skip_checks=False, allow_dirty=False):
    pr = local_pr(repo, base)
    dirty = bool(git(repo, "status", "--porcelain", "--untracked-files=no").strip())
    if not allow_dirty and dirty:
        raise GateError("커밋하지 않은 변경이 있어요. 리뷰는 커밋된 내용만 봐요. 커밋하거나 --allow-dirty를 쓰세요.")
    result = classify(pr, cfg, local=True)
    record = {"version": VERSION, "head": pr["head"], "base": base, "base_sha": pr["base_sha"],
              "tier": result["tier"], "dirty": dirty, "skip_checks": skip_checks,
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": [], "passed": False}
    problems = []
    if not skip_checks:
        for line in cfg.checks["commands"]:
            try:
                # 셸 한 줄 그대로 돌린다(npm 스크립트와 같은 성격). 명령은 기준 브랜치의 설정에서만 온다.
                done = subprocess.run(line, shell=True, cwd=repo, capture_output=True,
                                      timeout=cfg.checks["timeout_seconds"])
                exit_code = done.returncode
                tail = (done.stdout + done.stderr).decode("utf-8", "replace").strip().splitlines()[-5:]
            except subprocess.TimeoutExpired:
                exit_code, tail = 124, ["시간 초과"]
            record["checks"].append({"command": line, "exit": exit_code, "tail": tail})
            if exit_code:
                problems.append(f"검사 실패 (exit {exit_code}): {line}")
    if waive:
        record["waived"] = waive.strip()
    else:
        if not review_file:
            raise GateError("--review 리뷰.json 또는 --waive \"이유\" 중 하나가 필요해요.")
        try:
            raw = json.loads(Path(review_file).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise GateError(f"리뷰 JSON을 읽지 못했어요: {error}") from error
        ok, review_problems, record["review"] = validate_review(raw, pr)
        problems += review_problems
    # 검사 도중 ref가 바뀌면 시작 시점의 결과를 새 상태의 통과로 남기지 않는다.
    if not record_matches_refs(repo, record):
        problems.append("검사 중 head 또는 base가 바뀌었어요. 최신 상태에서 다시 확인하세요.")
    if not allow_dirty and git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        problems.append("검사 중 커밋되지 않은 변경이 생겼어요.")
    record["passed"] = not problems
    out = [f"### 로컬 확인: {'통과' if record['passed'] else '보류'}", "",
           f"- 예상 등급: {TIERS[result['tier']][0]} `{result['tier']}` ({result['stats']['files']}개 파일, {result['stats']['lines']}줄)"]
    out += [f"- 검사 `{check['command']}`: exit {check['exit']}" for check in record["checks"]]
    if not record["checks"]:
        out.append("- 검사 명령: " + ("건너뜀" if skip_checks else "설정에 없음 (checks.commands)"))
    if waive:
        out.append(f"- 리뷰 생략: {record['waived']}")
    out += [f"- 문제: {problem}" for problem in problems]
    path = record_path(repo, pr["head"])
    if record["passed"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        out.append(f"- 기록: {pr['head'][:12]} 커밋에 대해 저장함. head/base가 바뀌면 다시 확인해야 해요.")
    elif path.is_file():
        # 같은 head의 앞선 통과 기록도 이번 보류를 가리지 않게 한다.
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(out))
    return record


def pr_body(repo):
    head = git(repo, "rev-parse", "HEAD").strip()
    path = record_path(repo, head)
    if not path.is_file():
        raise GateError("이 커밋의 확인 기록이 없어요. 먼저 preflight를 실행하세요.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record.get("passed") or not record_matches_refs(repo, record):
        raise GateError("통과 기록이 없거나 head/base가 바뀌었어요. preflight를 다시 실행하세요.")
    review = record.get("review") or {}
    out = ["## Summary", "", review.get("summary") or f"(리뷰 생략: {record.get('waived', '')})", "", "## Test plan", ""]
    out += [f"- [x] {entry}" for entry in review.get("test_plan", [])]
    out += [f"- [{'x' if not check['exit'] else ' '}] `{check['command']}` (exit {check['exit']})" for check in record["checks"]]
    if review.get("contracts"):
        out += ["", "## 유지할 계약과 소비 경로", ""] + [f"- {entry}" for entry in review["contracts"]]
    # 무엇을(커밋·패키지) 어디서 무엇으로 확인했고 결과가 무엇인지 한 줄씩. 로컬 통과는 PR head의 CI나 병합 후 통과가 아니다.
    target = f"`{record['head']}` 로컬 (base `{record['base']}` `{record['base_sha']}`)"
    out += ["", "## 검증 기록", "", "| 검증한 커밋·패키지 | 실제로 실행한 검사 | 결과(통과·실패·미실행) |", "| --- | --- | --- |"]
    for check in record["checks"]:
        result = "통과" if not check["exit"] else f"실패 (exit {check['exit']})"
        out.append(f"| {target} | `{check['command'].replace('|', '/')}` | {result} |")
    if record.get("skip_checks"):
        out.append(f"| {target} | 설정 검사 명령 | 미실행: 명시적으로 건너뜀 (--skip-checks) |")
    elif not record["checks"]:
        out.append(f"| {target} | 설정 검사 명령 | 미실행: 설정에 없음 (checks.commands) |")
    out += [f"| `{record['head']}` PR head | CI | 미실행: PR을 올린 뒤 확인 |", ""]
    if not review.get("revision"):
        out.append("- 리뷰 JSON의 SHA는 제공되지 않아 리뷰한 커밋과의 일치를 확인하지 않았어요.")
    if record.get("dirty"):
        out.append("- 추적 파일에 커밋되지 않은 변경이 있는 상태에서 확인했어요.")
    if review.get("integrations"):
        out += ["- 연동한 버전 조합·환경·결과:"] + [f"  - {entry}" for entry in review["integrations"]]
    out += ["- 남은 확인:"]
    out += [f"  - {entry}" for entry in review.get("verification_limits", [])]
    out += ["  - 이 head의 PR CI, 병합 후 커밋의 CI. 로컬 통과는 둘 다를 뜻하지 않아요."]
    out += ["", "## 증거", ""] + ([f"- {entry}" for entry in review.get("evidence", [])] or ["- 없음"])
    follows = ", ".join(f"#{number}" for number in review.get("follows", [])) or "없음"
    out += ["", "## 이어지는 PR", "", f"- 후속 수정 대상: {follows} <!-- gate:follows -->"]
    out += ["", "## 민감한 곳", ""] + ([f"- [x] {entry} <!-- gate:sensitive -->" for entry in review.get("sensitive", [])]
                                     or ["- [x] 해당 없음"])
    if review.get("lessons"):
        out += ["", "## 다음에도 지킬 것", ""] + [f"- {entry} <!-- gate:lesson -->" for entry in review["lessons"]]
    if review:
        out += ["", "## 사전 리뷰", "", "| 단계 | 판정 | 메모 |", "| --- | --- | --- |"]
        out += [f"| {STEPS[key]} | {VERDICTS.get(item['verdict'], '?')} | {item['note'].replace('|', '/')} |"
                for key, item in review["steps"].items()]
        for item in review["findings"]:
            where = item["path"] + (f":{item['line']}" if item["line"] else "")
            state = " (해결함)" if item["resolved"] else ""
            rule = f"[{item['rule']}] " if item["rule"] else ""
            out.append(f"- {SEVERITIES[item['severity']]}{state} · `{where}` · {rule}{item['body']}")
    out += ["", f"<sub>pr-risk-gate 로컬 확인 · {record['head'][:12]} · 예상 등급 {record['tier']} · 작성자 쪽 기록이라 독립 리뷰는 아니에요.</sub>"]
    print("\n".join(out))


def paths_report(repo, cfg):
    """저장소의 추적 파일 전체를 지금 설정으로 분류해 본다. 설정을 고친 뒤 올리기 전에 확인하는 용도."""
    groups = {}
    for name in git(repo, "ls-files", "-z").split("\0")[:-1]:
        groups.setdefault(classify_path(name, cfg), []).append(name)
    order = {"critical": 0, "review": 1, "conditional": 2, "safe": 3, "normal": 4}
    total = sum(len(names) for names in groups.values()) or 1
    print(f"설정 {cfg.source} 기준, 추적 파일 {total}개", "", "| 분류 | 근거 | 파일 | 예 |", "| --- | --- | --- | --- |", sep="\n")
    for (cls, why), names in sorted(groups.items(), key=lambda item: (order[item[0][0]], -len(item[1]))):
        print(f"| {cls} | {why} | {len(names)} | {', '.join(code(name, 50) for name in names[:3])} |")
    for cls in order:
        count = sum(len(names) for (kind, _), names in groups.items() if kind == cls)
        print(f"- {cls}: {count}개 ({count * 100 // total}%)")
    print("파일 하나의 분류예요. PR 등급은 그 PR이 건드린 파일 전부와 크기로 정해져요.")
    data = (".properties", ".json", ".csv", ".txt", ".xml", ".yml", ".yaml", ".toml", ".lock", ".svg")  # 코드가 아닌 것
    # 테스트 실행기(runtests.cpp)처럼 이름에 test가 들었는데 낱말 규칙에 안 걸리는 코드. 놓치면 '테스트 변경이 없음'이라고 잘못 적는다.
    named = sorted(name for names in groups.values() for name in names
                   if "test" in name.lower() and not is_test(name, cfg) and not name.lower().endswith(data + DOC_SUFFIXES)
                   and not any(pattern.match(name) for pattern in cfg.exempt))
    if named:
        print("", f"**이름에 test가 들었지만 테스트로 보지 않는 파일: {len(named)}개**", "", sep="\n")
        print("\n".join(f"- {code(name, 90)}" for name in named[:20]) + (f"\n- 외 {len(named) - 20}개" if len(named) > 20 else ""))
        print("테스트 실행기나 테스트 스크립트라면 설정의 `paths.tests`에 적으세요. 그래야 이 파일만 바뀐 PR을 '테스트 변경이 없음'으로 "
              "적지 않아요. 조건부 허용 통로도 이 파일을 테스트로 보고 크기 한도에서 빼니, 정말 테스트인 것만 적으세요.")
    if cfg.with_tests:
        # 조건부 통로는 새 테스트 파일을 CI가 이름으로 찾는 곳에 있을 때만 근거로 센다. 그 범위를 눈으로 확인하게 한다.
        tests = sorted(name for names in groups.values() for name in names if is_test(name, cfg))
        outside = [name for name in tests if not any(pattern.match(name) for pattern in cfg.discovered)]
        print("", f"**새 테스트 파일을 조건부 통로의 근거로 세는 곳(`paths.discovered_tests`): 테스트 파일 {len(tests)}개 중 "
              f"{len(tests) - len(outside)}개**", sep="\n")
        if outside:
            print("밖에 있는 테스트 파일 예: " + ", ".join(code(name, 70) for name in outside[:5])
                  + (f" 외 {len(outside) - 5}개" if len(outside) > 5 else ""))
        print("여기 밖에서 새로 생긴 테스트 파일은 근거로 세지 않아요(이미 있던 테스트 파일에 더한 줄은 세요). CI가 이름으로 찾아 "
              "돌리는 곳만 적으세요(예: Maven `src/test/java/**/*Test.java`, pytest `tests/**/test_*.py`). 워크플로나 빌드 "
              "파일에 하나씩 등록해야 도는 테스트는 적지 않아요.")
    lane = [name for (cls, _), names in groups.items() if cls == "conditional" for name in names
            if not is_test(name, cfg) and not name.lower().endswith(data)]
    found = []
    for name in lane:
        path = Path(repo, name)
        if path.is_file() and path.stat().st_size <= 4_000_000:
            text = path.read_text(encoding="utf-8", errors="replace")
            hits = {label: len(pattern.findall(text)) for label, pattern in LANE_CALLS if pattern.search(text)}
            if hits:
                found.append((name, hits))
    if found:
        print("", f"**조건부 허용 통로 안에서 열어 볼 파일: {len(found)}개** (통로의 테스트 아닌 파일 {len(lane)}개 중)", "",
              "| 파일 | 걸린 것 |", "| --- | --- |", sep="\n")
        for name, hits in sorted(found, key=lambda item: (-sum(item[1].values()), item[0]))[:60]:
            print(f"| {code(name, 90)} | {', '.join(f'{label} {count}곳' for label, count in hits.items())} |")
        if len(found) > 60:
            print(f"| 외 {len(found) - 60}개 | |")
        print("이 파일들은 작은 변경이 테스트와 함께 오면 사람 눈 없이 머지돼요. 그래도 되는지 파일을 열어 보고, 아니면 "
              "`paths.review`(항상 사람이 봄)나 `paths.critical`에 넣으세요. 글자 무늬로 찾은 실마리라서, 여기 없다고 안전한 것은 아니에요.")


def hook():
    """Claude Code PreToolUse 훅. `gh pr create`를 이 커밋의 통과 기록이 있을 때만 보낸다."""
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}")
        command = (data.get("tool_input") or {}).get("command") or ""
    except (ValueError, AttributeError):
        return 0
    if not PR_CREATE.search(command):
        return 0
    cwd = data.get("cwd") or os.getcwd()
    try:
        head = git(cwd, "rev-parse", "HEAD").strip()
        path = record_path(cwd, head)
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("passed") and record_matches_refs(cwd, record):
                return 0
    except (GateError, OSError, ValueError):
        return 0  # Git 저장소가 아니거나 기록을 읽을 수 없으면 막지 않는다.
    print(f"pr-risk-gate: 커밋 {head[:12]}의 로컬 확인 기록이 없어 PR 생성을 멈췄어요. "
          "pr-risk-gate 스킬의 '로컬 리뷰' 순서(5단계 리뷰 JSON 작성 → gate.py preflight)를 먼저 하세요. "
          "사용자가 생략하라고 했으면 preflight --waive \"이유\"로 기록을 남기면 돼요.", file=sys.stderr)
    return 2


def sweep(repo, cfg, *, merge):
    rows = []
    for item in gh(f"repos/{repo}/pulls?state=open&per_page=100", paginate=True):
        if item.get("draft"):
            continue
        pr = fetch_pr(repo, item["number"])
        result = classify(pr, cfg)
        ci = ci_status(repo, pr["head"])
        action = ""
        if result["tier"] == "auto" and pr["base_ref"] != pr.get("default_branch"):
            action = "기본 브랜치로 가는 PR이 아님"  # 설정은 기본 브랜치의 규칙이다
        elif result["tier"] == "auto":
            ready, action, _ = merge_ready(repo, pr, cfg, ci)
            if ready and merge:
                action = merge_now(repo, pr, cfg)[2]
        why = (result["reasons"] + result["blockers"])[0]
        rows.append((result["tier"], pr["number"], pr["title"], ci, why, action))
    order = {"critical": 0, "review": 1, "auto": 2}
    print("| PR | 등급 | CI | 이유 | 조치 |", "| --- | --- | --- | --- | --- |", sep="\n")
    for tier, number, title, ci, why, action in sorted(rows, key=lambda row: (order[row[0]], row[1])):
        print(f"| #{number} {title.replace('|', '/')[:60]} | {TIERS[tier][0]} {tier} | {ci} | {why} | {action} |")
    if not rows:
        print("| 열린 PR 없음 | | | | |")
    note = upkeep_note(repo, cfg)
    if note:
        print("", re.sub(r"</?code>", "`", note), sep="\n")


# ---------------------------------------------------------------- CLI

def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    default_config = ".github/pr-risk-gate/config.toml"
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    def add(name, text):
        item = sub.add_parser(name, help=text)
        item.add_argument("--config", help=f"설정 파일 (기본: 저장소의 {default_config})")
        return item

    local = add("local", "로컬 브랜치의 등급을 미리 본다")
    local.add_argument("repo", type=Path)
    local.add_argument("--base", required=True)
    local.add_argument("--head", default="HEAD")
    local.add_argument("--json", action="store_true")
    pre = add("preflight", "검사 명령을 돌리고 리뷰 JSON을 확인해 이 커밋의 통과 기록을 남긴다")
    pre.add_argument("repo", type=Path)
    pre.add_argument("--base", required=True)
    pre.add_argument("--review", type=Path, help="5단계 리뷰 JSON")
    pre.add_argument("--waive", help="리뷰를 생략하는 이유 (사용자가 말했을 때만)")
    pre.add_argument("--skip-checks", action="store_true")
    pre.add_argument("--allow-dirty", action="store_true")
    listing = add("paths", "저장소의 파일들이 지금 설정(작업 폴더 사본)으로 어떻게 분류되는지 본다")
    listing.add_argument("repo", type=Path)
    body = sub.add_parser("pr-body", help="통과 기록으로 PR 본문을 만든다")
    body.add_argument("repo", type=Path)
    sub.add_parser("hook", help="Claude Code PreToolUse 훅 (stdin으로 JSON을 받는다)")
    ci = add("ci", "GitHub PR 하나를 분류한다 (--post: 라벨과 코멘트 게시)")
    ci.add_argument("repo")
    ci.add_argument("number", type=int)
    ci.add_argument("--head", required=True)
    ci.add_argument("--post", action="store_true")
    mg = add("merge", "병합 워크플로용. head가 이 커밋인 PR을 다시 분류해서, enforce이고 auto이며 CI가 모두 통과했으면 "
                      "머지한다 (--post: 라벨, 코멘트, 머지를 실제로 한다)")
    mg.add_argument("repo")
    mg.add_argument("--head", required=True)
    mg.add_argument("--post", action="store_true")
    sw = add("sweep", "열린 PR을 등급별로 나열한다 (--merge: auto이고 CI가 통과한 PR을 머지)")
    sw.add_argument("--repo", required=True)
    sw.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.action == "hook":
            return hook()
        if args.action == "pr-body":
            pr_body(args.repo)
            return 0
        if args.action in ("local", "preflight"):
            cfg = load_config(args.config) if args.config else load_config_at(args.repo, args.base, default_config)
        elif args.action in ("ci", "merge"):
            path = Path(args.config or Path(__file__).resolve().parent / "config.toml")
            ref = os.environ.get("PR_GATE_REF", "")
            if ref and not path.is_file():
                # 워크플로가 설정을 받지 못했다. 기본값으로 분류하면 저장소의 규칙과 다른 등급이 붙으니 멈춘다.
                raise GateError(f"기본 브랜치({ref[:7]})의 config.toml이 없어요. 기본값으로 분류하지 않고 멈춰요.")
            cfg = load_config(path)
            if ref and not args.config:
                # 워크플로가 받아 온 사본이다. 러너의 임시 경로 대신 어느 커밋의 설정인지 적는다.
                cfg.source = f"{default_config}@{ref[:7]}"
        else:
            cfg = load_config(args.config or default_config)
        if args.action == "paths":
            paths_report(args.repo, load_config(args.config or Path(args.repo, default_config)))
        elif args.action == "local":
            pr = local_pr(args.repo, args.base, args.head)
            if not pr["files"]:
                raise GateError(f"{args.base}와 {args.head} 사이에 바뀐 파일이 없어요. 설정만 확인하려면 paths 명령을 쓰세요.")
            result = classify(pr, cfg, local=True)
            print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
        elif args.action == "preflight":
            record = preflight(args.repo, args.base, cfg, review_file=args.review, waive=args.waive,
                               skip_checks=args.skip_checks, allow_dirty=args.allow_dirty)
            return 0 if record["passed"] else 1
        elif args.action == "ci":
            run_ci(args.repo, args.number, args.head, cfg, post=args.post)
        elif args.action == "merge":
            run_merge(args.repo, args.head, cfg, post=args.post)
        elif args.action == "sweep":
            sweep(args.repo, cfg, merge=args.merge)
    except GateError as error:
        print(f"pr-risk-gate: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
