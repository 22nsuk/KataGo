#!/usr/bin/env python3
"""pr-risk-gate의 학습 도구: 과거 기록에서 규칙 후보를 모으고(learn), 분류가 맞았는지 되짚고(audit),
밀린 일을 알려 준다(upkeep: REVIEW.md로 옮기지 않은 교훈, 설정을 바꾼 뒤 지난 시간).

모두 읽기만 한다. Python 3.11+, 로그인된 gh. learn의 --git은 로컬 Git 기록도 보고, upkeep의 --git은 그 폴더의 REVIEW.md를 읽는다.
upkeep과 audit --calibrate는 최신 기본 브랜치를 받은 체크아웃에서 돌린다(그 폴더의 REVIEW.md와 이 스크립트를 쓴다).
그 폴더의 HEAD가 기본 브랜치의 최신 커밋과 다르면 알리고, 보정은 완료 표식을 내지 않는다. 표식과 보이는 시각은 한국 시각(+09:00)이다.
gate.py 옆에 두고 쓴다(스킬 폴더의 scripts/, 설치된 저장소의 .github/pr-risk-gate/).
"""
import argparse
import base64
import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate  # noqa: E402

FIX = re.compile(r"^\s*(revert|hotfix|rollback|fix)\b|\b(revert|hotfix|rollback|되돌|롤백|핫픽스)", re.IGNORECASE)
REVERT = re.compile(r"^\s*revert\b|\breverts?\s+#\d+|되돌", re.IGNORECASE)  # 커밋 제목 한 줄에만 쓴다
# PR은 본문이 길어서 "되돌"과 아무 "#N"을 따로 찾으면 무관한 PR이 걸린다. 되돌린다고 말한 그 자리의 번호만 읽는다.
REVERT_TITLE = re.compile(r"^\s*revert\b|되돌|롤백", re.IGNORECASE)
REVERTS_REF = re.compile(r"\breverts?\s+(?:pr\s+)?(?:[\w.-]+/[\w.-]+)?#(\d+)", re.IGNORECASE)
REF_REVERTED = re.compile(r"#(\d+)\s*(?:을|를|의\s*변경을?)?\s*(?:되돌|롤백)")


# 뒤 PR이 앞 PR을 번호로 가리킨 자리. owner/repo#12 와 "upstream #12"는 다른 저장소의 번호라 뺀다.
FOLLOW_UP = re.compile(r"follow[- ]?ups?|후속", re.IGNORECASE)
MENTION = re.compile(r"(?<![\w/])#(\d+)\b|\bPR\s+#?(\d+)\b", re.IGNORECASE)
EXAMPLE = re.compile(r"\(예: #\d+(?:, #\d+)*\)")
NAMING_CUE = re.compile(r"follow[- ]?ups?|review|introduced|caused by|후속|리뷰", re.IGNORECASE)


def mentioned_numbers(text):
    found = set()
    for match in MENTION.finditer(text):
        if "upstream" not in text[max(0, match.start() - 16):match.start()].lower():
            found.add(int(match.group(1) or match.group(2)))
    return found


def named_numbers(title, body):
    """고치는 PR이 '이 PR의 후속'이라고 가리킨 번호. 제목의 번호와, 본문에서 후속·리뷰를 말한 문장의 번호만 읽는다.

    본문의 아무 번호나 읽으면 "#34가 병합된 master 기준"처럼 배경으로 든 PR이 걸린다. PR 템플릿의 안내에 든 "(예: #12, #15)"도 읽지 않는다.
    주석을 통째로 빼지 않는 것은, 코드로 적은 <!-- 뒤의 보이는 문장까지 사라져서다.
    """
    found = mentioned_numbers(title)
    for sentence in re.split(r"(?<=[.!?。])\s+|\n", EXAMPLE.sub("", body)):
        if NAMING_CUE.search(sentence):
            found |= mentioned_numbers(sentence)
    return found


def follows_numbers(body):
    """PR 템플릿의 '후속 수정 대상' 줄(<!-- gate:follows -->)에 적힌 번호. 작성자가 직접 적은 것이라 제목과 상관없이 믿는다."""
    return {number for line in gate.marked(body, "follows") for number in mentioned_numbers(line)}


def reverted_numbers(title, body):
    """(되돌림 PR인가, 되돌린 PR 번호들)."""
    numbers = {int(n) for n in REVERTS_REF.findall(title + "\n" + body) + REF_REVERTED.findall(title + "\n" + body)}
    in_title = bool(REVERT_TITLE.search(title))
    if in_title:
        numbers |= {int(n) for n in re.findall(r"#(\d+)", title)}
    return in_title or bool(numbers), numbers


def when(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def area(path, depth=2):
    parts = path.split("/")
    return "/".join(parts[:depth]) if len(parts) > depth else "/".join(parts[:-1]) or "(루트)"


def narrower(name, paths):
    """넓은 영역 아래에서 처음 갈라지는 폴더들. src/main → src/main/java/com/acme/{api,ui}.

    폴더가 하나뿐인 단계(java/com/acme)는 건너뛴다. 갈라지는 곳이 없으면 빈 목록.
    """
    prefix = name
    while True:
        below = [path[len(prefix) + 1:] for path in paths if path.startswith(prefix + "/")]
        children = {rest.split("/")[0] for rest in below if "/" in rest}
        direct = any("/" not in rest for rest in below)
        if len(children) == 1 and not direct:
            prefix += "/" + children.pop()
            continue
        return sorted(f"{prefix}/{child}" for child in children)


def merged_prs(repo, days, limit):
    """기간 안에 기본 브랜치로 머지된 PR을 최근 것부터. 파일 목록까지 붙인다."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    root = gate.pull_endpoint(repo, 1).rsplit("/", 1)[0]
    # 게이트는 기본 브랜치로 가는 PR에만 돈다(workflow.yml). 다른 브랜치로 머지된 PR을 세면 실제와 다른 숫자가 나온다.
    default = gate.gh(root.rsplit("/", 1)[0]).get("default_branch")
    found, page, elsewhere = [], 1, 0
    while len(found) < limit:
        batch = gate.gh(f"{root}?state=closed&sort=updated&direction=desc&per_page=100&page={page}")
        recent = [item for item in batch if when(item["updated_at"]) >= cutoff]
        merged = [item for item in recent if item.get("merged_at") and when(item["merged_at"]) >= cutoff]
        kept = [item for item in merged if not default or item["base"].get("ref", default) == default]
        found += kept
        elsewhere += len(merged) - len(kept)
        if len(batch) < 100 or len(recent) < len(batch):
            break
        page += 1
    if elsewhere:
        print(f"기본 브랜치({default})가 아닌 곳으로 머지된 PR {elsewhere}건은 뺐어요 (게이트가 돌지 않는 PR)", file=sys.stderr)
    recent = sorted(found, key=lambda item: item["merged_at"], reverse=True)[:limit]
    return [gate.fetch_pr(repo, item["number"], raw=item) for item in recent]


def cached_prs(repo, days, limit, path):
    """설정을 바꿔 가며 여러 번 돌릴 때 PR을 다시 받지 않게 파일에 둔다. 파일이 있으면 그것을 읽는다."""
    if path and path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("repo") != repo:
            raise gate.GateError(f"{path.name}은 {saved.get('repo')}의 기록이에요. 다른 파일 이름을 쓰거나 지우세요.")
        print(f"PR {len(saved['prs'])}건을 {path.name}에서 읽음 (새로 받으려면 이 파일을 지우세요)", file=sys.stderr)
        return saved["prs"]
    prs = merged_prs(repo, days, limit)
    if path:
        path.write_text(json.dumps({"repo": repo, "days": days, "prs": prs}, ensure_ascii=False), encoding="utf-8")
    return prs


def with_paths(cfg, **paths):
    """paths의 목록 몇 개만 바꾼 설정. '이렇게 했다면'을 세는 데 쓴다."""
    data = json.loads(json.dumps(cfg.data))
    data["paths"].update(paths)
    return gate.Config(data, source=cfg.source)


def learn(repo, days, git_dir, limit):
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    comments = gate.gh(f"repos/{repo}/pulls/comments?sort=created&direction=desc&since={since}&per_page=100",
                       paginate=True)[:limit]
    areas = defaultdict(list)
    for item in comments:
        body = " ".join((item.get("body") or "").split())
        if not body or body.startswith(gate.MARKER) or not item.get("path"):
            continue
        login = (item.get("user") or {}).get("login", "")
        areas[area(item["path"])].append({
            "path": item["path"], "line": item.get("line") or item.get("original_line"),
            "author": login, "bot": login.endswith("[bot]"), "url": item.get("html_url"), "body": body[:400],
        })
    review_areas = [{"area": name, "comments": len(items), "people": len({i["author"] for i in items if not i["bot"]}),
                     "samples": items[:6]} for name, items in sorted(areas.items(), key=lambda kv: -len(kv[1]))]

    fixes, per_file = [], Counter()
    if git_dir:
        log = gate.git(git_dir, "log", f"--since={days} days ago", "--no-merges", "--name-only",
                       "--format=%x1e%H%x1f%s")
        for chunk in log.split("\x1e")[1:]:
            head, _, names = chunk.partition("\n")
            sha, _, subject = head.partition("\x1f")
            if not FIX.search(subject):
                continue
            files = [name for name in names.splitlines() if name.strip()]
            fixes.append({"sha": sha[:12], "subject": subject, "revert": bool(REVERT.search(subject)), "files": files[:30]})
            per_file.update(files)
    reverted = {name for item in fixes if item["revert"] for name in item["files"]}
    # 그 뒤에 지워지거나 옮겨진 파일은 뺀다. 없는 파일을 hotspots에 적어 봐야 걸릴 PR이 없다.
    alive = set(gate.git(git_dir, "ls-files", "-z").split("\0")) if git_dir else set()
    hotspots = [{"path": name, "fix_commits": count, "reverted": name in reverted}
                for name, count in per_file.most_common() if name in alive and (count >= 2 or name in reverted)][:40]
    # PR 템플릿의 '다음에도 지킬 것' 줄. 작성자가 작업하면서 적어 둔 규칙 후보다.
    lessons = []
    for item in gate.gh(f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=100"):
        if item.get("merged_at") and item["merged_at"] >= since:
            lessons += [{"number": item["number"], "title": item["title"], "text": text}
                        for text in gate.marked(item.get("body"), "lesson") if text]
    return {"repo": repo, "days": days, "review_comments": sum(len(v) for v in areas.values()), "lessons": lessons[:60],
            "review_areas": review_areas[:25], "fix_commits": fixes[:60], "hotspot_candidates": hotspots}


# 설정을 바꾼 뒤 이만큼 지나면 백테스트를 다시 본다. PR이 20건 미만이면 비율을 근거로 쓰지 않는다는 기준과 같은 수다.
RECHECK_DAYS, RECHECK_SOON_DAYS, RECHECK_PRS = 14, 7, 20
# 보정 표식. 교훈 표식처럼 한 줄 안에서만 읽고, 시각은 시간대가 적힌 꼴(보정이 적는 +09:00, 예전에 적은 Z)이다.
CALIBRATED = re.compile(r"<!--[ \t]*gate:calibrated[ \t]+(\S+)[ \t]+(\S+)[ \t]+([0-9a-f]{40,64})[ \t]+"
                        rf"({gate.STAMP.pattern})[ \t]*-->")
CALIBRATED_ANY = re.compile(r"<!--[ \t]*gate:calibrated\b(?:.*?-->|.*)")  # 꼴이 틀린 것까지
CONFIG_PATH = gate.OWN_DIR + "config.toml"


def utc_stamp(at):
    """GitHub이 주는 꼴의 UTC 시각. 표식과 사람에게 보이는 시각은 gate.kst를 쓴다."""
    return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scan_merged(repo, until):
    """수동 돌보기의 전체 조회. PR의 생성 순서와 모든 상태를 써서 닫힘/본문 수정 때문에 페이지가 밀리지 않게 한다.

    실행을 시작하기 전 완료된 초까지만 포함한다. API 실패/중복은 부분 결과로 완료 표식을 만들지 않고 실패한다.
    자동 코멘트는 이 경로를 쓰지 않는다.
    못 잡는 것: 읽는 사이에 앞 페이지의 PR이 지워지거나 숨겨지면 뒤 페이지가 한 칸 당겨져 PR 한 건을 놓친다. 번호가 이슈와
    함께 매겨져 빈 번호로는 알 수 없고, 목록 API에는 이어 읽을 커서가 없어 싸게 확인할 방법이 없다(드문 일이다).
    """
    root = gate.pull_endpoint(repo, 1).rsplit("/", 1)[0]
    found, seen, page = [], set(), 1
    while True:
        batch = gate.gh(f"{root}?state=all&sort=created&direction=asc&per_page=100&page={page}")
        if not isinstance(batch, list):
            raise gate.GateError("PR 목록을 끝까지 읽지 못했어요. 완료 표식을 갱신하지 마세요.")
        for item in batch:
            number = item["number"]
            if number in seen:
                raise gate.GateError("PR 페이지가 겹쳤어요. 다시 조회하고 완료 표식을 갱신하세요.")
            seen.add(number)
            if item.get("merged_at") and when(item["merged_at"]) <= until:
                found.append(item)
        if len(batch) < 100:
            return found
        page += 1


def repo_root(repo):
    return gate.pull_endpoint(repo, 1).rsplit("/pulls/", 1)[0]  # 이름을 확인한 repos/OWNER/REPO


def default_branch(repo):
    branch = gate.gh(repo_root(repo)).get("default_branch")
    if not branch:
        raise gate.GateError("기본 브랜치를 찾지 못했어요.")
    return branch


def config_revision(repo):
    """기본 브랜치에서 설정을 마지막으로 바꾼 커밋과, 그 커밋이 기본 브랜치에 들어온 시각. 읽기 오류를 '설정 없음'으로 바꾸지 않는다.

    경로로 찾은 커밋은 병합 커밋 방식(merge)이면 기능 브랜치의 커밋이라 committer 날짜가 머지보다 이르다. 그대로 쓰면
    이전 설정으로 등급을 받은 PR이 보정 범위에 섞인다. 그 커밋을 들여온 PR이 기본 브랜치로 머지된 시각이 더 늦으면 그것을 쓴다.
    PR 없이 올린 커밋은 committer 날짜 그대로다.
    """
    root = repo_root(repo)
    branch = default_branch(repo)
    commits = gate.gh(f"{root}/commits?path={CONFIG_PATH}&sha={quote(branch, safe='')}&per_page=1")
    if not commits:
        return None
    sha = commits[0]["sha"]
    landed = [when(item["merged_at"]) for item in gate.gh(f"{root}/commits/{sha}/pulls?per_page=100")
              if item.get("merged_at") and (item.get("base") or {}).get("ref") == branch]
    at = max([when(commits[0]["commit"]["committer"]["date"]), *landed])
    return {"branch": branch, "sha": sha, "at": utc_stamp(at)}


def calibration_key(repo, revision):
    return (repo.lower(), quote(revision["branch"], safe=""), revision["sha"])


def calibration_start(repo, revision, review, until):
    """같은 저장소·기본 브랜치·설정 커밋에서 실제로 검토를 마친 범위만 이어서 본다."""
    changed = when(revision["at"])
    key = calibration_key(repo, revision)
    completed = []
    for owner_repo, branch, sha, stamp in CALIBRATED.findall(review):
        if (owner_repo.lower(), branch, sha) == key:
            try:
                at = when(stamp)
            except ValueError:
                continue
            if changed <= at <= until:
                completed.append(at)
    return max(completed, default=changed)


def calibration_items(pulls, revision, since, until):
    """보정 알림과 실제 백테스트가 공유하는 정확한 범위 (since, until]."""
    return sorted((item for item in pulls
                   if item["base"]["ref"] == revision["branch"] and since < when(item["merged_at"]) <= until),
                  key=lambda item: (item["merged_at"], item["number"]), reverse=True)


def snapshot_end(now):
    # GitHub 시각은 초 단위다. 진행 중인 초의 병합을 검토 완료 범위에 넣지 않는다.
    return now.replace(microsecond=0) - timedelta(seconds=1)


def review_text(git_dir):
    path = Path(git_dir, "REVIEW.md")
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def marker_time(mark, now):
    """표식 하나의 (종류, 시각). 쓰지 않는 표식이면 None. 종류는 교훈 표식이면 "lessons", 보정 표식이면 그 저장소·브랜치.

    보정 표식의 종류에 설정 커밋을 넣지 않는다. 설정을 바꾼 뒤 새 설정 커밋의 표식으로 옛 표식을 바꿔 적는 것도 "더 늦은
    표식"이다. 보정 범위를 이을 때는 설정 커밋까지 맞춰 본다(calibration_start).
    """
    used = gate.lessons_through(mark, now)
    if used:
        return "lessons", used
    found = CALIBRATED.fullmatch(mark)
    try:
        at = when(found.group(4)) if found else None
    except ValueError:
        return None
    return ((found.group(1).lower(), found.group(2)), at) if at and at <= now else None


def review_state(repo, review, now):
    """이 폴더의 REVIEW.md가 기본 브랜치의 것과 어떻게 다른가. 게이트의 알림은 기본 브랜치의 것을 읽는다.

    None: 같다. "pending": 표식 말고는 같고, 이 폴더에만 있는 표식이 모두 기본 브랜치의 같은 종류 표식보다 늦다(머지 전에
    표식을 미리 적은 경우). "differs": 그 밖의 차이(기능 브랜치나 오래된 체크아웃).
    """
    local, remote = review.replace("\r\n", "\n"), gate.default_review(repo).replace("\r\n", "\n")
    if local == remote:
        return None

    def parts(text):
        marks = {match.group(0).strip() for pattern in (gate.LESSONS_MARK, CALIBRATED_ANY) for match in pattern.finditer(text)}
        rest = CALIBRATED_ANY.sub("", gate.LESSONS_MARK.sub("", text))
        return marks, [line.strip() for line in rest.splitlines() if line.strip()]

    def latest(marks):  # 종류마다 쓰는 가장 늦은 시각
        found = {}
        for timed in filter(None, (marker_time(mark, now) for mark in marks)):
            found[timed[0]] = max(timed[1], found.get(timed[0], timed[1]))
        return found

    (mine, mine_rest), (theirs, their_rest) = parts(local), parts(remote)
    mine_latest, their_latest = latest(mine), latest(theirs)
    for mark in mine - theirs:
        timed = marker_time(mark, now)
        if not timed or (timed[0] in their_latest and timed[1] <= their_latest[timed[0]]):
            return "differs"
    if mine_rest != their_rest or not mine - theirs or any(
            kind not in mine_latest or mine_latest[kind] < at for kind, at in their_latest.items()):
        return "differs"
    return "pending"


def checkout_state(repo, git_dir, branch):
    """--git 폴더의 HEAD가 기본 브랜치의 최신 커밋인가. 맞으면 None, 아니면 {"head", "latest", "script_inside"}.

    upkeep과 보정은 그 폴더의 REVIEW.md를 읽고, 문서대로 돌리면 그 폴더의 learn.py와 gate.py로 돈다. 기능 브랜치나 오래된
    체크아웃이면 게이트가 쓰는 것과 다른 표식이나 코드로 답한다. 최신 커밋은 fetch 없이 API로 본다.
    head가 빈 문자열이면 Git 체크아웃이 아니어서 확인하지 못한 것이다.
    """
    latest = (gate.gh(f"{repo_root(repo)}/commits/{quote(branch, safe='/')}") or {}).get("sha") or ""
    try:
        head = gate.git(git_dir, "rev-parse", "--verify", "HEAD").strip()
    except gate.GateError:
        head = ""
    if head and head == latest:
        return None
    folder = Path(git_dir).resolve()
    inside = any(Path(path).resolve().is_relative_to(folder) for path in (__file__, gate.__file__))
    return {"head": head, "latest": latest, "script_inside": inside}


def applied_config(repo, revision):
    """고른 설정 커밋의 config.toml과, 그것이 기본 브랜치에서 지금 적용된 설정과 같은지. (글, 같은지). upkeep과 보정이 함께 쓴다.

    경로 이력의 첫 커밋은 날짜순이고 단순화된 이력이라, 병합에서 한쪽을 고른 경우 지금 적용된 것과 다른 커밋일 수 있다.
    다르면 그 커밋으로 마지막 변경일과 보정 범위를 잡거나, 그 커밋의 내용으로 백테스트한 결과에 완료 표식을 달면 안 된다.
    """
    def config_at(ref):
        return base64.b64decode(gate.gh(f"repos/{repo}/contents/{CONFIG_PATH}?ref={ref}")["content"]).decode("utf-8")

    try:
        text, current = config_at(revision["sha"]), config_at(quote(revision["branch"], safe=""))
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise gate.GateError("기본 브랜치의 설정 파일을 읽지 못했어요.") from error
    return text, text.replace("\r\n", "\n") == current.replace("\r\n", "\n")


def config_moved(revision):
    return (f"고른 설정 커밋({revision['sha'][:7]})의 config.toml이 기본 브랜치({revision['branch']})의 지금 설정과 달라요. "
            "실제로 적용된 커밋을 찾지 못했어요.")


def calibration_marker(repo, revision, until):
    return "<!-- gate:calibrated " + " ".join((*calibration_key(repo, revision), gate.kst(until))) + " -->"


def origin_repo(git_dir):
    """upkeep에서 --repo를 생략했을 때: 그 폴더의 origin이 가리키는 GitHub 저장소."""
    try:
        url = gate.git(git_dir, "remote", "get-url", "origin").strip()
    except gate.GateError:
        url = ""
    match = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", url)
    if not match:
        raise gate.GateError("이 폴더의 origin에서 GitHub 저장소를 읽지 못했어요. --repo OWNER/REPO를 주세요.")
    return match.group(1)


def upkeep(repo, git_dir, now=None):
    """교훈 검토 표식과 설정 보정 주기. 이 명령은 부분 조회를 완료로 보고하지 않는다."""
    now = now or datetime.now(timezone.utc)
    until = snapshot_end(now)
    review = review_text(git_dir)
    through, skipped = gate.lesson_marks(review, now)
    state = review_state(repo, review, now)
    pulls = scan_merged(repo, until)
    lessons = gate.lessons_after(pulls, through)
    revision = config_revision(repo)
    changed = None
    if revision and not applied_config(repo, revision)[1]:
        # 보정과 같은 확인. 그 커밋으로 마지막 변경일과 주기를 셈하면 실제 설정과 무관한 답이 나온다.
        changed = {"applied": False, "commit": revision["sha"][:7], "sha": revision["sha"], "branch": revision["branch"],
                   "why": config_moved(revision)}
    elif revision:
        at = when(revision["at"])
        since = calibration_start(repo, revision, review, until)
        merged = len(calibration_items(pulls, revision, since, until))
        days = max(0, (now - since).days)
        changed = {"applied": True, "date": at.astimezone(gate.KST).strftime("%Y-%m-%d"), "commit": revision["sha"][:7],
                   "sha": revision["sha"], "branch": revision["branch"],
                   "since": gate.kst(since), "until": gate.kst(until), "days": days, "merged_since": merged,
                   "due": days >= RECHECK_DAYS or (days >= RECHECK_SOON_DAYS and merged >= RECHECK_PRS)}
    checkout = checkout_state(repo, git_dir, revision["branch"] if revision else default_branch(repo))
    return {"repo": repo, "review_exists": Path(git_dir, "REVIEW.md").is_file(),
            "through": gate.kst(through) if through else "", "skipped_marks": skipped,
            "review_state": state, "checkout": checkout, "scanned_until": gate.kst(until), "lessons": lessons,
            "mark": gate.kst(when(lessons[-1]["merged_at"])) if lessons else "", "config_changed": changed}


def calibrate(repo, git_dir, fix_days, now=None):
    """같은 보정 범위 전체를 실제 기본 브랜치 설정으로 백테스트한다. 승인용 표식은 완료된 조회/검사 뒤에만 제안한다."""
    now = now or datetime.now(timezone.utc)
    until = snapshot_end(now)
    revision = config_revision(repo)
    if not revision:
        raise gate.GateError("기본 브랜치에서 config.toml의 커밋을 찾지 못했어요.")
    review = review_text(git_dir)
    since = calibration_start(repo, revision, review, until)
    if since > until:
        raise gate.GateError("아직 확인할 수 있는 보정 기간이 없어요. 완료 표식을 갱신하지 마세요.")

    text, applied = applied_config(repo, revision)
    if not applied:
        raise gate.GateError(config_moved(revision) + " 보정 완료 표식을 갱신하지 마세요.")
    try:
        cfg = gate.Config(tomllib.loads(text), source=f"{CONFIG_PATH}@{revision['sha']}")
    except (KeyError, TypeError, ValueError) as error:
        raise gate.GateError("기본 브랜치의 설정 파일을 읽지 못했어요.") from error
    items = calibration_items(scan_merged(repo, until), revision, since, until)
    # 목록 API가 준 PR에는 changed_files가 없어서, 그대로 쓰면 파일 목록이 잘렸는지(GitHub은 3000개까지 준다) 알 수 없다.
    # 완료 표식이 이 검사에 기대므로 PR마다 한 번 더 받아 파일 수를 맞춰 본다.
    prs = [gate.fetch_pr(repo, item["number"]) for item in items]
    if any(pr.get("incomplete") for pr in prs):
        raise gate.GateError("파일 목록이 불완전한 PR이 있어요. 보정 완료 표식을 갱신하지 마세요.")
    report = audit(repo, (until - since).days, len(prs), cfg, fix_days, prs)
    if config_revision(repo) != revision:
        raise gate.GateError("보정 중 기본 브랜치의 설정이 바뀌었어요. 새 설정으로 다시 확인하세요.")
    # 완료 표식은 "기본 브랜치가 쓰는 설정과 코드로 이 범위를 봤다"는 기록이다. 이 폴더가 기본 브랜치의 최신 커밋이 아니면
    # 범위의 시작(이 폴더의 REVIEW.md)도, 문서대로 돌렸을 때의 분류 코드(이 폴더의 gate.py)도 기본 브랜치의 것이라고 할 수 없다.
    # 경고만 두면 표식이 그대로 복사되므로 내지 않는다. 최신으로 받아 다시 돌리면 나온다.
    checkout = checkout_state(repo, git_dir, revision["branch"])
    report["calibration"] = {"branch": revision["branch"], "config_sha": revision["sha"],
                             "since": gate.kst(since), "until": gate.kst(until),
                             "review_state": review_state(repo, review, now), "checkout": checkout,
                             "mark": None if checkout else calibration_marker(repo, revision, until)}
    return report, cfg


OFF_DEFAULT = ("이 폴더의 REVIEW.md가 기본 브랜치의 것과 달라요. 게이트의 알림은 기본 브랜치의 것을 읽어요. "
               "기능 브랜치나 오래된 체크아웃이면 기본 브랜치로 바꿔 최신으로 받은 뒤 다시 돌려요.")
NOT_MERGED = ("이 폴더의 REVIEW.md에만 있는 더 늦은 표식은 아직 머지하지 않은 표식이에요. "
              "머지되기 전까지 게이트 알림은 기본 브랜치의 표식을 써요.")
REVIEW_STATE = {"differs": OFF_DEFAULT, "pending": NOT_MERGED}


def checkout_warning(state):
    if state["head"]:
        line = f"이 폴더(--git)의 HEAD({state['head'][:7]})가 기본 브랜치의 최신 커밋({state['latest'][:7]})과 달라요."
    else:
        line = "이 폴더(--git)가 Git 체크아웃이 아니어서 기본 브랜치의 최신 커밋인지 확인하지 못했어요."
    line += " 기능 브랜치나 오래된 체크아웃이면 기본 브랜치로 바꿔 최신으로 받은 뒤 다시 돌려요."
    if state["script_inside"]:
        line += " 지금 실행 중인 learn.py나 gate.py가 이 폴더의 파일이라, PR이 고친 스크립트를 실행하고 있을 수 있어요."
    return line


def render_upkeep(report):
    lessons, through = report["lessons"], report["through"]
    out = [checkout_warning(report["checkout"]), ""] if report["checkout"] else []
    out += ["## 교훈 (PR 본문의 '다음에도 지킬 것')", ""]
    if report["review_state"]:
        out.append(REVIEW_STATE[report["review_state"]])
    out += [f"쓰지 않은 표식: {gate.code(item['mark'], 100)} ({item['why']})" for item in report["skipped_marks"]]
    out.append(f"REVIEW.md의 표식: {through}까지 검토함." if through
               else "REVIEW.md에 검토 표식이 아직 없어요. 전체 PR 페이지를 읽었어요."
               if report["review_exists"] else "이 폴더에 REVIEW.md가 없어요. 전체 PR 페이지를 읽었어요.")
    out.append(f"조회 범위: {report['scanned_until']}까지 머지된 PR.")
    if lessons:
        numbers = sorted({row["number"] for row in lessons})
        out += [f"그 뒤 머지된 PR {len(numbers)}건에 {len(lessons)}줄이 남아 있어요.", ""]
        for number in numbers:
            rows = [row for row in lessons if row["number"] == number]
            out.append(f"- #{number} {rows[0]['title']} (머지 {gate.kst(when(rows[0]['merged_at']))[:10]})")
            out += [f"  - {row['text']}" for row in rows]
        out += ["", "규칙으로 삼을 줄은 근거와 함께 REVIEW.md의 '규칙'에 넣고(초안을 사용자에게 보이고 확정받은 뒤), 버릴 줄은 버려요.",
                "어느 쪽이든 검토를 마쳤으면 REVIEW.md의 표식을 이 줄로 바꿔요(없으면 맨 아래에 더해요):",
                f"<!-- gate:lessons-through {report['mark']} -->"]
    else:
        out.append("그 뒤에 남은 줄이 없어요.")
    out += ["", "## 보정 (설정이 아직 맞는지)", ""]
    changed = report["config_changed"]
    if not changed:
        out.append("기본 브랜치에서 config.toml의 커밋을 찾지 못했어요. 게이트가 기본 브랜치에 올라가 있는지 확인해요.")
    elif not changed["applied"]:
        out += [f"{changed['why']} 그 커밋으로 마지막 변경일과 보정 주기를 셈하지 않았어요.",
                "이대로는 audit --calibrate도 멈춰요. config.toml의 이력에서 병합 때 어느 쪽을 골랐는지 직접 확인해요."]
    else:
        out.append(f"config.toml의 마지막 변경: {changed['date']} ({changed['commit']}). "
                   f"보정 기준: {changed['since']} ({changed['days']}일 전).")
        out.append(f"그 뒤 {changed['until']}까지 기본 브랜치({changed['branch']})로 머지된 PR은 {changed['merged_since']}건이에요.")
        if changed["due"]:
            small = f" PR이 {RECHECK_PRS}건 미만이라 비율은 근거로 쓰지 않아요." if changed["merged_since"] < RECHECK_PRS else ""
            out += [f"백테스트를 다시 볼 때예요.{small}",
                    f"python {gate.OWN_DIR}learn.py audit --repo {report['repo']} --calibrate --git .",
                    "최신 기본 브랜치를 받은 대상 저장소 루트에서 실행해요. 결과를 검토하고 확정한 뒤에만 출력된 보정 표식을 REVIEW.md에 적어요."]
        else:
            out.append(f"아직 일러요. {RECHECK_DAYS}일이 지나거나, {RECHECK_SOON_DAYS}일이 지나고 PR이 {RECHECK_PRS}건 쌓이면 다시 봐요.")
    return "\n".join(out)


def audit(repo, days, limit, cfg, fix_days, prs=None):
    prs = merged_prs(repo, days, limit) if prs is None else prs
    rows = []
    rules = defaultdict(lambda: {"prs": 0, "sole": 0, "paths": Counter()})
    busy = defaultdict(lambda: {"prs": 0, "sole": 0, "lines": []})  # 민감 파일 하나하나
    for pr in prs:
        result = gate.classify(pr, cfg)
        rows.append({"number": pr["number"], "title": pr["title"], "merged_at": pr["merged_at"],
                     "tier": result["tier"], "why": (result["reasons"] + result["blockers"])[:2],
                     "lines": result["stats"]["lines"], "author": pr.get("author", ""),
                     "blocked_by": result["blocked_by"], "declared": result["declared"],
                     "feedback": sorted(set(pr.get("labels", [])) & set(gate.FEEDBACK)),
                     "open": [f["path"] for f in result["files"] if f["class"] != "critical"],
                     "files": {f["filename"] for f in pr["files"]}, "body": pr["body"],
                     "normal": [f["path"] for f in result["files"] if f["class"] == "normal"],
                     "reverted_by": None, "named_by": None, "fixed_by": None})
        hit = defaultdict(list)
        sensitive = [file for file in result["files"] if file["class"] == "critical"]
        # 민감 파일의 테스트는 그 파일을 따라다닌다(run_ci.py와 test_run_ci.py). 테스트는 빼고 "혼자"인지 본다.
        core = [file for file in sensitive if not file["test"]] or sensitive
        for file in sensitive:
            hit[file["why"]].append(file["path"])
        for file in core:
            busy[file["path"]]["prs"] += 1
            busy[file["path"]]["sole"] += len(core) == 1  # 이 파일만 아니면 critical이 아니었을 PR
            busy[file["path"]]["lines"].append(file["lines"])
        for why, paths in hit.items():
            rules[why]["prs"] += 1
            rules[why]["sole"] += len(hit) == 1  # 이 규칙 하나만 고치면 critical에서 내려올 PR
            rules[why]["paths"].update(paths)
    by_number = {row["number"]: row for row in rows}
    ordered = sorted(rows, key=lambda row: row["merged_at"])
    # 여러 PR이 함께 고치는 파일(테스트 목록, CI 워크플로, 진입점)은 겹쳐도 앞 PR의 결함이라는 근거가 못 된다.
    touched = Counter(path for row in rows for path in row["files"])
    hub = {path for path, count in touched.items() if count >= max(5, len(rows) / 10)}

    def telling(path):
        return path not in hub and not gate.is_test(path, cfg) and not any(pattern.match(path) for pattern in cfg.exempt)

    for index, later in enumerate(ordered):
        for number in follows_numbers(later["body"]):
            earlier = by_number.get(number)
            if earlier and earlier["merged_at"] < later["merged_at"] and not earlier["named_by"]:
                earlier["named_by"] = later["number"]
        is_revert, numbers = reverted_numbers(later["title"], later["body"])
        if is_revert:
            for number in numbers:
                if number in by_number and number != later["number"]:
                    by_number[number]["reverted_by"] = later["number"]
            continue  # 되돌림 PR은 되돌린 대상만 가리킨다. 같은 파일을 건드린 다른 PR의 "수정"으로 세지 않는다
        fix = bool(FIX.search(later["title"]))
        if fix or FOLLOW_UP.search(later["title"]):
            # 강한 신호: 고치는 PR이 앞 PR을 번호로 가리켰다.
            for number in named_numbers(later["title"], later["body"]):
                earlier = by_number.get(number)
                if earlier and earlier["merged_at"] < later["merged_at"] and not earlier["named_by"]:
                    earlier["named_by"] = later["number"]
        if not fix:
            continue
        # 약한 신호: 고친 파일마다, 그 파일을 며칠 안에 마지막으로 건드린 PR 하나.
        for path in filter(telling, later["files"]):
            last = next((row for row in reversed(ordered[:index]) if path in row["files"]), None)
            if (last and when(later["merged_at"]) - when(last["merged_at"]) <= timedelta(days=fix_days)
                    and not last["fixed_by"] and last["named_by"] != later["number"]):
                last["fixed_by"] = later["number"]

    tiers = {tier: {"prs": 0, "reverted": 0, "named": 0, "fixed_soon": 0} for tier in gate.TIERS}
    areas = defaultdict(lambda: {"prs": 0, "bad": 0})
    auto_areas = Counter()
    for row in rows:
        bucket = tiers[row["tier"]]
        bucket["prs"] += 1
        bucket["reverted"] += bool(row["reverted_by"])
        bucket["named"] += bool(row["named_by"]) and not row["reverted_by"]
        bucket["fixed_soon"] += bool(row["fixed_by"]) and not (row["reverted_by"] or row["named_by"])
        if row["tier"] == "auto":
            auto_areas.update({area(path) for path in row["files"]})
        for name in {area(path) for path in row["normal"]}:
            areas[name]["prs"] += 1
            areas[name]["bad"] += bool(row["reverted_by"] or row["named_by"])
    try:  # 그 뒤에 없어진 폴더를 넓힐 후보로 내지 않으려고 지금의 파일 목록을 본다
        tree = [item["path"] for item in gate.gh(f"repos/{repo}/git/trees/HEAD?recursive=1")["tree"]]
    except (gate.GateError, KeyError, TypeError):
        tree = None

    def exists(name):
        return tree is None or name == "(루트)" or any(path.startswith(name + "/") for path in tree)

    # "이 폴더를 조건부 허용(safe_with_tests)에 넣었다면" auto가 됐을 PR. 작고 테스트가 함께 바뀐 것만 넘어온다.
    bad = {row["number"]: row["reverted_by"] or row["named_by"] for row in rows}
    maybe = {row["number"]: row["fixed_by"] for row in rows}
    # 통로를 열어도 critical은 내려오지 않는다(민감 경로를 먼저 본다). review였던 PR만 다시 분류하면 된다.
    in_review = {row["number"] for row in rows if row["tier"] == "review"}
    open_areas = [name for name in areas if name != "(루트)" and exists(name)]

    def gained(globs):
        trial = with_paths(cfg, safe_with_tests=cfg.data["paths"]["safe_with_tests"] + globs)
        new = [pr["number"] for pr in prs
               if pr["number"] in in_review and gate.classify(pr, trial)["tier"] == "auto"]
        return {"globs": globs, "auto": len(new), "bad": [n for n in new if bad[n]],
                "maybe": [n for n in new if maybe[n] and not bad[n]], "numbers": new}

    # PR의 4분의 1 이상이 지나는 영역은 한 폴더로 묶기에 너무 넓다(src/main 등). 그 아래 갈림길도 후보로 낸다.
    normal_paths = {path for row in rows for path in row["normal"]}

    def wide(name):
        passing = sum(any(path.startswith(name + "/") for path in row["normal"]) for row in rows)
        return passing * 4 >= len(rows) and passing >= 8

    inner, queue = [], [name for name in open_areas if wide(name)]
    while queue:
        for child in narrower(queue.pop(), normal_paths):
            if exists(child):
                inner.append(child)
            if wide(child):
                queue.append(child)  # 아직 넓다. 그 아래도 본다
    # 같은 PR들을 통과시키는 후보가 둘이면(src/main과 src/main/java) 좁은 쪽만 남긴다.
    lanes, seen = [], set()
    for item in sorted((gained([name + "/**"]) for name in open_areas + inner),
                       key=lambda item: (-item["auto"], -len(item["globs"][0]))):
        if item["auto"] and tuple(item["numbers"]) not in seen:
            seen.add(tuple(item["numbers"]))
            lanes.append(item)
    lanes = lanes[:10]
    ceiling = gained([name + "/**" for name in open_areas]) if open_areas else None

    bots = defaultdict(lambda: {"prs": 0, "bot_only": 0, "paths": Counter()})
    for pr in prs:
        if pr.get("author", "").endswith("[bot]"):
            entry = bots[pr["author"]]
            entry["prs"] += 1
            if pr.get("bot_only"):
                entry["bot_only"] += 1
                entry["paths"].update(f["filename"] for f in pr["files"])

    return {
        "repo": repo, "days": days, "prs": len(rows), "tiers": tiers,
        "fix_titles": sum(bool(FIX.search(row["title"])) for row in rows),
        "critical_rules": [{"rule": why, "prs": item["prs"], "sole": item["sole"], "paths": len(item["paths"]),
                            "samples": [{"path": path, "prs": count} for path, count in item["paths"].most_common(3)]}
                           for why, item in sorted(rules.items(), key=lambda kv: (-kv[1]["sole"], -kv[1]["prs"]))],
        # 여러 PR이 조금씩 고치는 민감 파일. 규칙을 빼는 대신 저장소 구조를 바꿀 후보다.
        "busy_critical": [{"path": path, "prs": item["prs"], "sole": item["sole"],
                           "median_lines": sorted(item["lines"])[len(item["lines"]) // 2]}
                          for path, item in sorted(busy.items(), key=lambda kv: -kv[1]["sole"])
                          if item["sole"] >= 3 and item["sole"] * 5 >= tiers["critical"]["prs"]][:5],
        "review_blockers": Counter(kind for row in rows if row["tier"] == "review"
                                   for kind in row["blocked_by"]).most_common(),
        "lanes": lanes, "lane_ceiling": ceiling,
        # 사람이 남긴 피드백. 라벨은 리뷰어가, 표시는 작성자가 남긴다. 설정을 고칠 가장 직접적인 근거다.
        "feedback": [{"number": row["number"], "title": row["title"], "tier": row["tier"], "labels": row["feedback"],
                      "why": row["why"][:1]} for row in rows if row["feedback"]],
        "declared": [{"number": row["number"], "title": row["title"], "tier": row["tier"], "declared": row["declared"],
                      "paths": [path for path in row["open"] if not gate.is_test(path, cfg)][:5]}
                     for row in rows if row["declared"] and row["tier"] != "critical"],
        "bots": [{"author": name, "prs": item["prs"], "bot_only": item["bot_only"],
                  "in_auto_bots": name in cfg.auto_bots, "paths": [path for path, _ in item["paths"].most_common(8)]}
                 for name, item in sorted(bots.items(), key=lambda kv: -kv[1]["prs"])],
        "auto_misses": [{k: row[k] for k in ("number", "title", "reverted_by", "named_by", "fixed_by")}
                        for row in rows if row["tier"] == "auto" and (row["reverted_by"] or row["named_by"] or row["fixed_by"])],
        "areas": [{"area": name, **stats, "exists": exists(name)}
                  for name, stats in sorted(areas.items(), key=lambda kv: -kv[1]["prs"])][:20],
        "auto_areas": [{"area": name, "prs": count} for name, count in auto_areas.most_common(10)],
        "rows": [{k: row[k] for k in ("number", "title", "tier", "why", "lines", "author",
                                      "reverted_by", "named_by", "fixed_by")} for row in rows],
    }


def bad_note(numbers, maybe=()):
    """'2건 (#4, #9), 어림 1건 (#7)'. 앞은 되돌려졌거나 후속 수정이 가리킨 PR, 뒤는 파일만 겹친 PR."""
    def part(found):
        return f"{len(found)}건 ({', '.join('#' + str(n) for n in found[:5])})" if found else "0건"
    return part(numbers) + (f", 어림 {part(list(maybe))}" if maybe else "")


def after_merge(row):
    """PR 한 줄에 붙이는 머지 뒤 이력. 없으면 빈 문자열."""
    if row["reverted_by"]:
        return f" · **되돌려짐 → #{row['reverted_by']}**"
    if row["named_by"]:
        return f" · **후속 수정이 가리킴 → #{row['named_by']}**"
    return f" · 같은 파일을 곧 고침(어림) → #{row['fixed_by']}" if row["fixed_by"] else ""


def render_audit(report, cfg):
    total = report["prs"] or 1
    cycle = report.get("calibration")
    period = (f"{cycle['branch']} · ({cycle['since']}, {cycle['until']}]" if cycle else f"최근 {report['days']}일")
    out = [f"## 백테스트: {report['repo']} · {period} · 머지된 PR {report['prs']}건", "",
           f"지금 설정({cfg.source})을 그때 썼다면 어떻게 나뉘었을지 본 것이에요.", "",
           "| 등급 | PR | 비율 | 되돌려짐 | 후속 수정이 가리킴 | 같은 파일 곧 수정(어림) |", "| --- | --- | --- | --- | --- | --- |"]
    for tier, stats in report["tiers"].items():
        out.append(f"| {gate.TIERS[tier][0]} {tier} | {stats['prs']} | {stats['prs'] * 100 // total}% "
                   f"| {stats['reverted']} | {stats['named']} | {stats['fixed_soon']} |")
    out += ["", "'후속 수정이 가리킴'은 뒤에 머지된 fix·follow-up 제목의 PR이 그 PR을 번호로 언급했다는 뜻이에요. "
            "'같은 파일 곧 수정'은 fix 제목의 PR이 며칠 안에 같은 파일을 고쳤고 그 파일을 마지막으로 건드린 것이 그 PR이었다는 "
            "어림이에요(테스트, 문서, 여러 PR이 함께 고치는 파일은 빼고 봐요). 둘 다 확정이 아니니 PR을 열어 확인하세요."]
    if report["fix_titles"] * 4 >= total:
        out += [f"이 저장소는 제목이 fix로 시작하는 PR이 {report['fix_titles']}건이에요. 앞 PR의 수정이 아니라 원래 있던 버그를 "
                "고치는 PR일 수 있어서 어림 쪽은 근거로 쓰기 어려워요."]
    if report["auto_areas"]:
        # 되돌림 0건은 "안전했다"가 아니라 "아직 안 터졌다"일 수 있다. 무엇이 자동으로 지나갔을지 직접 보게 한다.
        out += ["", "**auto였을 PR이 건드린 곳**"]
        out += [f"- `{item['area']}/`: {item['prs']}건" for item in report["auto_areas"]]
        out += ["사람이 보지 않아도 되는 곳인지 확인하세요. 제품이 글인 저장소(스킬, 프롬프트 등)라면 "
                "그 폴더를 `paths.review`에 넣어야 해요."]
    if report["auto_misses"]:
        out += ["", "**auto였을 PR 중 머지 뒤에 손본 것 (허용 목록을 좁힐 후보)**"]
        out += [f"- #{row['number']} {row['title']}{after_merge(row)}" for row in report["auto_misses"]]
    if report["critical_rules"]:
        out += ["", "**critical을 만든 규칙**", "", "| 규칙 | PR | 이 규칙만으로 critical | 걸린 파일 | 예 |",
                "| --- | --- | --- | --- | --- |"]
        out += [f"| {item['rule']} | {item['prs']} | {item['sole']} | {item['paths']} | "
                + ", ".join(f"{gate.code(sample['path'], 60)} {sample['prs']}건" for sample in item["samples"]) + " |"
                for item in report["critical_rules"][:12]]
        out += ["예로 나온 파일이 그 규칙이 겨냥한 것(인증, 결제, DB 스키마 등)이 맞는지 보세요. 낱말만 같고 뜻이 다르면 "
                "`critical_keywords`에서 그 말을 빼거나 `ignore_tokens`에 걸린 낱말을 넣어요. 건수가 많다는 것은 뺄 이유가 아니에요."]
    if report["busy_critical"]:
        out += ["", "**여러 PR이 조금씩 고치는 민감 파일**"]
        out += [f"- {gate.code(item['path'], 70)}: PR {item['prs']}건, 그중 {item['sole']}건은 이 파일 하나 때문에 critical "
                f"(한 번에 고친 줄의 중앙값 {item['median_lines']}줄)" for item in report["busy_critical"]]
        out += ["일상적인 변경(테스트 추가, 버전 표기 등)이 매번 이 파일을 건드린다는 뜻일 수 있어요. 규칙을 빼지 말고, "
                "그 변경이 이 파일을 건드리지 않아도 되게 저장소 구조를 바꿀 수 있는지 보세요"
                "(예: 워크플로가 테스트 목록을 직접 적는 대신 목록 파일이나 탐색 규칙을 읽게)."]
    if report["feedback"]:
        out += ["", "**사람이 등급이 틀렸다고 표시한 PR**"]
        out += [f"- #{item['number']} {item['title']} · 지금 설정에서 `{item['tier']}` · " + ", ".join(f"`{name}`" for name in item["labels"])
                + (f" · {item['why'][0]}" if item["why"] else "") for item in report["feedback"]]
        out += ["`gate:too-strict`가 같은 규칙에 모이면 그 규칙을 좁힐 후보이고, `gate:too-loose`는 그 PR이 건드린 파일을 "
                "`critical`이나 `review`에 넣을 후보예요. PR의 코멘트에서 이유를 읽고 정하세요. 표시 한두 건으로 규칙을 풀지는 않아요."]
    if report["declared"]:
        out += ["", "**작성자가 민감하다고 표시했는데 민감 경로에는 없던 PR**"]
        out += [f"- #{item['number']} {item['title']} · " + ", ".join(gate.code(text, 50) for text in item["declared"][:2])
                + " · " + ", ".join(gate.code(path, 60) for path in item["paths"]) for item in report["declared"]]
        out += ["경로 규칙이 이름만으로는 알아보지 못한 민감 코드예요. 이 파일들을 `critical`(또는 `review`)에 넣을지 보세요."]
    if report["review_blockers"]:
        reviewed = report["tiers"]["review"]["prs"]
        out += ["", f"**review {reviewed}건을 auto에서 막은 것** (한 PR에 여럿일 수 있어요)"]
        out += [f"- {kind}: {count}건" for kind, count in report["review_blockers"]]
    if report["lanes"]:
        out += ["", "**조건부 허용(`safe_with_tests`)에 넣었다면 auto가 됐을 PR**", "",
                "| 넣을 곳 | auto가 될 PR | 그중 머지 뒤에 손본 것 |", "| --- | --- | --- |"]
        out += [f"| `{item['globs'][0]}` | {item['auto']} | {bad_note(item['bad'], item['maybe'])} |" for item in report["lanes"]]
        top = report["lane_ceiling"]
        if top and len(top["globs"]) > 1:
            out.append(f"| 허용 목록 밖 폴더 전부 ({len(top['globs'])}곳) | {top['auto']} | {bad_note(top['bad'], top['maybe'])} |")
        out += [f"조건을 채운 PR만 센 거예요: 테스트가 함께 늘었고(새 테스트 파일은 `paths.discovered_tests` 안일 때만), 테스트를 뺀 "
                f"코드가 {cfg.limits['with_tests_max_lines']}줄 이하이고, 테스트 추가 줄을 뺀 전체가 {cfg.limits['auto_max_lines']}줄 "
                f"이하(빼기 전은 {cfg.limits['large_lines']}줄 이하)이고, 민감 파일이 없어요. 여러 폴더를 함께 건드린 PR은 그 폴더들이 "
                "모두 들어가야 넘어오니 '전부' 줄이 상한이에요. 넓은 폴더는 그 아래 폴더도 따로 셌어요(좁게 열 후보). "
                "넣기 전에 그 폴더가 무엇을 하는지, 그 테스트를 CI가 실제로 돌리는지, 손본 PR이 무엇이었는지 직접 확인하세요."]
    for bot in report["bots"]:
        if bot["bot_only"] and not bot["in_auto_bots"]:
            out += ["", f"**{bot['author']}의 PR {bot['prs']}건 중 {bot['bot_only']}건은 커밋이 전부 봇의 것**",
                    "건드린 파일: " + ", ".join(gate.code(path, 60) for path in bot["paths"]),
                    "이 파일들은 민감 경로라 지금은 전부 critical이에요. 봇의 버전 올림을 CI에 맡기려면 "
                    "`authors.auto_bots`에 봇을, `paths.bot_updates`에 위 경로를 적고 `--compare`로 확인하세요."]
    if report["prs"] < 20:
        out += ["", f"PR이 {report['prs']}건뿐이라 비율을 믿기 어려워요. 등급 조정 근거로 쓰기엔 부족해요."]
    if cycle:
        if cycle.get("review_state"):  # 보정 기준 시각은 이 폴더의 REVIEW.md에 있는 보정 표식에서 왔다
            out += ["", REVIEW_STATE[cycle["review_state"]]]
        if cycle["mark"]:
            out += ["", "결과를 검토하고 사용자가 확정한 뒤에만 REVIEW.md의 보정 표식을 이 줄로 바꿔요(설정을 유지할 때도):",
                    cycle["mark"]]
        else:
            out += ["", checkout_warning(cycle["checkout"]) + " 그래서 보정 완료 표식을 내지 않았어요. "
                    "기본 브랜치의 최신 커밋에서 다시 돌리면 나와요."]
    return "\n".join(out)


def render_compare(before, after, cfg, other):
    """같은 PR에 두 설정을 적용한 결과. 무엇이 사람 눈을 거치지 않게 되는지 PR 단위로 보인다."""
    total = before["prs"] or 1
    out = [f"## 설정 비교: {before['repo']} · 머지된 PR {before['prs']}건", "",
           f"- 지금: {cfg.source}", f"- 후보: {other.source}", "",
           "| 등급 | 지금 | 후보 | 후보: 되돌려짐 | 후보: 후속 수정이 가리킴 | 후보: 같은 파일 곧 수정(어림) |",
           "| --- | --- | --- | --- | --- | --- |"]
    for tier in gate.TIERS:
        old, new = before["tiers"][tier], after["tiers"][tier]
        out.append(f"| {gate.TIERS[tier][0]} {tier} | {old['prs']} ({old['prs'] * 100 // total}%) "
                   f"| {new['prs']} ({new['prs'] * 100 // total}%) | {new['reverted']} | {new['named']} | {new['fixed_soon']} |")
    was = {row["number"]: row["tier"] for row in before["rows"]}
    moved = defaultdict(list)
    for row in after["rows"]:
        if was[row["number"]] != row["tier"]:
            moved[(was[row["number"]], row["tier"])].append(row)

    def lines(rows):
        return [f"- #{row['number']} {row['title'][:70]} · {row['lines']}줄 · {row['author']}"
                + after_merge(row)
                for row in rows[:40]] + ([f"- 외 {len(rows) - 40}건"] if len(rows) > 40 else [])

    to_auto = [row for (old, new), rows in moved.items() if new == "auto" for row in rows]
    out += ["", f"**후보 설정에서 새로 auto가 되는 PR: {len(to_auto)}건**"]
    out += lines(to_auto) or ["- 없음"]
    if to_auto:
        out.append("이 PR들은 사람이 보지 않고 머지됐을 거예요. 목록을 사용자에게 그대로 보이고, 그래도 되는지 사용자가 정해요.")
    for (old, new), rows in sorted(moved.items()):
        if new == "auto":
            continue
        risky = [row["number"] for row in rows if row["reverted_by"] or row["named_by"]]
        maybe = [row["number"] for row in rows if row["fixed_by"] and row["number"] not in risky]
        out += ["", f"**{old} → {new}: {len(rows)}건** (머지 뒤에 손본 것 {bad_note(risky, maybe)})"]
        out += lines(rows) if (old, new) == ("auto", "review") or len(rows) <= 8 else []
    return "\n".join(out)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("learn", help="리뷰 댓글과 수정 커밋에서 규칙·hotspot 후보를 모은다")
    one.add_argument("--repo", required=True, help="OWNER/REPO")
    one.add_argument("--git", type=Path, help="로컬 checkout 경로 (수정·되돌림 커밋을 본다)")
    one.add_argument("--days", type=int, default=180)
    one.add_argument("--max-comments", type=int, default=1000)
    one.add_argument("--out", type=Path, default=Path("review-candidates.json"))
    two = sub.add_parser("audit", help="머지된 PR에 지금 설정을 적용해 본다 (백테스트)")
    two.add_argument("--repo", required=True)
    two.add_argument("--config", type=Path, help="기본값: .github/pr-risk-gate/config.toml")
    two.add_argument("--days", type=int, help="일반 백테스트 기간 (기본 90)")
    two.add_argument("--max", type=int, help="일반 백테스트 최대 PR 수 (기본 200)")
    two.add_argument("--calibrate", action="store_true", help="기본 브랜치의 설정과 정확한 보정 기간으로 전체 백테스트")
    two.add_argument("--git", type=Path, default=Path("."),
                     help="최신 기본 브랜치를 받아 둔 저장소 루트 (그 안의 REVIEW.md에서 보정 표식을 읽는다)")
    two.add_argument("--fix-days", type=int, default=7)
    two.add_argument("--json", action="store_true")
    two.add_argument("--prs", type=Path, help="받은 PR을 이 파일에 두고 다음부터 다시 받지 않는다 (설정을 바꿔 가며 볼 때)")
    two.add_argument("--compare", type=Path, help="후보 설정 파일. 같은 PR에 두 설정을 적용해 달라지는 PR을 보인다")
    three = sub.add_parser("upkeep", help="밀린 일을 본다: REVIEW.md로 옮기지 않은 교훈, 설정을 바꾼 뒤 지난 시간")
    three.add_argument("--repo", help="OWNER/REPO. 생략하면 --git 폴더의 origin에서 읽는다")
    three.add_argument("--git", type=Path, default=Path("."), help="최신 기본 브랜치를 받아 둔 폴더 (그 안의 REVIEW.md에서 어디까지 검토했는지 읽는다)")
    three.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "upkeep":
            report = upkeep(args.repo or origin_repo(args.git), args.git)
            print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render_upkeep(report))
        elif args.action == "learn":
            data = learn(args.repo, args.days, args.git, args.max_comments)
            args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"리뷰 댓글 {data['review_comments']}개(폴더 {len(data['review_areas'])}곳), "
                  f"수정·되돌림 커밋 {len(data['fix_commits'])}개, hotspot 후보 {len(data['hotspot_candidates'])}개, "
                  f"PR에 적힌 규칙 후보 {len(data['lessons'])}개 → {args.out}")
        elif args.calibrate:
            if any(value is not None for value in (args.config, args.days, args.max, args.prs, args.compare)):
                raise gate.GateError("--calibrate는 --config, --days, --max, --prs, --compare와 함께 쓰지 않아요.")
            report, cfg = calibrate(args.repo, args.git, args.fix_days)
            print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render_audit(report, cfg))
        else:
            cfg = gate.load_config(args.config or Path(CONFIG_PATH))
            days = 90 if args.days is None else args.days
            limit = 200 if args.max is None else args.max
            prs = cached_prs(args.repo, days, limit, args.prs)
            report = audit(args.repo, days, limit, cfg, args.fix_days, prs)
            if args.compare:
                if not args.compare.is_file():
                    raise gate.GateError(f"후보 설정 파일이 없어요: {args.compare}")
                other = gate.load_config(args.compare)
                after = audit(args.repo, days, limit, other, args.fix_days, prs)
                print(json.dumps({"before": report, "after": after}, ensure_ascii=False, indent=2) if args.json
                      else render_compare(report, after, cfg, other))
            else:
                print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render_audit(report, cfg))
    except gate.GateError as error:
        print(f"pr-risk-gate: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
