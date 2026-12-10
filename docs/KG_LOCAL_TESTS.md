# 로컬 테스트 실행기 (`python/kg_local_tests.py`)

[포크 CI와 캐시 운영](KG_CI.md) · [기대 출력](KG_EXPECTED_OUTPUTS.md) · [루트 탐색 재사용](KG_ROOT_REUSE.md) · [2026-10 검토 기록](KG_REVIEW_FINDINGS.md)

엔진 테스트 스크립트(`cpp/runoutputtests.sh`, `cpp/runcmdtests.sh`, `cpp/runnnreferencetest.sh`,
`cpp/runsearchtests*.sh`)와 `katago runtests`를 서로 독립된 단위로 나눠 동시에 돌리고, 결과를
커밋본이나 다른 빌드의 결과와 비교합니다. 비교는 [기대 출력](KG_EXPECTED_OUTPUTS.md)의 비교 도구
(`python/kg_expected_outputs.py`)와 규칙 파일(`cpp/tests/kg_expected_output_rules.json`)을 그대로
씁니다. 스크립트를 순서대로 돌리면 Eigen 한 벌이 약 37분, 기준·대상 × Eigen·CUDA 네 벌이 약
90분 걸리는데, 실행기로는 약 10분과 약 15분입니다(아래 "측정").

Linux(WSL 포함)에서만 돕니다. 작업 폴더가 심볼릭 링크를 쓰고, 잠금이 `flock`이며, katago 래퍼가
`/proc/uptime`을 읽습니다. Python 3 표준 라이브러리만 씁니다. 결정은 2026-12-07에 했습니다(맨 아래
"결정 기록").

## 무엇을 언제 돌리는가

| 바뀐 것 | 돌리는 것 | 걸리는 시간(이 PC) |
| --- | --- | --- |
| 업스트림 병합, 또는 탐색 묶음이 거치는 코드: `cpp/neuralnet/`, `cpp/search/`, `cpp/game/`, `cpp/program/`, `cpp/dataio/`, `cpp/core/`, `cpp/external/`, `cpp/tests/`(`results/`만 바뀐 경우 제외), `cpp/command/runtests.cpp`, `cpp/configs/gtp_example.cfg`, `cpp/runsearchtests*.sh` | 네 벌: 기준·대상 × Eigen·CUDA, 모든 묶음 | 약 15분 |
| 그 밖의 엔진 변경: `cpp/command/`의 다른 파일(GTP·분석 명령 등), `cpp/book/`, `cpp/distributed/`, 다른 설정 파일, 다른 테스트 스크립트 | 기본 묶음(`core`), 기준·대상 × Eigen·CUDA | 약 3분 |

- 어느 쪽인지 애매하면 네 벌을 돌립니다.
- 탐색 묶음(`runsearchtests*.sh`)은 NN·탐색 코드만 거치지 않습니다. 탐색과 NN 입력은 바둑판·규칙을
  쓰고(`cpp/search/search.h`, `cpp/neuralnet/nninputs.h`가 `cpp/game/`을 include), 탐색 테스트는 자가
  대국·NN 준비·보조 함수(`cpp/program/`의 `Play::runGame`, `Setup::initializeNNEvaluator`, `PlayUtils`),
  학습 데이터·SGF 쓰기(`cpp/dataio/`의 `TrainingDataWriter`, `WriteSgf`), 난수(`cpp/core/`의 `Rand`)를
  부릅니다(`cpp/tests/testsearch*.cpp`, `testtrainingwrite.cpp`, `tinymodel.cpp`). 테스트 인자는
  `cpp/command/runtests.cpp`가 넘기고, NN 카나리아 줄은 `cpp/configs/gtp_example.cfg`와 `cpp/external/`의
  JSON 라이브러리를 씁니다(`cpp/tests/testnnevalcanary.cpp`). 이 코드의 변경은 기본 묶음 출력이 같아도 탐색
  출력을 바꿀 수 있습니다.
- GTP·분석 명령(`cpp/command/`의 `gtp.cpp`, `analysis.cpp` 등)과 book(`cpp/book/`)은 탐색 묶음이 쓰지
  않고, 기본 묶음의 `runcmdtests.sh`, `runoutputtests`가 다룹니다.
- 탐색 출력(`runsearchtests*.sh`)과 NN 값에 좌우되는 `runcmdtests.sh` 출력은 커밋본(업스트림의
  RTX A5000 값)과 비교할 수 없습니다. 그래서 둘 다 기준 빌드와 비교합니다(`pair`). 기준은 PR의
  base 커밋을 같은 cmake 설정으로 빌드한 것입니다.
- GitHub Actions의 `Root tree reuse` job은 실행기의 단위 테스트만 돌립니다(katago 없이). 실제
  실행은 로컬에서 합니다.

## 사용법

저장소 루트에서 돌립니다. `--cpp`의 기본값은 이 저장소의 `cpp/`입니다.

```sh
# 스크립트가 만드는 단위 (katago 없이)
python3 python/kg_local_tests.py list --backend eigen
python3 python/kg_local_tests.py list --backend cuda

# 한 빌드를 돌리고 커밋본과 비교 (vs-committed)
python3 python/kg_local_tests.py run --katago build-eigen/katago

# 기본 묶음, 기준·대상 × Eigen·CUDA (그 밖의 엔진 변경)
python3 python/kg_local_tests.py pair --bundles core \
  --base base/build-eigen/katago --base base/build-cuda/katago --base-cpp base/cpp \
  --head build-eigen/katago --head build-cuda/katago

# 네 벌 (업스트림 병합, NN·탐색 변경)
python3 python/kg_local_tests.py pair \
  --base base/build-eigen/katago --base base/build-cuda/katago --base-cpp base/cpp \
  --head build-eigen/katago --head build-cuda/katago

# 이미 있는 출력 다시 비교
python3 python/kg_local_tests.py compare BASE_OUT HEAD_OUT
python3 python/kg_local_tests.py compare --committed OUT
```

- 백엔드는 `katago version`의 `Using … backend` 줄로 정합니다. 한 번의 `run`이나 `pair`에 백엔드마다
  katago를 하나씩 줍니다.
- `--base-cpp`, `--head-cpp`는 그 빌드의 소스 트리(`cpp/`)입니다. 스크립트, 테스트 입력, 설정을 그
  트리에서 읽습니다. 기준 트리는 `git worktree add`로 따로 만들어 두면 됩니다.
- `--bundles`: `core`(`runtests`, `runoutputtests.sh`, `runcmdtests.sh`, `runnnreferencetest.sh`),
  `search`(`runsearchtests.sh`), `fp16`(`runsearchtestsfp16.sh`), `limited`(`runsearchtestslimited.sh`).
  기본은 모두입니다. `--only ID,…`는 `list`가 보이는 단위 id만 돌립니다.
- 여러 사람이나 세션이 한 PC에서 무거운 실행을 나눠 쓴다면 `--lock-file`로 실행 전체 동안 잠금을
  잡습니다. 이 PC의 약속은 `--lock-file /tmp/kg-heavy-run.lock`입니다(`flock` 명령과 같은 잠금).
  기본은 잠금 없음입니다.
- CUDA 빌드가 cuDNN을 찾게 하려면 `LD_LIBRARY_PATH`를 실행기를 부르는 셸에서 정합니다. 실행기는
  환경을 그대로 넘깁니다.

### 종료 코드

| 코드 | 뜻 |
| --- | --- |
| 0 | 모두 돌았고 비교에서 설명되지 않는 차이가 없음 |
| 1 | 단위가 0이 아닌 값으로 끝남, 선언한 출력 파일을 쓰지 않음, 두 단위가 같은 파일을 씀, 소스 트리가 바뀜, 스크립트 줄을 읽지 못함, 또는 비교할 `set.json` 폴더가 하나도 없음 |
| 2 | 비교에서 규칙으로 설명되지 않는 차이(`DIFFERENT`, `MISSING`, `UNTRACKED`) |

단위가 실패해도 나머지 단위는 끝까지 돌고, 돈 것까지 비교합니다. 스크립트를 순서대로 돌리면
`bash -e` 때문에 첫 실패에서 멈추는 것과 다릅니다.

## 스크립트를 단위로 나누는 규칙

실행기는 스크립트를 고치지 않고 읽기만 합니다. 읽지 못하는 줄이 있으면 실행하지 않고 끝납니다
(종료 코드 1). 업스트림이 스크립트 모양을 바꿨다는 뜻이므로, 그 줄을 읽도록 실행기를 고칩니다.

- **줄 단위로 읽는 스크립트**: `runoutputtests.sh`, `runsearchtests.sh`, `runsearchtestsfp16.sh`,
  `runsearchtestslimited.sh`.
  - `./katago SUB ARGS… [| grep -v '…']… | tee [-a] tests/results/FILE` 한 줄이 단위 하나입니다.
    단위 id는 출력 파일 이름입니다(`runSearchTestsV8` 등). 줄 번호는 업스트림이 고칠 때마다 바뀌므로
    쓰지 않습니다.
  - `tee -a`는 같은 파일에 먼저 쓴 단위에 순서대로 붙습니다(`runsearchtests.sh`의 canary 세 줄).
  - `mkdir -p DIR`은 그 스크립트의 뒤 단위 앞에 붙습니다.
  - 모델 내려받기 블록(`( mkdir -p models; cd models/; wget -nc URL … )`)은 돌리지 않고 URL만 기록합니다.
  - shebang, `set -o pipefail`, `{`, `}`, `exit 0`, 빈 줄, 주석은 건너뜁니다. 그 밖의 줄은 읽지 못한 줄입니다.
  - 다른 줄과 명령이 같은 줄(앞에 붙는 `mkdir`까지 같은 줄)은 한 번만 돌리고 출처를 모두 기록합니다.
    `runsearchtestslimited.sh`는 지금 모든 줄이 다른 두 스크립트의 줄과 같아 따로 도는 단위가 없습니다.
  - `runoutputtests`는 `tests/results/bookhtml/`의 book 페이지도 씁니다(`cpp/tests/testbook.cpp`).
- **스크립트 전체가 한 단위**: `runcmdtests.sh`(줄끼리 파일과 순서를 나눠 씀: `rm`, `sed -i`, `mv`,
  `>>`, 고정 fifo 폴더)와 `runnnreferencetest.sh`.
  - `runcmdtests.sh`에서 `-model models/…`이나 `-human-model models/…`이 가리키는 모델이 없으면 그 줄을
    뺀 사본(`runcmdtests-kg-local.sh`)을 작업 폴더에 써서 돌리고, 뺀 줄 번호를 기록합니다. 여러 줄에
    걸친 명령(`\`로 이어진 줄)에 그런 모델이 있으면 줄을 뺄 수 없으므로 실패합니다.
- **명령 하나**: `./katago runtests`.

### Eigen에서 바꾸는 인자

NN 테스트 하위 명령의 인자는 `MODEL inputsNHWC useNHWC [SYMMETRY] useFP16`입니다(`cpp/command/runtests.cpp`).
Eigen 백엔드는 `inputsNHWC=false`와 FP16을 거절하고 `useNHWC`는 무시합니다(`cpp/neuralnet/eigenbackend.cpp`).

- `inputsNHWC=false` 줄은 `true true`로 바꿔 돌리고 "치환"으로 표시합니다. 출력 파일 이름은 그대로라
  치환된 단위는 같은 테스트의 NHWC 줄과 같은 출력을 냅니다.
- `useFP16=true` 줄은 건너뜁니다("Eigen has no FP16").
- 실행기의 표(`NN_ARGS`)에 없는 하위 명령이 `true`/`false` 인자를 받으면 실패합니다. 업스트림이 새 NN
  테스트를 더했을 때 Eigen에서 조용히 멈추지 않게 하려는 것입니다. 표에 인자 수를 더합니다.

### 모델이 없어 건너뛰는 것

`cpp/models/`는 저장소에 없고, b18·b28·b40 모델(약 642 MB)은 받지 않기로 했습니다(2026-12-06, [기대
출력](KG_EXPECTED_OUTPUTS.md)의 결정 5). 그래서 지금 아래 줄은 돌지 않고, 시간과 결정성도 재지
않았습니다. 비교에서는 규칙 `models.require-big-models`가 이 출력들을 건너뜁니다.

| 줄 | 하위 명령 | 모델 |
| --- | --- | --- |
| `runsearchtests.sh:41` | `runnnontinyboardtest` | b28 (`kata1-b28c512nbt-…`) |
| `runsearchtests.sh:50` | `runsearchtestsv9` | b40 (`kata1-b40c256-…`) |
| `runsearchtests.sh:51`, `runsearchtestsfp16.sh:26`, `runsearchtestslimited.sh:8` | `runsearchtestsv9` | b18 (`b18c384nbt-uec`) |
| `runsearchtests.sh:56` | `runnnbatchingtest` | b28 |
| `runcmdtests.sh:43,45,47,49,83` | `gtp`, `analysis` | b18 `b18c384nbt-uec`, 사람 모델 `b18c384nbt-humanv0`(어느 스크립트도 내려받지 않음). 이 줄만 빼고 돎 |

모델을 `cpp/models/`에 두면 실행기가 그 줄도 돌립니다. b28·b40은 Eigen에서 오래 걸릴 수 있어
네 벌의 시간이 늘 수 있습니다(재지 않음).

### 돌리지 않는 스크립트

`runcudaopttests.sh`, `runrocmopttests.sh`, `rungpuerrortest.sh`는 특정 백엔드의 최적화·오차 검사이고
따로 모델을 내려받습니다. 실행기 범위 밖입니다.

## 작업 폴더

단위마다 `cpp/`처럼 보이는 작업 폴더를 만들어 그 안에서 돌립니다. 스크립트가 고정 이름의 파일을
쓰거나(`tmp/nnreference_results/`, `tests/scratch`의 tiny 모델, book 임시 파일), 추적 파일을
고치거나(`bookhtml/`, `tests/models/findLatestModelTest4`의 수정 시각) 서로의 결과를 지우기 때문에,
같은 트리에서 둘 이상을 같이 돌리면 결과가 섞입니다.

- `cpp/`의 최상위 항목은 링크입니다. `tmp`, `gtp_logs`, `katago`, `.git`은 링크하지 않습니다.
- `tests/`는 실제 폴더입니다. 1 MiB 이상 파일(모델)은 링크, 그보다 작은 파일은 복사합니다.
  `runoutputtests`는 폴더 링크를 따라가지 않고(`collectFiles`), 시험 모델의 수정 시각을 바꿉니다.
- `tests/results/`는 빈 폴더로 시작하고, `runcmdtests.sh`만 커밋된 결과의 사본으로 시작합니다
  (`rm tests/results/match.txt`에 `-f`가 없음). `runoutputtests`는 커밋된 결과 가운데 SGF와 cfg만 넣고
  시작합니다. 이 명령은 `tests` 아래의 SGF와 cfg를 모두 찍으므로, 업스트림이 커밋한
  `gtp/cleanupallowed_roundtrip.sgf`도 커밋된 `runOutputTests.txt`에 있습니다.
- `./katago`는 실제 바이너리를 `exec -a "$0"`로 부르는 래퍼로, katago 프로세스마다 시작·끝·종료 코드를
  남깁니다.
- 끝나면 바뀐 파일을 출력 폴더로 옮깁니다. 성공한 단위의 작업 폴더는 지우고(`--keep-work`로 남김),
  실패한 단위의 것은 남깁니다.
- 소스 트리(`--cpp`, `--base-cpp`, `--head-cpp`)의 파일마다 수정 시각·상태 변경 시각·크기를 실행 전과
  실행 뒤에 찍어 비교합니다(`tmp/`, 출력 폴더, `.git` 제외). 생기거나 바뀌거나 지워진 파일이 있으면
  실패입니다. 시각을 시작 시각과 비교하지 않으므로, 파일 시스템 시계의 한 틱(WSL에서 약 4 ms) 안에 쓴
  파일이나 시각을 보존한 복사(`cp -p`, `tar`)도 잡힙니다.

## 동시 실행과 순서

- **풀 두 개**: Eigen 단위는 CPU 풀, 그 밖의 백엔드(CUDA 등) 단위는 GPU 풀에서 돕니다. 두 풀은 처음부터
  같이 돕니다. Eigen은 CPU가, CUDA는 GPU가 병목이라 한 풀로 섞으면 GPU를 놀리거나 CUDA가 메모리
  부족으로 실패합니다.
- **기본값**: GPU 풀 4(`--gpu-jobs`). CPU 풀(`--jobs`)은 Eigen 한 벌이면 8, 두 벌 이상이면 12이고,
  GPU 풀이 같이 돌면 `CPU 수 − GPU 풀`을 넘지 않습니다. 근거는 아래 "측정"입니다.
- **순서**: 각 풀에서 오래 걸리는 단위부터 시작합니다. 시간은 출력 폴더 옆 `durations.json`(이전
  실행의 성공한 단위 시간, 백엔드별)에서 읽고, 없으면 실행기에 적어 둔 이 PC의 측정값을 씁니다.
  기록에 없는 새 단위는 오래 걸릴 수도 있으므로 맨 앞에 둡니다.
- 무게(가중치)는 두지 않습니다. 단위의 CPU 사용은 `runnnreferencetest.sh`(1.8코어) 말고 모두 1코어
  이하였습니다. 탐색 스레드가 많아도 NN 서버 스레드 하나 앞에서 기다리기 때문입니다.

## 출력 폴더

기본은 `cpp/tmp/kg-local-tests/<UTC 시각>-<run|pair>/`입니다(`tmp`는 git이 무시). 추적 파일에는 쓰지
않습니다.

```
run.json            명령, 실행기·규칙 파일 sha256, CPU 수, 풀 크기, 순서, 잠금 대기, 시작·끝, 벽시계,
                    부하(loadavg), 소스 트리 변경, 실패 목록
units.tsv           빌드·단위마다 출처, 치환, 건너뜀 이유, 종료 코드, 초, cpu/wall, 최대 RSS
durations.json      (출력 폴더의 부모에) 백엔드별 단위 시간. 다음 실행의 순서를 정함
<backend>/          run의 한 벌. pair는 base/<backend>/, head/<backend>/
  set.json          katago 경로·sha256·version, 백엔드, GPU 이름, 소스 트리와 git HEAD, 스크립트 sha256,
                    내려받기 URL, 단위 목록과 결과
  results/          tests/results 아래에 쓴 파일 (같은 상대 경로)
  extra/            그 밖에 쓴 파일 (tmp/nnreference_results/*.log, gtp_logs/…)
  logs/<id>.sh, .stdout, .stderr, .katago.tsv
  work/<id>/        실패했거나 --keep-work일 때만 남는 작업 폴더
compare-committed.txt   run의 비교 보고
compare-base-vs-head.txt  pair의 비교 보고
```

크기: 성공한 단위의 작업 폴더를 지운 뒤 Eigen 한 벌 13 MB, CUDA 한 벌 16 MB, 네 벌 56 MB였습니다. 작업
폴더를 남기면(`--keep-work`) 한 벌에 150–200 MB가 더 듭니다.

## 비교

비교 키는 규칙 파일이 쓰는 것과 같습니다.

- 파일: `results/X`는 `tests/results/X`, `extra/X`는 `X`입니다.
- `runsearchtests*.sh` 단위의 stderr: `search-stderr:<id>`.
- 스크립트 전체가 한 단위인 것: `runcmdtests.sh:stdout`처럼 스크립트 이름.
- 나머지(`runtests`, `runOutputTests`): `runtests:stdout`, `runOutputTests:stderr`처럼 단위 id.
- 줄 단위 스크립트의 stdout은 `tee`가 쓴 결과 파일과 같아 따로 비교하지 않습니다.
- `extra/gtp_logs/`는 비교하지 않습니다. `configs/gtp_example.cfg`의 `logDir = gtp_logs` 때문에
  `runcmdtests.sh`의 `dataminesgfs`와 canary 줄이 시각과 난수로 이름 붙인 로그를 남기기 때문입니다.

비교 방식:

- **`run`(vs-committed)**: 이번 실행이 쓴 파일과, 실행한 단위가 쓰기로 선언한 파일(`bookhtml/`은
  커밋된 페이지 전체)을 커밋본과 비교합니다. 커밋본이 없는 파일은 git이 무시하면 정보로, 아니면
  "git status에 나옴"으로 알리기만 합니다(`runcmdtests.sh`가 원래 그렇게 남기는 파일들). 돌리지 않은
  단위의 커밋 파일은 개수만 알립니다.
- **`pair`(base-vs-head)**: 기준과 대상의 같은 백엔드끼리, 두 쪽 파일의 합집합을 비교합니다. 한쪽에만
  있으면 `MISSING`입니다. 두 쪽의 스크립트 sha256이 다르면 단위가 다를 수 있다고 알립니다.
- 실행한 단위의 명시적인 출력과 이미 썼다고 기록한 비교 대상 파일이 누락되면 비교 예외보다 먼저
  `MISSING`으로 실패합니다. 모델 부재 예외는 `set.json`의 해당 단위 생략 기록 또는
  `model_skipped_outputs`(생략한 runcmdtests 줄의 출력)에 근거하고, 기준·대상 각각 확인합니다.
  모델이 있어 실행한 runcmdtests 줄은 리다이렉션과 `logFile`에 명시된 출력을 선언 목록에 넣습니다.
  이전 실행 기록에 생략한 줄의 출력 목록이 없다면 해당 누락은 안전하게 실패하므로 다시 실행합니다.
  `compare`는 출력 비교만 하므로 실행 자체의 성공 여부는 `run.json`의 실패 목록도 확인합니다.
- 커밋본과 비교할 수 없는 파일(NN 값에 좌우되는 업스트림 출력)은 규칙 `gpu.*`가 vs-committed에서
  건너뜁니다. 그래서 `run`만으로는 탐색 출력을 확인하지 못하고, `pair`가 필요합니다.
- 같은 바이너리를 기준과 대상으로 준 `pair`(A/A)에서 설명되지 않는 차이가 0이어야 합니다. 실행기나
  기계, 드라이버, 컴파일러가 바뀌면 한 번 돌려 규칙이 빠지지 않았는지 확인합니다.

## 업스트림이 스크립트를 바꾸면

1. 읽지 못하는 줄이나 표에 없는 NN 하위 명령이 있으면 실행기가 실패합니다.
2. `python/test_kg_local_tests.py`는 지금 트리의 스크립트에서 단위 목록을 만들어 고정값과 비교합니다.
   CI(`Root tree reuse`)가 이 테스트를 돌리므로, 스크립트를 바꾼 병합 PR은 여기서 실패합니다. 단위가
   의도대로 바뀌었는지 `list`로 확인하고 고정값을 고칩니다.
3. 기준과 대상의 스크립트가 다르면 `compare`가 알립니다.

## 측정

이 PC: i7-14700KF(WSL에 24 vCPU), 메모리 70 GiB, RTX 4090 24 GiB, WSL Ubuntu 24.04, GCC 13.3,
CUDA 12.0, cuDNN 9.19. 빌드는 `-DCMAKE_BUILD_TYPE=Release -DNO_GIT_REVISION=1`(Eigen은 `-march` 지정 없음).

순서대로 돌린 시간(단위 단독 시간의 합, `944f4423`, 2026-12-06):

| 묶음 | Eigen | CUDA |
| --- | ---: | ---: |
| core | 161.7초 | 85.4초 |
| search | 2,083.9초 | 329.5초 |
| fp16 | 돌 수 없음 | 53.9초 |
| 한 벌 | 2,245.7초 (37.4분) | 468.7초 (7.8분) |
| 네 벌 | 5,428.8초 (90.5분) | |

- 가장 긴 단위는 Eigen `runSearchTestsV8Bin`·`runSearchTestsV8`(약 510초), `runSelfplayInitStatTests`·
  `runSelfplayInitTests`(약 310초)이고, 이 넷이 Eigen search의 79%입니다. 실행기의 벽시계 하한은 V8 한
  줄입니다.
- 지금 방식(평범한 트리에서 스크립트를 순서대로)으로 잰 katago 시간은 `3a6563df`에서 Eigen 2,454.7초(40.9분),
  CUDA 487.1초(8.1분)였습니다(2026-12-07). 단독 합보다 4–9% 깁니다.

동시 실행 수(같은 측정):

| 실행 | 동시 실행 | 벽시계 |
| --- | --- | ---: |
| Eigen 한 벌 | 2 / 4 / 8 / 30 | 1,149.8 / 622.3 / 571.6 / 581.0초 |
| CUDA 한 벌 | 2 / 4 / 8 / 16 | 358.7 / 324.1 / 335.6 / 313.9초(16은 4단위가 out of memory로 실패) |
| 네 벌 | CPU 8 / 12 / 16 + GPU 4 | 848.4 / 823.4 / 823.7초 |

- Eigen은 8개에서 포화합니다. 동시 실행이 늘면 V8 한 줄이 512초에서 570–820초로 늘어 하한이 됩니다.
- CUDA는 4개에서 GPU 사용률 92%로 포화하고, 12개 이상이 같이 돌면 `cudaSetDevice … out of memory`로
  실패했습니다.

실행기로 돌린 시간(`3a6563df`, 2026-12-07, 기본 풀 크기):

| 명령 | 단위 | 벽시계 | 가장 긴 단위 |
| --- | ---: | ---: | --- |
| `run` Eigen | 30 | 596.0초 (9.9분) | V8 595초 |
| `run` CUDA (두 번) | 42 | 445.5초 (7.4분), 369.0초 (6.2분) | V8 335초, 259초 |
| `pair --bundles core`, 네 벌 | 16 | 154.0초 (2.6분), CUDA 풀은 87.2초 | Eigen `runcmdtests` |
| `pair`, 네 벌 | 144 | 882.2초 (14.7분), CUDA 풀은 829.2초 | Eigen V8 880초 |

- 네 벌 `pair`에서 같은 바이너리를 기준과 대상으로 줬고(A/A), 비교에서 설명되지 않는 차이는 0이었습니다
  (Eigen 300파일, CUDA 324파일). 기본 묶음 `pair`도 0이었습니다.
- 이 PC의 다른 작업이 같이 돌아 위 값은 흔들립니다. 네 벌을 돌릴 때 Windows 쪽에서 백신 검사와 다른 빌드가
  1–2코어를 썼습니다. CUDA 한 벌은 같은 설정에서 324초(2026-12-06), 445.5초, 369.0초로 달랐고, 그 차이의
  원인은 찾지 못했습니다.
- 실행기의 출력은 지금 방식의 출력과 같았습니다(`3a6563df`, Eigen 257파일, CUDA 269파일, 규칙으로 설명되지
  않는 차이 0). 지금 방식은 스크립트 전체의 stderr를 한 파일로 남기므로 stderr는 비교하지 않았습니다.

## 결정 기록 (2026-12-07)

T1 1단계 측정(`944f4423`) 뒤 사용자가 정했습니다.

1. 실행기, 비교 연결, Eigen 인자 치환을 한 PR로 넣습니다(`python/kg_local_tests.py`).
2. 규칙 두 개를 이 PR에서 더합니다. Eigen nnreference 로그의 서버 스레드 시작 줄 순서
   (`nondet.eigen-thread-startup-order`)와, Eigen에서 커밋본과 다른 `runsearchtests.sh` 출력을
   커밋본 비교에서 빼는 목록(`gpu.nn-dependent-search-files-eigen`)입니다.
3. 무엇을 돌릴지는 "업스트림 병합·NN·탐색을 건드린 PR은 네 벌, 그 밖은 기본 묶음 기준+대상"입니다(위 표).
4. 동시 실행 기본값은 CPU 풀 한 벌 8·여러 벌 12, GPU 풀 4입니다.
5. b18·b28·b40 모델은 받지 않습니다. 그 줄은 재지 않은 채로 둡니다.
6. 3의 "NN·탐색을 건드린 PR"은 탐색 묶음이 거치는 코드를 바꾼 PR입니다(위 표의 폴더). 처음에는
   `cpp/neuralnet/`, `cpp/search/`만 적었고, `cpp/game/`, `cpp/program/`를 넣을지는 사용자가 T1에
   맡겼습니다. 탐색 테스트가 부르는 코드를 따라가 두 폴더와 `cpp/dataio/`, `cpp/core/` 등을 넣었습니다.
