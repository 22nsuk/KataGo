# 포크 CI와 캐시 운영

[포크 시작 안내](../README.md) · [루트 탐색 재사용](KG_ROOT_REUSE.md) · [기대 출력](KG_EXPECTED_OUTPUTS.md) · [로컬 테스트 실행기](KG_LOCAL_TESTS.md) · [Windows CUDA 번들](KG_WINDOWS_CUDA_BUNDLES.md) · [2026-10 검토 기록](KG_REVIEW_FINDINGS.md)

## 실행 범위와 비용 관리

캐시는 재사용할 입력이나 컴파일 결과를 제공할 뿐, 검증 성공을 대신하지 않습니다.
코드가 바뀌면 기존 플랫폼 빌드와 네이티브 테스트를 유지합니다. macOS 빌드는 CI에서 빼고
매일 따로 실행합니다(아래 "macOS는 CI에서 빼고 매일 따로 검사합니다"). ONNX는 2026-12-25에
재개했으며, 범위와 근거는 아래 ONNX 절에 있습니다.

| 워크플로 | 자동 실행 | 수동 실행과 검증 범위 |
| --- | --- | --- |
| CI | 모든 `master` 대상 PR와 `master` push | `plan` job이 CI 정책 테스트를 실행하고 변경 범위를 한 번 계산합니다. 그 결과로 아래 재사용 워크플로를 호출한 뒤, 항상 `ci-required`로 결과를 집계합니다. 수동 실행은 모든 검사를 선택합니다. |
| Build and Test | 문서 전용을 제외한 PR와 `master` push에서 CI가 호출합니다. | Linux·Windows의 OpenCL·ROCm 4개 빌드와 `runtests`를 실행합니다. GPU 실기 승인이 아닙니다. |
| Build and Test (macOS) | 네 시간마다 `master`에서 예약 실행합니다. `master`에서 이미 성공한 커밋은 건너뜁니다. CI는 호출하지 않습니다. | macOS OpenCL·Metal 빌드와 `runtests`, Metal 설정·배포 대상·Core ML 확인을 실행합니다. macOS 코드를 바꾸는 PR과 릴리스 소스 확인에는 수동으로 실행합니다. |
| Root tree reuse | 문서 전용을 제외한 PR와 `master` push에서 CI가 호출합니다. | Eigen 빌드, 네이티브 테스트, GPU와 무관한 기대 출력(`runOutputTests.txt`, `bookhtml/`)과 포크 fixture의 커밋본 비교([기대 출력](KG_EXPECTED_OUTPUTS.md)), [로컬 테스트 실행기](KG_LOCAL_TESTS.md)가 테스트 스크립트에서 읽는 단위 확인(katago 없이), 실제 NN 시작·재시작, 루트 재사용 GTP 6조합, 분석 출력 필터 72조합, 파라미터 명령 탐지·JSON 설정, Fox 변환, 변환 worker 제한, SGF 승패 학습 목표 및 메타데이터 오류 격리 검증을 모두 실행합니다. |
| Training data ThreadSanitizer | 학습 데이터 변환·탐색 초기화·관련 테스트 모델·빌드 및 캐시 설정 경로가 바뀐 PR에서 별도 실행합니다. | Linux Eigen TSan 빌드로 다수 worker의 지연 Search 초기화를 검사합니다. `workflow_dispatch`로도 실행할 수 있으며 `ci-required`에는 포함하지 않습니다. [검사 방법](KG_TRAINING_DATA.md#회귀검사) |
| ONNX backend build & test | C++·CI 설정 변경의 PR와 `master` push에서 CI가 호출합니다. | CPU Linux·CPU Windows·DirectML을 빌드하고 `runtests`, CPU 제공자의 실제 추론, ONNX 모델 파일 테스트를 실행합니다. OpenVINO·TensorRT는 이 워크플로를 `include_slow=true`로 수동 실행할 때만 빌드합니다. GPU 추론은 검사하지 않습니다. |
| Windows CUDA source bundles | C++·번들 스크립트·잠금 파일·CI 설정 변경 PR에서 CI가 호출합니다. | CUDA 12·13 프로필을 모두 빌드·검사합니다. `master` push는 중복 번들을 만들지 않으며, 릴리스 소스 검증은 별도로 수동 실행합니다. |
| Python board regressions | 바둑판 코드, 국면 생성기와 분석 요청 헬퍼, 학습 코드(`python/katago/train/`, `python/muon/`, `tune_training_perf.py`)와 모델 내보내기(`export_model_pytorch.py`), 학습 데이터 파일 선택(`training_data_generator.py`), `python/tests` 아래 파일, `python/katago/__init__.py`, 상위 conftest, pytest 설정 또는 CI 설정이 바뀐 PR와 `master` push에서 실행합니다. | Python 3.12와 CPU용 `torch`에서 Board 해시·캡처 undo, 두 생성기의 출력과 분석 요청 좌표, 분석 클라이언트의 EOF·예외 처리와 프로세스 정리, 학습 성능 설정과 튜닝의 판정 함수, 학습 데이터 파일의 재시작·재섞기 순서, Muon 옵티마이저의 상태 복원과 weight decay 하한, 어텐션 모델 내보내기를 검사합니다. GPU가 필요한 테스트는 실행하지 않습니다([검증과 효과 측정](#검증과-효과-측정)). |

문서 전용 판정은 루트의 Markdown, `docs/`의 Markdown, `LICENSE`, `CONTRIBUTORS`로
한정합니다. 코드 삭제·코드에서 문서로의 이름 변경·알 수 없는 파일은 빌드를 유지합니다.
일반 CI의 PR은 merge-base부터 head까지, push는 before/after 전체 차이를 읽습니다. 300개 파일
상한에 의존하지 않으며, 변경 집합이 비어 있거나 이력·이벤트를 읽을 수 없어도 빌드합니다.
일반 빌드와 검사의 자동 실행 이벤트는 `.github/workflows/ci.yml` 한 곳에서 소유합니다. 재사용 워크플로는
`workflow_call`과 `workflow_dispatch`만 유지하므로 같은 PR에서 일반 빌드를 중복 실행하지 않습니다.
PR 위험 게이트(`pr-risk-gate.yml`)와 학습 데이터 TSan(`training-data-tsan.yml`)은 별도 PR 이벤트로 실행하며,
둘 다 `ci-required`와 `master`의 필수 체크에 들지 않습니다. 위험 게이트는 빌드하지 않고 라벨과
코멘트만 남깁니다. TSan은 자체 `paths` 필터를 사용하므로 GitHub의 변경 파일 상한이 적용됩니다.
필터에 포함되지 않거나 대규모 변경에서 자동 실행되지 않았더라도 동시 초기화에 영향을 주면
수동으로 TSan을 실행해 결과를 확인합니다. 필수 체크 성공을 TSan 성공으로 대신하지 않습니다.
`scripts/ci_scope.py`가 실제 Git 변경 목록으로 선택하며, CI 설정 변경이나 불완전한 이력은
검사를 보수적으로 유지합니다. CUDA의 PR/수동 전용 정책은 유지합니다.
범위는 CI의 `plan` job에서 한 번만 계산하고, 재사용 워크플로는 다시 계산하지 않습니다.
같은 job이 `scripts/test_ci_*.py`와 `scripts/test_windows_cuda_bundle.py`를 실행합니다.
`plan`은 문서 전용 변경에서도 돌므로 이 회귀 검사는 모든 실행에서 한 번씩 돕니다.
번들 테스트 파일만 바꾼 변경은 CUDA 번들을 다시 빌드하지 않습니다.
Board 검사의 import 경로에 포함되는 `python/katago/__init__.py`도 변경 범위에 넣어,
패키지 초기화 변경만으로 Board 회귀 검사가 빠지지 않게 합니다.
Windows ROCm은 `version`과 `runtests`를 각각 필수 단계로 실행합니다.
`version`이 실패하면 작업이 실패하고 `runtests`는 실행되지 않습니다.

호출자와 다섯 재사용 워크플로 및 별도 TSan 워크플로는 서로 다른 concurrency 그룹을 사용하고,
**같은 PR의 오래된 실행만 취소**합니다. 다른 PR, `master` push,
수동 실행은 실행 ID로 분리해 서로 취소하지 않습니다. 기존 업로드 종류를 유지하면서
일반 플랫폼·ONNX 산출물의 보관은 14일로 제한합니다. root 증거와 Python board JUnit
결과와 `training-workers-tsan-proof`(실행별 로그·결과)는 7일, CUDA 산출물·증거는 14일입니다.
중요한 증거는 만료 전에 별도로 보존해야 합니다.

## 필수 체크와 병합 보호

`ci-required`는 `always()`로 실행되어 `plan`(정책 테스트와 scope 선택), Linux·Windows
일반 빌드, 선택된 엔진·ONNX·CUDA·Board 검사의 결과를 확인합니다. 선택된 검사의
실패·취소·생략, 누락된 결과, 잘못된 scope 출력은 모두 실패입니다. `false`로 명시적으로
제외한 검사만 `skipped`를 허용합니다. 이 판정은 Python 최적화 모드에서도 비활성화되지 않습니다.
ONNX는 재사용 워크플로의 실행 결과와 별도로 전달되는 `validation=passed`를 확인합니다.
재사용 워크플로의 `success`만으로 빌드·추론 성공을 인정하지 않습니다(아래 ONNX 절).

문서 전용 PR에서도 CI와 정책 검사 및 최종 체크가 실행됩니다. 따라서 경로 필터로
워크플로 전체가 생략되어 필수 체크가 영구 대기하는 문제가 없습니다. `scripts/test_ci_gate.py`는
실제 `needs` 형태의 입력으로 성공·실패·취소·정상 생략·누락과 CLI 종료 코드를 검사합니다.

저장소의 `master` 보호 설정에서는 GitHub Actions가 보고하는 `ci-required`를 필수로 지정하고,
최신 base 반영, PR을 통한 병합, 관리자에게도 규칙 적용, force push 및 브랜치 삭제 금지를
사용합니다. 개인 포크에서 본인 PR을 승인할 수 없는 상황을 피하도록 승인 리뷰 수는 0으로
두며, CI 성공과 PR 절차는 계속 요구합니다. 설정은 YAML과 별개의 GitHub 저장소 상태이므로
워크플로 파일만 추가해도 보호가 자동으로 생성되는 것은 아닙니다.

기존 PR에 새 CI 워크플로가 없는 경우에는 이 CI 변경을 먼저 병합하고 기존 PR에 최신
`master`를 반영해야 `ci-required`가 생성됩니다. 옛 커밋의 수동 실행 성공을 새 커밋의
필수 체크 대신 사용하지 않습니다.

### macOS는 CI에서 빼고 매일 따로 검사합니다

GitHub의 macOS arm64 러너가 자주 모자라, 배정받지 못한 job이 약 15분 뒤 취소됩니다. 처음에는
`ci-required`에서만 macOS를 뺐지만, 다른 검사가 모두 성공한 CI 실행이 여전히 실패로 끝났고
자동 병합도 막혔습니다. 2026년 12월 1~23일에 실패나 취소로 끝난 이 저장소와 KG-next의 CI 실행
275건 가운데 201건은 macOS 러너 미배정만이 원인이었습니다. 같은 기간 미배정 비율은 평일 18시~다음 날
9시가 77%, 평일 9~18시가 22%, 주말이 1%였습니다(한국 시간).

그래서 macOS 두 job은 `build-macos.yml`에서 따로 실행하고, PR과 `master` push는 시작하지 않습니다.

- 네 시간마다(10:47부터 하루 여섯 번, 한국 시간) `master`의 최신 커밋을 검사합니다. GitHub는 예약 실행을
  몇 시간씩 늦게 시작하므로 정확한 시각은 기대하지 않습니다. 2026년 12월 24~26일에는 낮 네 번의 예약이 하루
  두 번, 17:58~23:46(한국 시간)에 시작됐고 여섯 번 모두 러너를 받지 못했습니다. 그래서 특정 시간대에 몰지 않고
  하루에 고르게 나눕니다.
- 그 커밋으로 `master`에서 이미 성공한 job은 건너뜁니다. 태그나 다른 브랜치에서 수동으로 성공한 것은 세지
  않습니다. 그 실행은 `master`용 산출물과 캐시를 만들지 않기 때문입니다. 실패나 취소 뒤에는 다음 예약에서 다시 시도합니다.
  뒤의 시도가 성공했더라도 앞의 실제 빌드·시험 실패는 먼저 진단합니다.
- 실패하거나 취소된 실행은 이 워크플로에 실패로 남습니다. 성공으로 바꾸거나 숨기지 않습니다.
- macOS 코드(`cpp/neuralnet/metal*`, `cpp/external/katagocoreml`, `cpp/CMakeLists.txt` 등)를 바꾸는
  PR은 병합 전에 PR head에서 수동으로 실행합니다. `--ref`는 이 저장소의 브랜치와 태그만 찾습니다.
  포크 PR의 브랜치 이름을 그대로 넣으면 실행되지 않거나, 이름이 같은 이 저장소의 브랜치(예: `master`)를
  검사합니다. 포크 PR은 변경을 먼저 검토하고, head 커밋을 이 저장소의 임시 브랜치로 올려 실행합니다.

  ```sh
  gh pr view <번호> --repo 22nsuk/KataGo --json isCrossRepository,headRefName,headRefOid
  # isCrossRepository가 false일 때 (이 저장소의 브랜치)
  gh workflow run build-macos.yml --repo 22nsuk/KataGo --ref <headRefName>
  # isCrossRepository가 true일 때 (포크 PR)
  git fetch https://github.com/22nsuk/KataGo.git refs/pull/<번호>/head
  git push https://github.com/22nsuk/KataGo.git <headRefOid>:refs/heads/macos-check/pr-<번호>
  gh workflow run build-macos.yml --repo 22nsuk/KataGo --ref macos-check/pr-<번호>
  # 실행이 끝난 뒤
  gh api "repos/22nsuk/KataGo/commits/<headRefOid>/check-runs?filter=all&per_page=100" --paginate \
    --jq '.check_runs[] | select(.name == "build-macos" or .name == "build-macos-metal") | [.name, .conclusion, .head_sha, .html_url] | @tsv'
  ```

  마지막 명령은 그 커밋에서 실행된 결과만 보여 줍니다. `build-macos`와 `build-macos-metal`이 모두 있고
  `success`여야 PR head를 검증한 것입니다. PR에 새 커밋이 올라오면 다시 실행합니다. 임시 브랜치는 확인한
  뒤 지웁니다. 체크 결과는 커밋에 남습니다.

대가는 macOS에서만 나는 회귀가 병합 뒤에 드러난다는 점입니다. 러너 부족이 이어지면 하루를 넘길 수
있습니다. 릴리스 전에 macOS 결과를 확인해 보완합니다(아래 "릴리스 소스와 검증 대상").
`scripts/test_ci_policy.py`는 macOS 러너를 쓰는 job이 `build-macos.yml`에만 있고 CI가 이 워크플로를
호출하지 않는지, 예약 실행이 `master`에서 이미 성공한 job만 건너뛰는지 검사합니다.

### pr-risk-gate 자동 병합 (시험)

`.github/pr-risk-gate/config.toml`의 `mode`가 `enforce`이고 `pr-risk-gate-merge.yml`이
`master`에 있는 동안, 게이트가 `auto`로 분류한 PR은 사람의 병합 없이 `master`에 들어갑니다.
시험 운영이며, 끄는 방법은 이 절의 끝에 있습니다.

- 대상: 신뢰 작성자의 PR 가운데 문서만 바꾼 것과, 허용된 C++ 코드를 테스트와 함께 작게
  바꾼 것입니다. 기준은 `config.toml`의 `safe`·`safe_with_tests`·`limits`이며 `review`와
  `critical`은 지금처럼 사람이 병합합니다.
- 조건: 그 커밋의 검사가 모두 끝났고 실패·취소·대기가 하나도 없어야 합니다. `ci-required`보다
  좁습니다. macOS job은 PR에서 자동으로 돌지 않으므로 보통 여기에 들지 않습니다. PR 브랜치에서
  수동으로 실행했다가 실패하거나 러너를 받지 못해 취소되면, `ci-required`가 통과해도 자동 병합하지
  않습니다. 그 job만 다시 실행하거나 사람이 병합합니다.
- 독립 리뷰: 막는 리뷰가 있으면 병합하지 않습니다. 막는 리뷰는 GitHub의 변경 요청, `[P0]`~`[P2]` 지적이
  있는 자동 리뷰, 본문 맨 앞이나 맨 끝에 `<!-- gate:review block -->` 표식이 있는 리뷰입니다. `[P3]`은
  막지 않습니다. 자동 리뷰와 표식은 `config.toml`의 `authors.trusted`에 든 작성자가 쓴 것만 읽습니다.
  - 리뷰가 없는 PR은 기다리지 않고 위 조건만으로 병합합니다.
  - 자동 리뷰나 표식으로 막힌 PR은 새 커밋을 올리면 풀리고, 다시 검사 결과만 봅니다. `master`를 합친 커밋은
    세지 않습니다. 지적을 제대로 고쳤는지는 판단하지 않습니다. 변경 요청은 GitHub에서 승인하거나 철회해야
    풀립니다.
  - 막는 것은 자동 병합뿐입니다. P2는 고치지 않고 병합한 뒤 후속 작업으로 넘길 수도 있습니다. 넘겨도 되는 것은
    전부터 있었고 그 PR이 더 나쁘게 하지 않은 문제나, 드문 조건에서만 생기고 쉽게 되돌릴 수 있는 문제입니다.
    P0·P1, 그 PR 때문에 데이터 손실·비밀값 노출·기능 고장이 생기는 지적, 어느 쪽인지 분명하지 않은 지적은 먼저
    고칩니다. 넘길 때는 이슈나 후속 PR을 만들어 링크하고, CI가 통과한 뒤 사람이 직접 병합합니다.
- 보호 설정은 그대로입니다. `ci-required`, 최신 base 반영, 대화 해결 요구를 우회하지 않으므로,
  base보다 뒤처졌거나 풀리지 않은 리뷰 대화가 남은 PR의 병합 요청은 GitHub이 거절하고
  게이트 코멘트에 거절 이유와 할 일(브랜치 갱신 명령 등)이 남습니다. 게이트가 브랜치를 직접 갱신하지는
  않습니다.
- 대가: 병합은 워크플로 토큰(`GITHUB_TOKEN`)이 합니다. GitHub은 이 토큰이 만든 push로 새
  워크플로를 시작하지 않으므로, 자동 병합된 커밋에서는 `master` push CI가 돌지 않습니다.
  그 범위는 다음에 사람이 병합한 커밋의 `master` CI가 맡습니다. macOS 검사는 예약 실행이라
  영향받지 않습니다.
- 멈추기: PR 하나는 `gate:hold` 라벨을 붙입니다. 전체는 `mode`를 `observe`로 되돌리고
  `pr-risk-gate-merge.yml`을 지운 PR을 병합합니다(스킬의 `install.py --enforce off`).

## ONNX 검증

기본 실행은 CPU Linux·CPU Windows·DirectML 세 조합입니다. 각 조합은 KataGo를 빌드하고
`runtests`와 `runtinynntests`, `runonnxmodelfiletests`, `dumponnx` 왕복을 실행합니다. GitHub
러너에는 GPU가 없으므로 DirectML 조합도 **추론은 CPU 제공자로만** 검사합니다. DirectML·OpenVINO·
TensorRT의 실제 GPU 추론은 별도로 확인해야 합니다. OpenVINO·TensorRT는 ORT를 소스에서 빌드해
오래 걸리므로 `include_slow=true` 수동 실행에서만 돕니다. 그 제공자를 검증·배포하려면 해당 조합의
실행 증거를 따로 확보합니다.

`cpp/` 변경, CI 설정 변경, 수동 실행, 빈 변경 집합, 이력·이벤트 확인 실패에서 ONNX 검증이
필수입니다. 워크플로·action·잠금 파일은 CI 설정에 들어갑니다. 문서 전용 변경이나 `cpp/` 밖의
코드만 바뀐 변경에서는 실행하지 않습니다.

마지막 `ONNX validation` 작업은 세 조합이 모두 성공하고, 수동으로 고른 느린 조합도 성공했을 때만
`validation=passed`를 내보냅니다. `ci-required`는 선택된 ONNX 작업에서 정확히 이 값을 요구합니다.
하위 작업이 전부 생략되어 겉으로만 성공한 실행, 누락되거나 다른 값, 실패·취소는 모두 실패입니다.

### 고정한 ONNX Runtime

`scripts/ci_onnx_runtime.lock.json`에 배포본의 주소와 SHA-256, 설치되는 모든 파일의 SHA-256을
적었습니다. `scripts/ci_onnx_runtime.py`가 두 번 대조하고, 다르면 실패합니다.

- 새로 받은 배포본은 압축을 풀기 전에 대조합니다.
- 설치된 파일은 캐시에서 복원했든 새로 받았든 빌드마다, 캐시를 저장하기 전에 대조합니다. 파일이
  바뀌거나 빠지거나 더 있으면 실패합니다. 디렉터리 링크와 빈 디렉터리도 거부합니다. CMake가
  `include/onnxruntime` 디렉터리가 있으면 그쪽 헤더를 먼저 쓰기 때문입니다. 파일 링크는 대조한 파일을
  가리킬 때만 허용합니다(Linux의 `.so` 링크).

OpenVINO·TensorRT의 ORT는 배포본이 아니라 `ORT_REF` 커밋의 소스를 빌드하므로 이 잠금에 없습니다.
zlib·protobuf·OpenVINO 배포본도 버전만 고정하고 해시는 대조하지 않습니다.

버전을 올릴 때는 새 배포본의 출처를 확인해 잠금 파일의 `assets`를 고치고, action과 같은 구조로 푼
폴더에 `python3 scripts/ci_onnx_runtime.py --target <대상> --version <버전> --deps <폴더> --write`를
실행합니다. CI가 받은 파일로 잠금 값을 만들지 않습니다.

### 중단과 재개 기록

업스트림은 2026-11-27(한국시간)의
[`d743f217`](https://github.com/lightvector/KataGo/commit/d743f217ddc76c323f8fa46a51960b0c9ea1f662)에서
Microsoft의 저장소 조사와 `microsoft/onnxruntime` 비공개 전환을 이유로 ONNX 작업을 중단했고,
포크도 따랐습니다. 2026-12-25(한국시간)에 다음을 확인하고 재개했습니다.

- 공급자 설명: [Microsoft의 글](https://devblogs.microsoft.com/foundry/foundry-local-repository-update)에
  따르면 저장소는 12월 10일 다시 공개됐습니다. main·릴리스 브랜치, 태그, 공식 릴리스에서 무단 변경의
  증거를 찾지 못했고, 영향받은 배포물은 nightly 휠 네 개(`1.33.0.dev20261116009`, `…116010`,
  `…117018`, `…117024`)입니다. 포크는 이 휠을 쓰지 않습니다.
- 업스트림은 [`2e446b7f`](https://github.com/lightvector/KataGo/commit/2e446b7f)에서 같은 버전으로 재개했습니다.
- CPU용 1.28.0: GitHub 배포본의 라이브러리(`.so`, `.dll`, `.lib`)가 중단 전인 2026-07-25에 NuGet에 게시된
  `Microsoft.ML.OnnxRuntime` 1.28.0의 파일과 바이트까지 같습니다. 배포본에 적힌 소스 커밋은
  `da9b5e364c465de65c49d91e696cd6485270757f`입니다.
- DirectML용 `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4(2026-03-17 게시)와 `Microsoft.AI.DirectML`
  1.15.4(2024-10-28 게시): 받은 패키지가 NuGet 카탈로그의 SHA-512와 같습니다.

같은 일이 다시 생기면 세 작업을 job 수준에서 막고, `validation=passed`를 내보내지 않습니다. 중단된
검사를 성공으로 적지 않습니다. 재개할 때는 캐시 키의 `r2`를 올립니다.

## 릴리스 소스와 검증 대상

PR 실행에서 Root tree reuse는 checkout 기본값인 **시험 병합 커밋**을 검사합니다.
Windows CUDA source bundles는 `SOURCE_SHA`로 지정한 **PR head**를 빌드합니다.
Root 검사는 코드 변경이 있는 `master` push에서도 실행됩니다. CUDA 번들은 PR/수동
실행만 유지하므로, PR의 성공만으로 이후 릴리스 커밋과 배포 ZIP까지 검증됐다고 보지 않습니다.

카탈로그 승격 전에는 릴리스 소스 SHA를 고정하고, 그 커밋을 가리키는 태그 또는 브랜치
이름을 `workflow_dispatch`의 `ref`로 사용해 두 워크플로를 실행합니다. 두 실행의
`head_sha`, checkout 기록과 CUDA receipt의 `sourceCommit`이 의도한 릴리스 SHA와
일치하는지 확인하고, root 검사와 CUDA 12·13 두 프로필이 모두 성공해야 합니다.
실행 링크·probe 결과·배포 파일 해시를 함께 보존합니다. 이 릴리스 산출물 검증은
`ci-required`를 통한 소스 병합 검증과 별개이며, 병합 체크 성공으로 대신하지 않습니다.

macOS 빌드는 CI에 들지 않으므로, 같은 릴리스 소스 SHA에서 `Build and Test (macOS)`의
`build-macos`와 `build-macos-metal`도 성공해야 합니다. 그 SHA의 예약 실행에서 두 job이 성공했으면
그 실행 링크를 보존합니다. job을 건너뛴 실행도 전체는 성공으로 보이므로 job의 결과를 봅니다.
결과가 없거나 취소·실패했으면 같은 방식으로 `build-macos.yml`을 수동 실행합니다. 러너는 평일 낮이나
주말에 더 잘 배정됩니다. 실패를
알고도 릴리스하려면 그 이유를 릴리스 기록에 남깁니다.

이 성공은 GPU 추론 승인이 아닙니다. 배포할 정확한 실행 파일과 모델·설정으로
[Windows CUDA 실기 승인 범위](KG_WINDOWS_CUDA_BUNDLES.md)를 별도 검증하고,
원본 receipt의 `PENDING_HARDWARE`는 유지한 채 실기 증거를 따로 기록합니다.
한 모델·한 색·한 스레드 설정의 smoke 결과를 전체 실기 승인으로 확대하지 않습니다.

## 캐시 경계

| 캐시 | 저장 대상과 키 | 캐시가 맞아도 수행하는 작업 |
| --- | --- | --- |
| C++ 컴파일 | Linux OpenCL·macOS OpenCL/Metal·Eigen에서 `ccache`만 저장합니다. OS·아키텍처·백엔드·실제 compiler/CMake/ccache 버전 및 runner 이미지·공용 action 내용으로 구분하고 소스 SHA별로 저장합니다. 같은 namespace 안에서만 이전 캐시를 복원합니다. | CMake configure, 빌드·링크, 모든 테스트. ccache가 소스·옵션·헤더를 확인하며 compiler 내용 비교를 사용합니다. |
| Windows OpenCL 의존성 | vcpkg의 ABI별 binary archive만 저장합니다. OS·아키텍처·runner 이미지·vcpkg revision·triplet·워크플로 내용의 정확한 키를 사용합니다. | `vcpkg install`을 항상 실행해 현재 ABI에 맞는 패키지만 사용합니다. |
| Windows CUDA 다운로드 | 대상 프로필·OS·아키텍처·해당 `windows_cuda*.lock.json` 해시로 구분합니다. 압축 다운로드만 저장하며 다른 잠금 파일로의 fallback은 없습니다. | 모든 입력의 잠금 SHA-256/기재된 크기를 재검사한 뒤 새 SDK 구성, 소스 빌드, PE 검사, 네이티브 테스트, ZIP 검증을 수행합니다. |
| 기존 TheRock 의존성 | 기존 공급자별 캐시와 검증 방식을 유지합니다. | 기존 공급자 캐시에 새로운 서명·해시 보증을 추가하지 않습니다. |
| ONNX 의존성 | zlib·protobuf와 ORT를 `onnx-common-r2-`, `onnx-ort-r2-` 키로 나눠 저장합니다. 공통 키는 OS와 호스트·TensorRT 컨테이너를, ORT 키는 제공자·버전·소스 커밋을 구분합니다. 중단 전 키는 읽지 않습니다. | 배포본 ORT(CPU·DirectML)는 모든 파일을 `scripts/ci_onnx_runtime.lock.json`과 대조한 뒤 KataGo를 빌드·테스트합니다. |

CMakeCache, CMakeFiles, Ninja 상태 파일은 더 이상 공유 캐시로 복원하지 않습니다.
SDK 경로·Homebrew 경로·파일 시간 정보가 과거 runner를 가리키는 문제를 피하고,
매번 현재 환경에서 configure합니다. 실행 파일, PASS 결과, CUDA SDK 설치본과
배포 ZIP도 새 캐시의 저장 대상이 아닙니다. ccache 크기는 job당 256 MB로 제한하며,
검사를 느슨하게 하는 sloppiness 설정은 추가하지 않습니다.

## 최초 실행, 재실행, 캐시 장애

첫 실행이나 runner·도구체인·잠금 파일 변경 뒤에는 cache miss가 정상입니다.
GitHub 캐시는 ref 범위로 격리됩니다. PR에서 만든 캐시는 다른 PR이 바로 읽지 못하며,
기본 브랜치의 캐시는 후속 PR에서 사용할 수 있습니다. 일반 플랫폼 빌드와 Root 검사는
`master` push가, macOS 빌드는 `master` 예약 실행이 캐시를 채웁니다. CUDA의 여러 PR 간 재사용이 필요하면 병합 후
해당 워크플로를 `master`에서 한 번 수동 실행할 수 있습니다. 캐시를 채우기 위한
주기적 추가 빌드나 유료 저장 한도 확대는 설정하지 않습니다.

캐시는 제거·만료·저장 실패할 수 있으므로 cold build가 계속 동작해야 합니다.
CUDA 캐시가 손상돼 검증에 실패하면 빌드를 승인하지 않습니다. Actions의 Caches에서
문제 키를 삭제한 뒤 다시 실행하거나, 캐시 namespace를 올려 새로 받습니다.
손상된 입력을 자동 승인하거나 잠금 해시를 우회하는 복구 경로는 없습니다.
용량이 큰 CUDA/TheRock 다운로드와 여러 소스 SHA의 ccache가 저장 공간을 경쟁할 수
있으므로 적중률·업로드 크기·퇴출을 확인한 뒤 캐시 유지 범위를 조정합니다.

## 검증과 효과 측정

```sh
python3 -m pip install PyYAML==6.0.2
python3 -B -m unittest discover -s scripts -p 'test_ci_*.py' -v
python3 -B -m unittest discover -s scripts -p test_windows_cuda_bundle.py -v
```

변경 범위 판정은 실제 임시 Git 저장소의 수정·삭제·이름 변경·310개 이상의 파일로
검사합니다. 캐시 입력 검사는 다운로드 함수 자체에 정상/손상된 캐시를 넣어,
네트워크를 사용하지 않는 cache hit에서도 무결성 검사가 유지되는지 확인합니다.
구조 검사는 키 격리·기존 테스트 단계·ONNX의 기본 실행과 수동 opt-in·결과 집계·잠금 확인의
위치를 확인합니다. scope 계산과 이 정책 테스트가 `plan` 한 곳에서만 도는지, macOS job이 CI
밖에 있는지도 확인합니다. gate 회귀는 상태 출력 없는 ONNX 성공과 선택된 검사의
실패·취소·생략·결과 누락을 거부하고, macOS 결과가 gate 입력에 섞이면 실패하는지 검사합니다.
이 로컬 검사는 실제 플랫폼 CI 실행을 대신하지 않습니다.

Root 검사 job은 `python/test_*.py`를 이름으로 찾아 모두 실행합니다(`python/kg_python_tests.py`).
`unittest.TestCase`를 정의한 파일은 엔진 빌드 전에, `--engine`을 받는 스크립트는 빌드한 Eigen 엔진과
저장소의 테스트 모델로 실행하고 결과를 `root-reuse-proof` 아티팩트의 `python-tests/<파일 이름>`에
남깁니다. 새 테스트는 워크플로에 단계를 더하지 않아도 실행됩니다. 둘 중 어느 쪽인지 알 수 없는 파일이
있거나 찾은 테스트가 없으면 실패하며, 한 파일이 실패해도 나머지를 끝까지 실행한 뒤 실패를 모아 보고합니다.
어떤 파일이 어떻게 실행되는지는 `python3 python/kg_python_tests.py --list`로 확인합니다.

그 가운데 `python/test_katago_names.py`는 `python/` 아래 파일이 `katago.*` 모듈에서 가져오거나 부르는 이름이
그 모듈에 실제로 있는지 소스만 읽어 대조합니다. 업스트림이 지운 함수를 포크 파일이 계속 부르는 경우를
`torch` 없이 잡습니다. 판단할 수 없는 이름은 실패로 처리하지 않으며, 무엇을 검사하지 않는지는 파일의 설명에
있습니다. 이름이 있는지만 보므로 인자나 동작이 바뀐 것은 잡지 못합니다.

`python/tests`의 pytest 파일은 위와 달리 `python-board.yml`에 이름을 적어야 실행됩니다. 이 job은 CPU용 `torch`
(`2.16.0+cpu`, PyTorch 공식 휠 저장소)를 설치해, `torch`가 필요한 학습 설정·옵티마이저·모델 내보내기 테스트도 함께
돌립니다. 휠은 캐시하지 않고 매번 새로 받습니다. 14개 파일 가운데 다음 3개는 실행하지 않습니다. 관련 코드를 바꾸면
CUDA 장치와 `triton`이 있는 환경에서 `python/` 폴더의 `pytest`로 직접 돌립니다.

| 실행하지 않는 파일 | 이유 |
| --- | --- |
| `test_ddp_training_paths.py`, `test_fused_kernels.py` | CUDA 장치가 없으면 모든 테스트를 건너뜁니다. CI에서 돌리면 아무것도 검사하지 않고 성공합니다. |
| `test_export_prune_dead_ffn.py` | 테스트 5개 가운데 3개가 `triton`을 가져옵니다. CPU용 `torch`는 `triton`을 설치하지 않으며, 따로 받으면 250 MB쯤 됩니다(3.8.0 기준). |

따라서 이 job의 성공은 GPU 커널(`fused_swiglu.py`, `fused_rope.py`, `board_attention.py`)이나 여러 GPU 학습 경로를
확인한 것이 아닙니다.

건너뛰기만 한 파일을 검사한 것으로 세지 않도록, job이 pytest의 결과 기록을 `scripts/ci_pytest_skips.py`로 확인합니다.
실행 목록의 파일 가운데 실제로 돈 테스트가 하나도 없는 것이 있으면 실패합니다. 테스트가 아예 없는 파일도 여기에 듭니다.
CUDA가 없어서 뺀 두 파일도 별도 단계에서 pytest에 넣어 보고, 건너뛰지 않은 테스트가 하나라도 있으면 실패합니다. CPU에서
도는 테스트가 새로 생겼다는 뜻이므로 그 파일을 실행 목록으로 옮깁니다. 이 단계는 분류만 확인하며, 두 파일의 테스트를
검사한 것이 아닙니다.

`scripts/test_ci_policy.py`는 다음을 확인합니다.

- 모든 파일이 실행 목록이나 실행하지 않는 목록(`NOT_RUN`, 이유 포함) 가운데 한쪽에 있는지. 하위 폴더까지 pytest의 기본
  이름 규칙(`test_*.py`, `*_test.py`)으로 찾으므로, 업스트림 병합으로 새 파일이 들어오면 어느 쪽인지 정할 때까지 실패합니다.
- 실행하는 파일을 통째로 돌리는지(`--deselect`, `-k` 등으로 일부를 빼지 않음).
- 실행하는 테스트가 첫머리에서 가져오거나 프로그램으로 실행하는 `python/`의 파일이, 헬퍼와 상대 import를 거친 것까지
  `scripts/ci_scope.py`의 `BOARD_PATHS`에 있는지. 함수 안의 import와 제품 코드가 띄우는 프로그램은 따라가지 않습니다. 학습 코드(`python/katago/train/`,
  `python/muon/`)는 폴더째 범위에 넣었습니다.

NN 초기화 회귀는 실제 Eigen 모델로 `benchmarknn`의 NN 작업 스레드 1개·4개를 실행해
준비 완료와 측정 시작 장벽을 통과하는지 확인합니다. 이어 같은 `benchmark` 프로세스에서
검색 스레드 수를 1→4→2로 바꾸어 NN 작업 스레드 종료·재생성 후에도 실제 탐색이 완료되는지
검사합니다. 각 실행은 120초로 제한하며 실패·시간 초과 시 로그를 보존하고, 모두 통과한
경우에만 엔진·모델 해시를 포함한 결과를 기록합니다. 증거는 `root-reuse-proof`의
`python-tests/test_nn_startup`에 보관합니다. 이는 공통 시작·재시작 경로의 CPU 검증이며 cuDNN의
다중 GPU 초기화 문제를 실제 GPU에서 재현·해소했음을 뜻하지 않습니다.

```sh
python3 python/test_nn_startup.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output nn-startup-proof
```

분석 출력 필터 회귀는 실제 엔진으로 흑·백, `lz-analyze`·`kata-analyze`,
대칭 가지치기 켜짐·꺼짐에서 `minmoves`·`maxmoves`를 검사합니다. 최소 개수를 채우는
0방문 후보는 유지하고, 초과한 0방문 후보만 제거하며, 방문한 대칭 후보는 최소 개수를
넘더라도 유지하는지 확인합니다. 기존 `visitCapContempt = 2`로 루트의 선택 분포를 고정해
보고 시점에 따라 후보 수가 달라지는 것을 막고, 중단 응답 전까지 받은 보고서를 모두 검사합니다.

```sh
python3 python/test_gtp_analysis_filter.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output analysis-filter-proof
```

출력 디렉터리는 새 경로여야 하며, 실패해도 설정과 GTP·stderr 로그는 남습니다.
전체 검증과 정상 종료를 확인한 경우에만 엔진·모델 해시와 72개 사례를 담은
`result.json`을 기록합니다. 이 CPU 검증은 CUDA 빌드나 GPU 추론 검증을 대신하지 않습니다.

파라미터 명령 회귀는 `known_command`와 `list_commands`에서 단일·복수 파라미터
명령이 노출되는지, 미지원 명령은 `false`로 조회되는지, JSON으로 설정한 값을 복수·단일 조회로
다시 읽을 수 있는지 검사합니다. `kata-get-param-state`의 정확한 WRN/PDA 값과 설정 키
유무·문자열도 검증하며, PDA와 dynamic cap의 네 가지 설정 조합 및 indexed 키 사례를
흑·백 각각 실행해 총 12개 조합에서 복원 전후 실제 착수 검색의 PDA가 유지되는지 확인합니다.
WRN/PDA 하한·상한, 음의 0, 17자리 소수, 작은 지수 표기의 설정·변경·복원도 검사하며,
숫자는 `float.hex()`로 비교해 음의 0의 부호까지 보존하는지 확인합니다. 각 범위를 바로
벗어난 double 값 4개는 다른 유효 설정과 함께 요청해도 전체 갱신이 거부되어야 합니다.
명시적 0, GTP에서 무시되는 indexed 키, 잘못된 명령과 거부된 setter의 상태 보존도 검사합니다.
기존 probe의 프로세스 종료·로그 검증을 재사용하며,
CI의 `root-reuse-proof` 아티팩트에 `python-tests/test_gtp_parameter_commands` 결과를 함께 보관합니다.

```sh
python3 python/test_gtp_parameter_commands.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output parameter-commands-proof
```

GTP 항복 이력 회귀는 실제 엔진과 저장소의 테스트 모델로 흑·백 각각의
`resignConsecTurns`가 자신의 차례만 세는지 검사합니다. 기록에서 그 색이 둘 차례인 위치의 검색만
남기고, 차례가 아닌 색의 검색(같은 색이 연속 착수한 뒤의 검색 포함)은 기록하지도 세지도
않습니다(업스트림 `24eb2edf`). 같은 수순의 재검색은 마지막 결과 하나로 대체하고, 실제 덤 변경은 이전 이력을 지우며 동일한 덤의 재전송과 거부된
덤 명령은 이력을 보존해야 합니다. 같은 색이 연속 착수하면 항복에 필요한 최소 수순도
GTP의 실제 착수 횟수로 계산하는지 확인합니다. 또한 우세하던 쪽이 돌을 잡을 기회를 놓쳐
열세가 된 뒤에는 세 번째 연속 열세 평가에서 처음 항복해야 합니다.
접돌을 배치하거나 흑의 연속 착수로 시작한 접바둑에서는 백 차례에 흑을 검색해도
원래 접돌 수에 따른 항복 기준이 유지되고, 대국이 더 진행되면 백이 항복할 수 있어야 합니다.
`match`는 기존대로 양쪽 차례를 함께 세며 이번 검사의 대상이 아닙니다.

```sh
python3 python/test_gtp_resignation.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output resignation-proof
```

설정과 GTP·stderr 로그를 실패 시에도 보존하며, 전체 검사와 정상 종료가 확인된 뒤에만
엔진·모델 해시를 포함한 `result.json`을 기록합니다. CI의 `root-reuse-proof` 아티팩트에
`python-tests/test_gtp_resignation` 결과를 함께 보관합니다.

SGF 결과 회귀는 불완전 기보의 흑승·백승 표기가 실제 학습 목표에 반영되는지 검사합니다.
점수 기보는 다음 차례가 흑인 경우와 백인 경우를 각각 정상 흑승·백승 기보 사이에 넣어
변환합니다. 끝의 패스를 제거한 뒤에도 흑·백 검색이 모두 정상 완료되어야 하며,
한 번에 저장되는 NPZ에 앞뒤 기보와 점수 기보의 행이 빠짐없이 한 번씩 남아야 합니다.
아직 종국에 가깝지 않은 점수 기보는 정책 학습 행을 유지하되 값·TD·소유권 학습 가중치는
0이어야 합니다. 실제 Q-target이 없는 SGF에서 Q 값과 방문수를 만들지 않는지도 확인합니다.

```sh
python3 python/test_training_data_results.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output training-results-proof
```

이 검사는 기존 네이티브 CI 단계에서 실행하며, 설정·기보·프로세스 로그와 결과를
`root-reuse-proof` 아티팩트의 `python-tests/test_training_data_results`에 보관합니다.

학습 데이터 메타데이터 회귀는 정상 흑승 기보, 불량 기보, 정상 백승 기보를 순서대로
처리하고, 불량 기보를 건너뛴 뒤 두 정상 기보의 60개 행이 각각 한 번씩 NPZ에 보존되는지
확인합니다. OGS/KGS의 알 수 없거나 잘못된 `OT`, 출처별 단일 값 속성의 복수 값,
잘못된 시간·날짜를 검사하며, 정상 형식과 해당 출처에서 사용하지 않는 속성도 함께
확인합니다. 단일 worker의 지연 flush, 복수 worker의 혼합 입력, 전부 불량인 입력을
검사하고 모델 초기화 오류는 계속 전체 변환 실패로 처리되는지 확인합니다.

```sh
python3 python/test_training_data_metadata.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output training-metadata-proof
```

속도 평가는 같은 소스와 같은 도구체인의 cold/warm 실행을 비교합니다. ccache 통계,
configure/build/test 시간, cache restore/save 시간과 크기를 분리해 읽어야 합니다.
히트가 있어도 링크·테스트·SDK 압축 해제는 계속 실행되므로 전체 시간이 같은 비율로
줄어드는 것은 아닙니다. 큐 대기시간이나 runner 차이를 제외하지 않은 두 실행만으로
보장된 절감률이나 금액을 주장하지 않습니다.

## 공식 참고

- [GitHub PR의 시험 병합 ref](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#pull_request)
- [GitHub 수동 실행의 branch/tag ref](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event)
- [GitHub 캐시 범위와 동작](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching)
- [GitHub 동시 실행과 조건부 취소](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#concurrency)
- [ccache 매뉴얼](https://ccache.dev/manual/latest.html)
- [vcpkg binary caching](https://learn.microsoft.com/en-us/vcpkg/users/binarycaching)
