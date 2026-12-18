# 기대 출력(`cpp/tests/results`) 운영 방침

[포크 CI와 캐시 운영](KG_CI.md) · [로컬 테스트 실행기](KG_LOCAL_TESTS.md) · [루트 탐색 재사용](KG_ROOT_REUSE.md) · [2026-10 검토 기록](KG_REVIEW_FINDINGS.md)

`cpp/tests/results`는 테스트 스크립트(`cpp/runcmdtests.sh`, `cpp/runsearchtests*.sh`)와
`katago runoutputtests`, `katago runtests`가 만드는 출력을 커밋해 둔 것입니다. 이 문서는 포크가
그 파일들을 누구의 값으로 두고, 무엇을 어디서 비교하는지 정합니다. 결정은 2026-12-06에
했습니다(맨 아래 "결정 기록").

## 누구의 값인가

| 무엇 | 값의 출처 | 포크가 하는 일 |
| --- | --- | --- |
| 업스트림이 가진 파일 대부분 | 업스트림 관리자 장비의 RTX A5000 CUDA, `BUILD_DISTRIBUTED=1` 빌드 | 고치지 않습니다. 업스트림 병합 때 업스트림 것을 그대로 받습니다 |
| 업스트림 파일 가운데 포크 코드가 NN 수치와 무관하게 바꾸는 줄 | 포크 | 그 줄만 고칩니다. 예: `runOutputTests.txt`의 포크 테스트 부분 |
| 포크가 만든 fixture | Eigen 백엔드 | 새 파일로 두고 Eigen 출력을 커밋합니다. CI가 Eigen으로 다시 만들어 비교합니다. NN 수치는 러너의 컴파일러와 컴파일 대상에 따라 끝자리가 움직이므로 허용 오차 안에서, 나머지는 바이트까지 같아야 합니다 |

업스트림은 출력을 CI에서 비교하지 않고, 관리자가 장비나 드라이버를 바꿀 때마다 통째로
다시 만듭니다(`b5677eba` 27개, `83a3dd25` 98개, `fb2680eb` 80개). 포크가 이 값을 다른 GPU로
다시 만들면 병합할 때마다 충돌하고 매번 다시 만들어야 합니다. 그래서 업스트림 파일은
업스트림 값 그대로 둡니다. **RTX 4090 같은 다른 GPU나 Eigen 출력으로 업스트림 파일을
덮어쓰지 않습니다.**

NN 수치가 GPU마다 조금씩 다르면 탐색이 근소한 갈림길에서 다른 수를 고르고, 그 뒤 PV와 방문
수가 달라집니다. 이 차이는 같은 장비에서 몇 번을 돌려도 똑같이 나오는 결정적인 차이이고,
끝자리 허용 오차로는 흡수되지 않습니다. 업스트림 `52df93bf`를 RTX 4090에서 돌리면
`runcmdtests.sh` 결과 가운데 71개가 업스트림 자신의 커밋본과 다르고, 그중 38개는 수·PV·방문
수까지 다릅니다. 업스트림이 그 파일들 대부분을 마지막으로 만든 커밋(`fd0723fd`)을 RTX 4090에서
돌려도 같은 차이가 나옵니다. 낡은 기대값이 아니라 GPU 차이라는 뜻입니다.

## 무엇을 어디서 비교하는가

| 대상 | 어디서 | 방법 |
| --- | --- | --- |
| `runOutputTests.txt` | CI (`Root tree reuse`의 Eigen job) | `katago runoutputtests` stdout을 규칙 파일로 비교합니다. NN이 없는 테스트라 Eigen과 CUDA 출력이 같습니다 |
| `bookhtml/` | CI (같은 job) | 폴더를 비운 뒤 `runoutputtests`가 다시 쓰게 하고, git이 바뀌었거나 지워졌다고 보는 파일을 규칙 파일로 비교합니다(`--git-changes`). 더는 쓰지 않는 커밋된 페이지는 지워진 것으로 나와 실패합니다. 이미 쓰지 않는 업스트림 페이지 16개는 규칙 `upstream.orphan-bookhtml-files`가 뺍니다(아래 "알려진 낡은 부분") |
| 포크 fixture (규칙 파일의 `eigen_ci_fixtures`) | CI (같은 job) | `runcmdtests.sh`의 해당 줄을 그대로 돌린 뒤 같은 방식으로 비교합니다. NN 수치를 찍는 4개 파일만 허용 오차를 둡니다(아래 "Eigen 수치의 끝자리"). 그 밖의 규칙은 CI 환경에서 이 출력들에 걸리지 않아야 하고, `python/test_kg_expected_outputs.py`가 그것을 확인합니다 |
| NN 값에 좌우되는 업스트림 파일 | 로컬, 같은 장비 | 변경 전(base)과 후(head)를 같은 cmake 설정으로 빌드해 두 출력을 비교합니다. 커밋본과는 비교하지 않습니다. [로컬 테스트 실행기](KG_LOCAL_TESTS.md)의 `pair`가 두 빌드를 같이 돌리고 이 규칙 파일로 비교합니다 |
| b18·b28·b40 모델이 필요한 파일 | 모델이 있을 때만 | `cpp/models/`는 저장소에 없습니다. 모델이 없으면 건너뜁니다 |

CI job의 단계는 `.github/workflows/kg-root-reuse.yml`의 "Check committed outputs that do not depend
on the GPU"입니다. `scripts/test_ci_policy.py`는 그 단계가 빠지거나 실패해도 job이 통과하게 바뀌지
않았는지 확인합니다. 주석이 아닌 명령을 읽고, `run-fixtures`와 비교 명령의 인자, 실패 분기의
`exit 1`, `continue-on-error`·`if`·셸 설정이 없는지, bookhtml을 `runoutputtests` 전에 비우는지를 봅니다.

원본 차이(`git diff`, `git status`)는 `root-reuse-proof` 산출물에 남습니다. 다만 단계는 `bash -e`로
돌고 `run-fixtures`가 먼저이므로, `run-fixtures`가 실패하면(fixture 명령이 0이 아닌 값으로 끝나거나
`runcmdtests.sh`·규칙 파일을 읽지 못하면) 두 파일이 만들어지지 않습니다. 그때 근거는 job 로그에
있습니다. 정상 실행에서도 `git status`에는 bookhtml 페이지 16개가 지워진 것으로 나옵니다(위 표).

## Eigen 수치의 끝자리

같은 소스를 Eigen으로 빌드해도 NN 출력의 끝자리는 컴파일러와 컴파일 대상에 따라 달라집니다.
PR #62의 첫 CI 실행(GitHub Actions run 47639174087, 러너 이미지 ubuntu-26.04 20261129.15,
GCC 15.2.0, Eigen 3.4.0-5)에서 포크 fixture 가운데 NN 수치를 찍는 4개 파일이 커밋본(Ubuntu 24.04,
GCC 13.3, Eigen 3.4.0-4, i7-14700KF)과 끝자리에서 달랐습니다. 가장 큰 차이는 `rawLead`
41.2187004와 41.2187157(1.5e-5)이었습니다. NN을 쓰지 않는 fixture와 `runOutputTests.txt`는
바이트까지 같았습니다.

원인을 가르려고 같은 소스를 로컬에서 컴파일 대상과 Eigen의 L1 캐시 크기만 바꿔 네 번
빌드했습니다(GCC 13.3).

| 빌드 | 커밋본과 | 러너 값과 |
| --- | --- | --- |
| 기본 대상(x86-64, SSE2) | 같음 | 숫자의 약 절반이 다름, 최대 1.5e-5 |
| 기본 대상, L1 32 KiB로 고정 | 같음(위 빌드와 비트까지 같음) | 위와 같음 |
| `-march=x86-64-v3`(AVX2, FMA) | 다름 | `outofturnhandicap` 두 파일은 같음. 나머지 두 파일은 숫자의 9%가 마지막 자리 1단위(1e-7)만 다름 |
| `-march=x86-64-v3`, L1 32 KiB로 고정 | 다름 | 위와 같음(위 빌드와 비트까지 같음) |

- 주된 원인은 컴파일 대상입니다. FMA는 곱셈과 덧셈을 한 번만 반올림하므로 끝자리가 달라집니다.
  러너의 Ubuntu 26.04는 `amd64v3` 패키지 저장소를 쓰고, 그 GCC가 따로 지정하지 않아도 AVX2·FMA
  코드를 내는 것으로 보입니다. 러너에서 직접 확인하지는 않았고, v3 빌드가 러너 값을 그대로
  재현한 데서 추정합니다.
- Eigen이 실행할 때 CPU에서 읽는 L1 캐시 크기(이 PC 48 KiB, 흔한 서버 CPU 32 KiB)는 이 모델의
  결과를 바꾸지 않았습니다.
- 남은 1e-7 차이는 GCC 13과 15의 코드 생성이나 C 라이브러리 수학 함수의 차이로 보입니다. GCC 15를
  설치하지 않아 확인하지 않았습니다.
- Eigen 백엔드는 스레드 풀을 쓰지 않으므로(`cpp/neuralnet/eigenbackend.cpp`의 `EIGEN_USE_THREADS`가
  꺼져 있음) 스레드 수는 원인이 아닙니다.

CI의 컴파일 대상을 고정하면 큰 차이는 없앨 수 있지만, 컴파일러나 C 라이브러리 판이 바뀌면 끝자리는
다시 움직이고, 러너 이미지는 GitHub가 바꿉니다. 러너 값을 다시 커밋해도 다음 이미지 변경 때 같은
실패가 납니다. 그래서 커밋본은 그대로 두고, 이 4개 파일에만 허용 오차를 둡니다(규칙
`toolchain.eigen-float-rounding`).

- 소수점이나 지수가 있는 수는 `abs_tol + rel_tol × max(|a|, |b|)`만큼까지 달라도 됩니다. `rel_tol`은
  1e-4, `abs_tol`은 1e-5입니다. 마지막 자리가 소수 둘째 자리이거나 그보다 작은 수에는 마지막 자리
  1단위를 더 허용해, 반올림 경계 양쪽에 찍힌 값(`17.60c`와 `17.61c`)을 같게 봅니다.
- 소수 첫째 자리까지만 찍힌 수(`"komi":7.5`, 탐색 요약의 `(+43.7 L +39.5)`)에는 그 1단위를 주지
  않습니다. 부동소수 오차보다 훨씬 거칠게 찍힌 수라 마지막 자리가 바뀌면 실제 변화로 봅니다. 러너에서
  본 오차(최대 1.5e-5)로 이런 수가 반올림 경계를 넘을 확률은 수 하나에 대략 3e-4입니다(추정).
- 정수(수 번호, 방문 수, NN 행 수), 좌표, 해시, `NAN`, 줄 수와 그 밖의 글자는 그대로 같아야 합니다.
  지수는 소문자 `e`만, 그리고 뒤에 글자나 `.`가 이어지지 않을 때만 지수로 봅니다. KataGo는 지수를
  소문자로, 해시를 대문자 16진(`Global::uint64ToHexString`)으로 찍으므로, 해시 `100000E5F0`의
  앞부분은 1e10이 아니라 정수 100000으로 읽혀 그대로 비교됩니다. 표기만 바뀐 같은 값(`0.5`와
  `5e-1`)은 같게 봅니다.
- 러너의 차이와 위 네 빌드의 차이는 모두 허용 오차의 11%를 넘지 않았습니다. 2026-12-07에 소수 첫째
  자리 규칙을 넣고 `-march=x86-64-v3` 빌드와 러너 차이로 다시 재도 같았습니다. 차이는 모두 소수
  여섯째 자리 이상까지 찍힌 수에 있었습니다. 이 fixture가 지키는 변화, 예를 들어
  `whiteHandicapBonus`를 바꿀 때 `rawLead`가 39.4995에서 41.2187로 움직이는 차이는 허용 오차의 약
  400배입니다.
- 같은 장비의 두 빌드를 비교하는 `base-vs-head`에서는 같은 비트가 나와야 하므로 허용 오차를 둘 수
  없습니다. 규칙 파일에 그렇게 쓰면 비교 도구가 규칙 파일을 거부합니다.

## 규칙 파일과 비교 도구

달라도 되는 줄과 파일은 `cpp/tests/kg_expected_output_rules.json`에 근거와 함께 적습니다.
`python/kg_expected_outputs.py`가 이 파일을 읽어 비교하고, `python/test_kg_expected_outputs.py`는
규칙 파일이 이름으로 가리키는 파일이 모두 있는지까지 확인합니다. 파일 이름을 바꾸거나 지우면
규칙 파일도 같이 고쳐야 CI가 통과합니다. 커밋하지 않는 출력은 `.gitignore`가 가리킵니다. 이름이면
`.gitignore`에 그 이름이 있어야 하고, glob이면 `.gitignore`가 통째로 무시하는 폴더(`cpp/<폴더>/*`)
아래여야 하며 그 폴더에서 `!`로 다시 넣는 파일(커밋되어 비교되는 파일)과는 맞지 않아야 합니다.

비교 방식(`modes`)은 셋입니다.

- `vs-committed`: 다시 만든 출력과 커밋본을 비교합니다.
- `base-vs-head`: 같은 장비·같은 설정에서 변경 전후 출력을 비교합니다.
- `base-vs-head-cross-machine`: 변경 전 출력을 다른 장비나 드라이버에서 가져온 경우입니다. GPU 이름과, Eigen이 아닌 백엔드에서는 NN 카운터를 가립니다.

| 규칙 | 하는 일 |
| --- | --- |
| `nondet.*` | 같은 바이너리로 두 번 돌려도 바뀌는 것(match 대국, match 검사의 로그와 기보, batched NN 오차, 무작위 시드, 다중 스레드 배치 수, Eigen nnreference 로그의 서버 스레드 시작 줄 순서)을 빼거나 지웁니다 |
| `env.gpu-name`, `env.nn-counters` | 장비 이름과 NN 평가 횟수를 가립니다. NN 평가 횟수는 Eigen에서는 가리지 않습니다. 포크 fixture가 Eigen 출력이고 Eigen에서는 이 횟수가 그대로 나오기 때문입니다(`analysis/outofturnhandicap.txt.stderr`의 13줄). Eigen으로 다시 만든 업스트림 출력 가운데 이 마스크 덕에 통과하던 것은 없었습니다 |
| `env.cuda-graphs-startup` | CUDA 빌드의 그래프 시작 줄을 커밋본 비교에서 가립니다. v1.19.0부터 FP16 핸들은 compute capability 8.6 GPU에서만 그래프를 기본으로 끕니다. 커밋본은 업스트림 RTX A5000(8.6)의 출력이라 "not using CUDA graphs"이고, 다른 GPU는 "using CUDA graphs … up to 128"을 찍습니다. A5000에서는 가리지 않고, `base-vs-head`에서도 가리지 않습니다. GPU마다 이 줄이 맞는지는 `runcudaopttests.sh`가 봅니다 |
| `build.distributed-*` | `BUILD_DISTRIBUTED=0` 빌드에서 안 나오는 1줄(`runOutputTests.txt`)과 `cmd/contribute_help.stdout`을 다룹니다 |
| `models.require-big-models` | 로컬 실행 기록에서 모델이 없어 해당 명령을 생략한 것으로 확인된 파일만 건너뜁니다 |
| `upstream.orphan-v100-files`, `upstream.orphan-bookhtml-files` | 어느 스크립트도 만들지 않는 2018년 V100 파일 4개와, `runoutputtests`가 더는 쓰지 않는 업스트림 book 페이지 16개를 비교하지 않습니다 |
| `backend.eigen-canonical-fixtures` | Eigen이 아닌 백엔드에서는 포크 fixture를 커밋본과 비교하지 않습니다 |
| `toolchain.eigen-float-rounding` | Eigen으로 다시 만든 포크 fixture 4개의 NN 수치가 끝자리에서 달라도 되게 합니다(위 "Eigen 수치의 끝자리") |
| `gpu.nn-dependent-files-rtx4090`, `gpu.nn-dependent-files-eigen`, `gpu.nn-dependent-search-files-eigen` | 그 백엔드에서 커밋본과 다른 업스트림 파일을 커밋본 비교에서 뺍니다(측정한 목록). 마지막 것은 Eigen의 `runsearchtests.sh` 출력입니다 |

예:

```sh
# Eigen 빌드의 runoutputtests 출력과 커밋본 (CI와 같은 비교)
python3 python/kg_expected_outputs.py compare --mode vs-committed --backend eigen --build-distributed 0 \
  --pair tests/results/runOutputTests.txt cpp/tests/results/runOutputTests.txt out/runoutputtests.stdout

# runcmdtests.sh 결과 폴더 전체와 커밋본 (RTX 4090 CUDA 빌드)
python3 python/kg_expected_outputs.py compare --mode vs-committed --backend cuda \
  --gpu "NVIDIA GeForce RTX 4090" --build-distributed 0 --trees cpp/tests/results out/results

# 같은 장비에서 변경 전후 결과 폴더
python3 python/kg_expected_outputs.py compare --mode base-vs-head --backend cuda --trees base/results head/results

# run-fixtures 뒤, git이 바뀌었다고 보는 결과 파일과 HEAD의 커밋본 (CI와 같은 비교)
python3 python/kg_expected_outputs.py compare --mode vs-committed --backend eigen --build-distributed 0 \
  --git-changes cpp/tests/results
```

결과는 파일마다 `SAME`, `SAME-AFTER-RULES`, `SAME-WITHIN-TOLERANCE`, `SKIPPED`, `NOT-COMMITTED`,
`DIFFERENT`, `MISSING`, `UNTRACKED` 가운데 하나이고, `DIFFERENT`, `MISSING`, `UNTRACKED`가 실패입니다.
`--trees`는 커밋본이 없는 파일(`*.log` 등)을 `NOT-COMMITTED`로 알리기만 합니다. `--git-changes`는
git이 무시하는 파일은 보지 않고, 커밋되지도 무시되지도 않은 새 파일을 `UNTRACKED`로 실패시킵니다.
모델 의존 파일도 실행 기록 없이 직접 비교하면 누락을 `MISSING`으로 판정합니다. 모델이 없는 실행은
[로컬 테스트 실행기](KG_LOCAL_TESTS.md)의 `run`·`pair`·`compare`로 확인합니다.
`skip-vs-committed`는 내용 차이만 허용하며, 알려진 orphan을 제외하는 `ignore-file` 규칙은 유지합니다.

`gpu.*` 목록은 2026-12-06에 `8f1862b1`과 이 변경을 합친 트리로 한 PC에서 측정했습니다.
CUDA는 RTX 4090(WSL, CUDA 12.0, cuDNN 9.19)이고, Eigen은 Ubuntu 24.04·gcc 13.3 빌드(AVX2 없음)입니다.
`runsearchtests*.sh` 출력은 E3 1단계(`944f4423`)에서 RTX 4090으로만 쟀고, 이 변경과 그 뒤 커밋은
그 출력에 영향을 주지 않습니다. Eigen의 `runsearchtests.sh` 출력(`gpu.nn-dependent-search-files-eigen`)은
T1이 같은 Eigen 빌드 설정으로 `944f4423`(2026-12-06)과 `3a6563df`(2026-12-07,
[로컬 테스트 실행기](KG_LOCAL_TESTS.md))에서 쟀고, 두 번 모두 같은 23개가 커밋본과 달랐습니다. 다른 GPU나 다른 Eigen 빌드에서는 목록에 없는 파일도 다를 수 있습니다. 그 경우 커밋본 비교의 실패는 회귀가 아니라 목록 밖의 GPU 차이일 수
있으므로, 같은 장비의 base↔head 비교로 판단합니다.

업스트림 `f680522b`까지 병합한 뒤(PR #67, 트리 `d30e7fbe`) 같은 PC와 같은 빌드 설정에서 `gpu.*` 목록을
빼고 다시 쟀습니다. Eigen은 95개가 커밋본과 달랐고, 두 Eigen 목록(72개와 23개)과 같았습니다. RTX 4090은
86개가 달랐고 모두 목록에 있었습니다. 목록에 있던 나머지 4개(`runNNSymmetriesTestFP16.txt`,
`runSearchTestsFP16-iNHWC-cNHWC.txt`, `runSearchTestsFP16-r4-iNHWC-cNHWC.txt`, `runTinyNNTests.txt`)는 CUDA
그래프 로그 문구만 달랐습니다. 업스트림 `6d976245`이 새 문구로 다시 만든 뒤로는 커밋본과 같아서
2026-12-08에 목록에서 뺐습니다.

업스트림 `80918916`까지 병합한 뒤(U6, 2026-12-09) 같은 PC에서 병합 트리와 업스트림 `80918916`을 같은
설정으로 빌드해 core 묶음을 돌렸습니다. 두 빌드의 업스트림 결과 파일은 Eigen과 RTX 4090 모두에서 바이트까지
같았습니다(match 대국 제외). `gpu.*` 목록을 빼고 커밋본과 비교하니 목록 밖에서 다른 것은 업스트림이 새로
커밋한 결과 파일과, 업스트림 `c8a7d0c7`이 다시 만든 `gtp/basic.txt.{stderr,log}`뿐이었습니다.
- Eigen 목록에 8개를 더했습니다: `gtp/basic.txt.{stderr,log}`, `gtp/cleanupallowed.txt.log`,
  `gtp/cleanupsgf.txt.log`, `gtp/focus.txt.log`, `gtp/offturnsearch.txt.{stdout,log}`,
  `gtp/setparamserrors.txt.log`.
- RTX 4090 목록에는 그 가운데 6개를 더했습니다. `cleanupsgf.txt.log`와 `setparamserrors.txt.log`는 4090에서
  마스크 뒤 커밋본과 같았습니다.
- `gtp/humansl2.log`는 b18 모델이 있어야 만들어지므로 `models.require-big-models`에 넣었습니다.
- 업스트림이 `basic.txt`를 수 번호를 유지한 채 다시 만들었으므로(`MoveNum: 1`) 규칙
  `stale.gtp-basic-search-debug`는 지웠습니다. 이제 남는 차이는 NN 수치와 그 수치를 따라 바뀐 수뿐입니다.

업스트림 `88d4a492`까지 병합한 뒤(U8, 2026-12-14)에도 같은 PC에서 병합 트리와 업스트림 `88d4a492`를 같은
설정으로 빌드해 비교했습니다. 두 빌드의 차이는 포크 고유 출력과, 같은 빌드를 두 번 돌려도 달라지는
파일(`nondet.*`)뿐이었습니다. `gpu.*` 목록을 빼고 커밋본과 비교하니 RTX 4090은 99개, Eigen은 110개가
달랐고, 병합 전 포크 master와 비교해 늘어난 것은 업스트림이 새로 커밋한 결과 파일 7개뿐이었습니다:
`analysis/pvphaseend.txt.{log,stderr,stdout}`, `gtp/analyzemaxmoves.txt.{log,stdout}`,
`gtp/forcemaxnn_movesownership.txt.{log,stdout}`. 이 7개를 RTX 4090 목록과 Eigen 목록에 더했습니다.
기존 목록의 파일은 모두 여전히 달랐습니다.

## 포크 fixture를 추가하거나 고칠 때

1. 업스트림 입력 파일(`cpp/tests/gtp/*.txt` 등)에 명령을 덧붙이지 말고 새 입력 파일을 만듭니다.
   업스트림 파일에 덧붙이면 그 결과 파일에 A5000 값과 다른 백엔드 값이 섞입니다.
   `rawnnrestart.txt`와 `printsgfrestart.txt`는 그렇게 섞여 있던 것을 떼어 낸 것입니다.
   `cpp/runcmdtests.sh`에도 줄을 더하지 않습니다. 정리 단계가 필요한 명령(`preventCleanupPhase=false`)은
   그 설정으로 도는 업스트림 루프의 폴더 `cpp/tests/gtpcleanupallowed/`에 입력 파일로 둡니다.
2. Eigen 빌드로 결과를 만들고 `.stdout`, `.stderr`와 테스트가 쓰는 파일(`*.printsgf` 등)을
   커밋합니다. `.log`는 `.gitignore`의 `*.log`에 걸리므로 포크 fixture에서는 커밋하지 않습니다.
3. 입력 이름을 규칙 파일의 `eigen_ci_fixtures`에 넣습니다. 그러면 CI가 비교합니다. 결과에 NN
   수치(정책, 소유권, 승률, 점수 등)가 찍히면 그 결과 파일을 `toolchain.eigen-float-rounding`의
   `files`에도 넣습니다. NN 수치가 없는 결과는 넣지 않고 바이트까지 비교되게 둡니다. 업스트림
   출력을 위한 규칙(`gpu.*`, `env.*` 등)이 새 출력에 걸리면 `python/test_kg_expected_outputs.py`가
   실패합니다. 그때는 그 규칙의 범위를 좁힙니다.
4. 로컬에서 CI와 같은 비교를 하려면, Eigen으로 빌드한 뒤 저장소 루트에서
   `python3 python/kg_expected_outputs.py run-fixtures --katago <빌드>/katago`를 돌리고 위의
   `compare ... --git-changes cpp/tests/results`로 판정합니다. 원본 차이는
   `git diff -- cpp/tests/results`로 봅니다. `run-fixtures`는 추적 파일을 덮어쓰므로 작업 중인
   트리가 아니라 깨끗한 사본에서 돌립니다.
5. `cpp/tests` 아래에 SGF나 cfg를 추가·삭제·이름 변경하면 `runOutputTests.txt`의 SGF·cfg 목록도
   그에 맞게 고칩니다. `runoutputtests`가 `tests` 아래에서 찾은 SGF와 cfg를 모두 찍기 때문입니다.
   같은 입력 트리로 돌린 두 빌드는 같은 목록을 찍으므로, 그 둘의 `pair`로는 커밋된 목록의 누락을 잡지
   못합니다. 그래서 `python/test_kg_expected_outputs.py`의 `CollectedInputsTest`가 엔진 없이 커밋된
   목록을 디스크의 파일과 비교합니다. CI는 이 파일을 돌리는 Python 단위 테스트 단계에서 이 테스트도
   실행합니다.

## 업스트림을 병합할 때

- 업스트림이 바꾼 결과 파일은 업스트림 것을 받습니다. 충돌은 포크가 줄을 고친 파일
  (`runOutputTests.txt` 등)에서만 납니다. 업스트림 값을 받은 뒤
  포크의 줄을 다시 적용합니다.
- 업스트림이 `cpp/runcmdtests.sh`의 루프 줄 모양을 바꾸면 `run-fixtures`가 실패합니다. 줄을 찾지
  못해 실패하기도 하고, 찾은 줄을 실행하다 실패하기도 합니다. 예를 들어 리다이렉션을 `\` 다음 줄로
  넘기면 첫 줄만 찾아 돌리므로 katago가 `\`를 인자로 받고 `PARSE ERROR`로 끝납니다. `run-fixtures`는
  한 줄짜리 명령만 다루며, 조용히 다른 명령을 돌리지 않도록 일부러 그렇게 했습니다.
- 업스트림이 결과를 통째로 다시 만들었다면 `gpu.*` 목록을 다시 측정합니다. 측정은 규칙 파일에서
  `gpu.*` 목록을 뺀 상태로 `compare --trees`를 돌려 `DIFFERENT`로 나온 파일을 모으는 방식입니다.

## 알려진 낡은 부분

| 파일 | 원인 | 처리 |
| --- | --- | --- |
| `cmd/contribute_help.stdout`, `runOutputTests.txt`의 1줄 | 업스트림은 `BUILD_DISTRIBUTED=1`로 만듦 | 지우지 않고 규칙으로 다룹니다(지우면 병합 때 충돌 후보가 됨) |
| `runSearchTests-*-fp16.txt` 4개 | 2018년 V100 값이고 어느 스크립트도 만들지 않음 | 업스트림 소유라 그대로 둡니다 |
| `bookhtml/`의 페이지 63개 가운데 16개 | 업스트림 `95520970`(2023-09-17)이 만든 페이지인데, `518fa301`(2025-01-04)이 책 테스트를 바꾸며 새 페이지 24개만 커밋하고 이것들은 지우지 않음. 업스트림 `52df93bf`도 같은 63개와 같은 책 코드를 가짐 | 업스트림 소유라 그대로 둡니다. 규칙 `upstream.orphan-bookhtml-files`. 나머지 47개는 CI가 빈 폴더에서 다시 쓰게 해 바이트까지 비교합니다 |

## 결정 기록 (2026-12-06)

1~8번은 E3 1단계 조사(`944f4423` 기준) 뒤, 9번은 같은 날 PR #62의 첫 CI 실패 뒤 사용자가 정했습니다.

1. 기준: 업스트림 값은 유지하고(A5000), 포크는 백엔드와 무관한 어긋남만 고치며, NN에 좌우되는
   파일은 같은 장비의 base↔head 비교로 검증합니다. RTX 4090으로 전부 다시 만드는 안은 병합
   비용 때문에 택하지 않았습니다.
2. `runOutputTests.txt`에 새던 로그 6줄: 포크 테스트 세 개(`runRootReuseInvariantTests`,
   `runRootReuseFutilePruningTests`, `runRootReuseEvalCacheTests`)에 조용한 로거를 넘깁니다.
   `9fc60b77`과 같은 방식입니다.
3. `BUILD_DISTRIBUTED` 줄: 기대 출력에 남기고 규칙으로 무시합니다.
4. 포크 fixture는 Eigen 기준으로 두고 CI에서 비교합니다. 업스트림 파일에 섞여 있던 것
   (`gtp/rawnn.txt`, `gtp/printsgf.txt`의 포크 추가분)은 새 입력 파일로 떼어 냈고, 업스트림 파일은
   업스트림과 같거나(`rawnn.txt.*`) 백엔드 무관한 `PL[...]` 4줄만 다릅니다(`printsgf.txt.*`).
   업스트림 GTP 게임 기록 재설계를 병합한 뒤(U6)로는 `printsgf`가 업스트림 것이라 `printsgf.txt.*`도
   업스트림 파일 그대로입니다.
5. b18·b28·b40 모델(약 642 MB)은 지금 받지 않습니다.
6. V100 파일 4개는 그대로 둡니다.
7. `gtp/basic.txt`의 낡은 블록은 그대로 두고 커밋본 비교에서 뺍니다. 업스트림 `c8a7d0c7`이 이 블록을
   같은 수 번호로 다시 만들었으므로, U6 병합 뒤 규칙을 지우고 두 파일을 `gpu.*` 목록으로 옮겼습니다.
8. CUDA 그래프 로그 문구는 업스트림이 결과 파일을 다시 만들 때까지 규칙으로 가리기로 했습니다.
   업스트림 `6d976245`이 그 15개 파일을 새 문구로 다시 만들었으므로, 업스트림 `f680522b` 병합(PR #67)
   뒤 2026-12-08에 규칙 `stale.cuda-graph-log-wording`을 지웠습니다.
9. 포크 fixture 가운데 NN 수치를 찍는 4개 파일(`analysis/outofturnhandicap.txt.{stdout,stderr}`,
   `gtp/rawnnrestart.txt.stdout`, `gtp/set_player_to_move.txt.stdout`)은 허용 오차 안에서 비교합니다.
   `rel_tol` 1e-4, `abs_tol` 1e-5, 마지막 자리 1단위입니다(`c88f545e`). 러너의 컴파일 대상 때문에
   끝자리가 달라 첫 CI가 실패했기 때문입니다(위 "Eigen 수치의 끝자리"). 마지막 자리 1단위를 받는 수의
   범위는 그 절에 적었습니다.
