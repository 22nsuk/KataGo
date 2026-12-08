# REVIEW.md

이 저장소의 변경을 리뷰할 때 지킬 규칙이에요. 일반 원칙이 아니라 **이 저장소에서만 통하는 것**을 적어요.
코드만 읽어서는 알 수 없는 것, 전에 실제로 문제가 됐던 것이 여기 들어가요.

## 규칙

<!-- 한 줄에 규칙 하나. 근거(리뷰 댓글, 커밋, 장애 기록 링크)가 없는 규칙은 넣지 않아요.
- **R-01** · `경로` · 지킬 것 · 확인: 명령 또는 파일:줄 · 근거: 링크
-->

- **R-01** · `cpp/tests/results/**` · 업스트림이 가진 기대 출력을 RTX 4090 같은 다른 GPU나 Eigen 출력으로 덮어쓰지 않아요. 업스트림 값(RTX A5000 CUDA)은 그대로 두고 NN 값과 무관한 줄만 고쳐요. NN 값에 좌우되는 파일은 같은 장비에서 변경 전후를 비교해 확인하고, Eigen 출력은 포크가 새 파일로 만든 fixture에만 커밋해요 · 확인: `docs/KG_EXPECTED_OUTPUTS.md`의 "누구의 값인가"·"무엇을 어디서 비교하는가" 표 · 근거: [#62](https://github.com/22nsuk/KataGo/pull/62), 같은 문서의 결정 기록 1·4
- **R-02** · `cpp/tests` 아래 SGF·cfg · 추가·삭제·이름 변경하면 `cpp/tests/results/runOutputTests.txt`의 SGF·cfg 목록도 고쳐요. `runoutputtests`가 `tests` 아래 파일을 모두 찍는데, 같은 트리로 돌린 두 빌드는 같은 목록을 찍어서 둘을 비교해서는 누락이 보이지 않아요 · 확인: `python3 -m unittest discover -s python -p test_kg_expected_outputs.py`(`CollectedInputsTest`) · 근거: [#70](https://github.com/22nsuk/KataGo/pull/70)의 첫 CI 실패([run 47888819929](https://github.com/22nsuk/KataGo/actions/runs/47888819929)), [#75](https://github.com/22nsuk/KataGo/pull/75)
- **R-03** · `cpp/search/**` · Eigen에서 돌린 `runsearchtestsv8`·`runsearchtestsv9`를 근거로 들면 NHWC(`true true false`)로 돌린 결과인지 봐요. `cpp/runsearchtests.sh`의 v8·v9 줄은 모두 NCHW(`false false false`)라 Eigen에서는 탐색 전에 멈추고(`cpp/neuralnet/eigenbackend.cpp`의 `inputsUseNHWC = false unsupported`), 변경 전후가 똑같이 멈추니 출력은 같게 나와요. CI는 이 테스트를 돌리지 않아요 · 확인: `python/kg_local_tests.py`의 `run`·`pair`가 이 줄을 NHWC로 바꿔 돌려요(`docs/KG_LOCAL_TESTS.md`의 "Eigen에서 바꾸는 인자") · 근거: [#59](https://github.com/22nsuk/KataGo/pull/59)의 Verification

## 검사

<!-- 리뷰 전에 돌릴 명령. .github/pr-risk-gate/config.toml의 checks.commands와 같게 유지해요. -->

## 리뷰하지 않는 것

<!-- 린터와 CI가 이미 잡는 것(포매팅, import 순서 등). 리뷰어가 시간을 쓰지 않게 적어 둬요. -->
