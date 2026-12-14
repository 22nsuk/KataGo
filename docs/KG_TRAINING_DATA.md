# SGF 학습 데이터 변환

`katago writetrainingdata`는 SGF 파일을 병렬 처리합니다. 변환용 config에서 다음과 같이
worker 수의 상한을 지정할 수 있습니다.

```ini
numWorkerThreads = 4
```

기존 명령의 `-override-config "numWorkerThreads=4"`로도 지정할 수 있습니다.
허용 범위는 1–1024이며, 생략하면 기존 대량 변환의 상한인 64를 유지합니다.
범위 밖 값이나 정수가 아닌 값은 NN 초기화 전에 오류 코드 1로 종료합니다.
유효 worker 수는 다음 세 값의 최솟값입니다.

- 설정한 `numWorkerThreads`(기본 64)
- 수집된 SGF 파일 수
- `-max-files-to-load`로 제한한 파일 수

예를 들어 4 workers를 요청해도 파일이 2개면 2개만 만들고, 파일 제한이 1이면 1개만
만듭니다. 이 수는 NN 초기화의 예상 동시 평가 수와 SGF 작업 실행에 적용됩니다. 각 worker의 검색 스레드는
기존처럼 1개입니다. 시작 로그에는 처리 대상 수와 유효·설정 worker 수가 기록됩니다.

각 worker는 난수 생성기를 먼저 만들고, 계가 결과를 검증할 때 처음으로 `Search`를 만듭니다.
출력 버퍼는 필터와 `-keep-prob`를 통과한 첫 행을 기록할 때 할당합니다. 두 객체는 이후
기보에서도 재사용합니다. 예를 들어 기보 64개 중 한 개만 학습 행을 만들면 버퍼는 한 개만
할당합니다. 변환이 끝나면 로그의 `Worker allocations`에서 실제로 사용한 탐색 객체와
버퍼 수를 확인할 수 있습니다. 마지막 저장에는 남은 행이 있는 버퍼 수만큼 최대 8개
스레드를 사용합니다.

파일 수는 SGF 내용의 적합성·제외 조건을 검사하기 전의 수입니다. 입력이 없거나
`-max-files-to-load 0`이면 NN 모델과 worker 자원을 초기화하지 않고 정상 종료하며,
로그의 총 행 수는 0이고 NPZ는 만들지 않습니다. 따라서 이 경우에는 모델을 열지 않습니다.
기존처럼 NPZ가 이미 들어 있는 출력 디렉터리는 사용하지 않습니다.

`nnMaxBatchSize`는 worker 수를 조절하지 않습니다. NN 백엔드의 배치 정책과 명시적인
NN 서버 스레드 설정은 그대로 적용되며, worker 설정이 이 값들을 강제로 덮어쓰지는 않습니다.

## 메모리 용량과 성능 해석

파일 저장 여부는 기보 하나를 처리한 뒤 판단합니다. 따라서 새 기보를 시작할 때 버퍼에는
최대 `maxApproxRowsPerTrainFile - 1`행이 남아 있습니다. 여기에 기보 한 개가 추가할 수
있는 최대 행 수를 더해 버퍼 용량을 정합니다. 전체 입력의 최대 행 수가 더 작으면 그 값을
사용합니다. 시작 로그의 `Training buffer capacity per writer`에서 용량을 확인할 수 있습니다.

예를 들어 `dataBoardLen=19`이면 기보당 최대 581수와 끝내기 최대 102수를 합쳐 683행입니다.
`maxApproxRowsPerTrainFile=10000`일 때 버퍼 하나의 최대 용량은 10,682행입니다.

| 조건 | 버퍼당 행 수 | 출력 버퍼 요청 용량 합계 |
| --- | ---: | ---: |
| 입력 한 개, 버퍼 한 개 | 683 | 5.5 MiB |
| 입력 16개 이상, 버퍼 4개 | 10,682 | 344.2 MiB |
| 입력 64개 이상, 버퍼 64개 | 10,682 | 5.38 GiB |

계산에는 배열 헤더와 임시 unpack 배열을 포함했습니다. 실제 상주 메모리(RSS)는 기록한
행 수와 메모리 할당 방식에 따라 달라지며 모델, NN 캐시, 탐색, 압축에도 메모리가 필요합니다.

이 명령의 단일 스레드 탐색은 노드 테이블과 하위 트리 가치 편향 테이블을 각각 256개
구간으로 나눕니다. 이 값은 동시 접근을 제어하는 잠금과 맵 개수를 정하며, 저장할 노드 수나
`-max-visits`를 제한하지 않습니다. 다른 명령의 탐색 기본값은 유지합니다.

worker 수는 자원 사용량을 조절하는 설정입니다. 처리량 향상은 보장하지 않으며,
하드웨어·모델·입력 기보를 고정한 별도 측정이 필요합니다. 병렬 처리와 난수 사용 때문에
worker 수를 바꾸면 출력 파일명, 파일 분할, 행 순서 및 난수 표본이 달라질 수 있습니다.
기존 SGF 필터와 파일 제한의 의미는 유지합니다.

### 19×19 변환 측정 예시

포크 `57050e61`과 지연 할당·탐색 테이블 축소·버퍼 용량 조정을 함께 적용한 빌드를
비교했습니다. Ubuntu 24.04 WSL에서 i7-14700KF, GCC 13.3, Eigen Release AVX2,
`b1c6nbt.bin.gz`를 사용했습니다. 각 빌드를 한 번 예열한 뒤 실행 순서를 번갈아 바꿔
5회씩 측정했습니다. 표는 `/usr/bin/time`으로 측정한 전체 프로세스의 경과 시간과 최대
RSS의 중앙값입니다.

| 합성 Fox 기보 | 출력 행 | 시간 전 → 후 | 최대 RSS 전 → 후 |
| --- | ---: | ---: | ---: |
| 1개, 결과 미상 | 100 | 40 → 40 ms | 26 → 17 MiB |
| 64개 중 58개 제외 | 600 | 260 → 70 ms | 568 → 47 MiB |
| 64개, 모두 결과 미상 | 6,400 | 400 → 220 ms | 805 → 285 MiB |
| 64개, 모두 점수 결과 검증 | 6,400 | 510 → 250 ms | 1,185 → 342 MiB |

19×19 양쪽 가장자리에 흑백이 각각 5열×10행을 채우는 동일한 100수 기보를 반복했습니다.
일본식 규칙과 덤 6.5를 사용하고 제외할 기보만 `HA[1]`로 설정했습니다. 점수 결과
`RE[B+1.5]`는 30 visits, 나머지 `RE[?]`는 2 visits로 실행했습니다. worker 상한 64,
`maxApproxRowsPerTrainFile=10000`, `nnMaxBatchSize=8`, `nnCacheSizePowerOfTwo=10`,
`nnRandomize=false`, `-keep-prob 1`로 고정했습니다. 매번 제외 사유와 행 수를 확인하고,
행 순서를 무시한 현재 수 정책과 `globalTargetsNC`의 24·26·27·35·47·51번 열을 함께
비교했습니다. 작은 모델과 반복 기보를 사용한 결과이므로 실제 기보 모음이나 GPU의 처리량을
예측하는 데는 한계가 있습니다.

## 회귀검사

시간 설정의 숫자·형식·범위 파싱 오류는 해당 기보를 `BadTimeControl`로 집계하고
건너뜁니다. 날짜 파싱 오류는 `GameBadDate`로 집계합니다. GoGoD의 날짜 보정과
연도를 찾을 수 없을 때의 기존 `GameDateParsing` 분류는 유지합니다. 로그에는 오류가
발생한 파일과 이유가 기록되고, 나머지 기보는 계속 변환되며 이미 버퍼에 쌓인 정상 행도
저장됩니다. 이 처리는 시간·날짜 파싱 오류에 한정하며 모델 로딩·검색·출력 저장 오류를
정상적인 기보 제외로 바꾸지 않습니다.

```sh
python3 python/test_training_data_metadata.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output training-metadata-proof
```

Fox·OGS·KGS·Go4Go·GoGoD에서 정상 기보 → 오류 기보 → 정상 기보 순서를 고정해
검사합니다. 오류 전후의 흑승·백승 기보가 실제 NPZ에 각각 한 번씩 보존되는지, 제외
사유와 처리 건수가 맞는지 검증합니다. 정상 시간 형식과 GoGoD 날짜 보정, 오류 기보만
있는 입력, 복수 worker의 혼합 입력 및 모델 로딩 실패도 검사합니다.

```sh
python3 python/test_training_data_workers.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output training-workers-proof
```

Eigen CPU 빌드로 실제 변환을 실행합니다. 기본값, 1·2 workers, 파일 수보다 큰 설정,
설정 상한, 파일 제한, 빈 입력, 제한 0 및 잘못된 설정을 검사합니다. NN 서버 스레드 로그와
실제로 생성된 worker 수, 처리 건수, NPZ 행 수 및 임시 파일 정리를 확인합니다.
입력이 없는 두 사례는 존재하지 않는 모델 경로로 실행해 NN 로딩을 생략하는지 검증합니다.
모두 제외된 입력, 한 기보만 통과한 입력, `-keep-prob 0`으로 탐색만 수행한 경우,
중간 저장 후 버퍼를 재사용하는 경우, 매 기보마다 저장하는 경우에는 할당 수와 저장된
파일 수도 검사합니다. 일반 병렬 검사는 실제 일한 worker가 한 개여도 정상으로 보며,
탐색·버퍼 할당 수가 일치하는지와 저장 결과를 확인합니다. 9×9의 161수 기보와
162수 초과 기보로 수순 제한 및 파일 수·저장 임계값에 따른 용량 상한을 검사합니다.
끝내기 회귀검사는 저장 임계값 바로 아래에서 실제 끝내기 행까지 같은 NPZ에 기록하는지
확인합니다.

동시 초기화는 일반 회귀검사와 별도로 Linux의 ThreadSanitizer(TSan) 빌드에서 확인합니다.
예를 들어 GCC와 Eigen, zlib, libzip, Ninja가 설치된 환경에서 다음과 같이 실행합니다.

```sh
cmake -S cpp -B build-eigen-tsan -G Ninja -DUSE_BACKEND=EIGEN \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build-eigen-tsan --parallel 2
python3 python/test_training_data_workers.py --engine build-eigen-tsan/katago \
  --model cpp/tests/models/b1c6nbt.bin.gz \
  --output training-workers-tsan-proof --tsan-parallel
```

TSan 모드는 계가 기보 8개를 최대 8 worker로 처리하고 행은 기록하지 않습니다.
엔진의 TSan 심볼을 확인하고 첫 sanitizer 오류를 실패로 처리합니다. 실제 Search를
만든 worker가 두 개 이상인 실행만 통과 증거로 인정합니다. 한 worker만 처리했다면
최대 세 번의 실행 중 참여가 부족한 경우만 다시 시도하며, sanitizer 오류와 엔진 실패는
다시 시도해 숨기지 않습니다. 여러 worker의 실제 참여를 확인하지만 특정 스레드
인터리빙이나 모든 경합의 부재를 보장하지는 않습니다. 실행 기록은 각 시도와
`result.json`에 남습니다.

승패 목표 회귀검사는 다음 명령으로 실행합니다.

```sh
python3 python/test_training_data_results.py --engine build-eigen/katago \
  --model cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
  --output training-results-proof
```

`RE[B+]`와 `RE[W+]`는 점수를 생략한 흑승·백승입니다. Fox·OGS 기보, 소문자·공백 정규화,
기존 수순 누락 표기를 포함한 8개 사례에서 실제 NPZ의 240개 행을 읽고, 각 수의 착수자
관점에서 승패 목표와 학습 가중치를 검증합니다. 기존 Fox 검사의 행 수·빈 Q 목표 검사도
함께 적용합니다.

이전 버전은 `RE[W+]`를 흑승으로 처리했습니다. 해당 기보를 포함해 생성한 학습 데이터는
수정된 엔진으로 다시 변환해야 합니다. 이미 저장된 NPZ를 자동으로 수정하지는 않습니다.
