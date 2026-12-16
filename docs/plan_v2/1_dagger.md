# 1. DAgger를 여러 회차 돌리기

2026-11-23. 통합 계획은 [README.md](README.md)에 있다.

## 목적과 근거

F_full의 val_unseen 실패 가운데 셋은 학생이 스스로 만든 상태에서 일어난다(0번 문서의 표). 경로 이탈이 27.5%, 경로 위에서 일찍 멈춤이 21.5%, 제자리 돌기가 8.8%다. 전문가 경로 위의 상태만으로 배운 모델은 이런 상태를 본 적이 없다. DAgger는 학생이 실제로 간 상태마다 전문가의 답을 붙여 이것을 메운다(Ross et al. 2011, VLN-CE의 기준 모델도 사용).

2회차 수집(`data/dagger/round2/summary.json`)이 이 상태들을 이미 담고 있다.

- 학생이 운전한 판단이 43.5%이고, 판단의 86%가 전문가 경로 밖이다.
- 전문가가 동의하지 않는 정지가 5,627번 있었다. 학생이 멈추려 한 곳에 "여기서 멈추지 않는다"는 라벨이 붙은 셈이다. 일찍 멈춤을 직접 겨냥하는 데이터다.

1회차(L1)에서 효과가 보이지 않았던 것은 조건 탓으로 본다(design_C_review.md 5.9). 3,000 step만 학습했고, 판단의 75%를 전문가가 운전했고, 회차가 하나였다.

## 지금 코드

- `scripts/dagger_round.sh <n> <ckpt>`가 한 회차를 돈다. 전문가를 따를 확률은 β = 0.75^n이고, 5,000개 rollout을 모은 뒤 `cache_features.py`로 특징을 저장한다.
- `scripts/collect_dagger.py`는 NaVILA의 R2R 주석에서 에피소드를 고른다. 검증 장면은 뺀다. 전문가가 동의하지 않는 정지는 실행하지 않는다.
- 학습은 `scripts/train.py --extra dagger<n> data/dagger/round<n>/annotations.json`으로 회차를 더한다. `--pose`면 `lightnav/data.py`의 `rollout_poses`가 `episodes.jsonl`의 `run`으로 위치를 다시 만든다.
- **문제:** 수집기가 학생에게 위치를 보내지 않는다(`collect_dagger.py`의 `agent(q, frames, slots, "")`). F_full 계열이 운전하면 위치를 모르는 채로 운전하게 된다. 이는 0번의 `POSE=off`와 같은 조건이고, 학습과 주행의 입력이 어긋난다.

## 구현

1. **수집기가 위치를 보낸다.** `rollout`에 실행한 저수준 행동 목록을 두고, 판단마다 `lightnav.pose.dead_reckoning`으로 프레임별 위치를 만든다. 고른 프레임의 위치를 `poses=`로 넘긴다. `eval_vlnce.py`의 `run_episode`가 하는 것과 같다.
   - 테스트: 한 rollout에서 수집기가 보낸 위치와 `rollout_poses`가 학습 때 만드는 위치가 같아야 한다(차이 0).
2. **판단마다 목표까지의 측지 거리와 위치를 기록한다.** 행에 `dist`와 `pos`를 더한다. 3번(진행도 라벨)과 4번(보상)이 쓴다. 1·2회차는 3번 문서의 재생 스크립트로 채운다.
3. **`config.json`에 학생이 위치를 받았는지 적는다.** 학생 서버의 `/health`가 이미 `"pose"`를 돌려준다.
4. **PC 학습은 `local_experiment.sh`에 F_full의 인자를 덧붙여 돌린다.** 이 스크립트의 기본 인자는 D 설정(`--grids 2 1`, 위치 없음)이다. 뒤에 준 인자가 앞의 것을 덮어쓰므로 새 스크립트는 필요 없다. 나머지 인자(`--tags 10 5 --mirror 0.5 --match_frac 0.2 --match_synth 0.25 --contrast 1.0 --freeze_vision`)는 F_full의 실행 기록(`runs/F_full/run.json`)과 같다.
   ```
   INIT=runs/F_full/last STEPS=6000 SEEN=400 BASE=F_full nohup bash scripts/local_experiment.sh V2a \
       --grids 2 2 --pose --teacher runs/teacher --teacher_agree_only \
       --extra dagger1 data/dagger/round1/annotations.json --extra dagger2 data/dagger/round2/annotations.json \
       --keep_every 3000 > logs/V2a.log 2>&1 &
   ```
   - 배치: PC는 `--batch 8 --grad_accum 8`이다(서버는 16 × 4). 한 step의 표본 수는 64로 같다.
   - 첫 실행 전에 20 step만 돌려 속도와 메모리를 잰다. D 설정은 3.0 s/step이었고, F_full 설정은 아직 재지 않았다.
5. **적응형 β (2026-11-24 구현).** `collect_dagger.py --alpha 0.5`(회차 스크립트는 `ALPHA=0.5`)면 결정마다 β = 1 − α^(t/T)다. t는 지금까지의 저수준 걸음 수, T는 NaVILA 에피소드의 걸음 수다.
   - 출발할 때 β = 0이라 학생이 운전하고, T 걸음에서 0.5, 2T에서 0.75로 전문가가 넘겨받는다. 출발 직후 이탈(val_unseen 15.5%)이 생기는 곳에 라벨이 붙는다.
   - 근거: Efficient-VLN(arXiv 2512.10310) 표 4. DAgger 없음 45.9, 고정 β 0.75 50.7, 0.5 54.8, 0.25 59.5, 적응형 60.8. rollout도 128에서 82걸음으로 짧았다. v2(8B)에서는 고정 60.3, 적응형 67.8이다.
   - 판단마다 그때의 β를 `beta`로 기록한다. 회차는 시작한 규칙을 유지한다(`config.json`의 `beta`·`alpha` 확인).
   - 테스트: `tests/test_dagger.py`의 `test_the_adaptive_beta_lets_the_student_start_and_the_expert_take_over`.
6. **각 회차의 순서.**

| 회차 | 운전하는 모델 | β (전문가 확률) | 학습 | 비고 |
|---|---|---|---|---|
| 2 (수집 끝) | L1 | 0.5625 | V2a: F_full에서, R2R + DAgger 1·2, 6,000 step | 서버에서 멈춘 2단계를 PC에서 대신 |
| 3 | V2a | 적응형, α 0.5 (고정이면 0.4219) | V2b: V2a에서, + DAgger 3 | 2번 문서의 EnvDrop 에피소드를 절반 섞을 수 있음 |
| 4 이후 | 직전 모델 | 0.3164 … | 직전 모델에서, + 새 회차 | 오르지 않으면 멈춤 |

- 회차마다 에피소드는 seed = 회차 번호로 새로 뽑는다. 앞 회차와 같은 에피소드가 나와도 학생이 다르므로 상태가 다르다.
- 교사 라벨은 PC에서 만들 수 없다. NaVILA 한 벌이 약 23 GB라 16 GB GPU에 들어가지 않는다. 새 회차의 행은 정답 라벨만 쓴다(`TeacherStore`는 라벨이 없는 행을 정답 라벨로 학습한다).
- 서버에서 교사 라벨을 붙일 계획이 없으면 `DELETE_FRAMES=1`로 프레임을 지운다. 회차당 디스크가 약 13 GB에서 약 5.5 GB로 준다.
- 서버의 `runs/teacher_dagger2`(2회차 교사 라벨, 수십 MB로 추정)를 내려받으면 V2a에서 2회차 행에도 증류를 쓸 수 있다. 이것은 학습이 아니라 내려받기만 하는 일이다.

## 준비물

- **R2R 특징:** PC에는 10,819개 중 2,415개만 있다(`data/features/siglip2_g2/r2r`). `bash scripts/build_r2r_features.sh`로 나머지를 만든다. 스크립트 주석 기준으로 전체가 약 4.5시간이므로 남은 8,404개는 약 3.5시간으로 추정한다. 디스크는 약 6.6 GB를 쓴다(지금 2,415개에 1.9 GB). 서버의 R2R 특징을 내려받아도 된다.
- **RxR:** PC에는 RxR 특징이 없다. F_full이 이미 RxR을 봤으므로 V2a부터는 RxR 없이 이어서 학습한다. L0은 R2R만으로 R2R 주행이 올랐다(5.9절).

## 비용 (PC, 한 회차)

| 일 | 시간 | 근거 |
|---|---|---|
| 수집과 특징 저장, 5,000개 | 약 5.5시간 | 2회차 실측 11:32 → 16:53 |
| 학습 6,000 step | 6~8시간 (추정) | D 설정 3.0 s/step 실측에 32 토큰과 위치를 더한 추정, 구현 4에서 잰다 |
| val_seen 400 주행 | 약 45분 | F_full 실측 5.2 s/개 |

수집과 학습은 같은 GPU를 다 쓰므로 차례로만 돈다. 한 회차는 약 하루다.

## 판정

- 회차마다 직전 모델과 val_seen 400에서 짝 비교한다. SR 차이가 +2.4(1 SE) 이상이고 SPL이 떨어지지 않으면 채택하고 다음 회차로 간다.
- `failure_types.py`로 실패 유형을 함께 본다. 경로 이탈과 일찍 멈춤이 줄어야 DAgger가 의도대로 작동한 것이다.
- 두 회차 연속 오르지 않으면 DAgger를 멈추고 3·4번으로 간다.

## 위험

- **R2R 원래 경로의 비중이 줄어든다.** 회차가 쌓이면 학습 행에서 DAgger가 늘어난다. L1에서 본 문제다. R2R을 회차마다 0.5 epoch 넘게 보도록 step 수를 정하거나, 출처별 표본 비율을 정하는 인자를 더한다.
- **RxR에서 배운 것을 잊을 수 있다.** R2R 평가에는 영향이 작을 것으로 추정하지만, 서버가 돌아오면 RxR을 다시 섞는다.
- **β가 낮아지면 rollout이 길어진다.** 학생이 헤매면 판단 수가 늘어 수집 시간이 늘 수 있다.
