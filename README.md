# 프로브 없는 초점면 예측 제어 — 단일 변형거울 반평면 다크홀

지상 망원경으로 외계행성을 직접 찍을 때, 대기의 위상 오차를 완벽하게 보정해도 **섬광(밝기 얼룩)** 때문에 별빛이 남습니다.
이 저장소는 변형거울(DM) 1장으로 시야의 오른쪽 절반만 어둡게 만들어 그 바닥을 넘는 실시간 AI 제어기를, 미분 가능한 광학 시뮬레이터에서 학습하고 평가한 코드와 결과입니다.
KSEF 중등부(물리·천문) 연구용이며, 모든 결과는 시뮬레이션입니다.

영문 제목: *Probe-Free Predictive Complex Electric-Field Control for Real-Time Atmospheric Scintillation Suppression in a Single-DM Half-Plane Dark Hole*

## 결과 요약

테스트 에피소드 50개 × 200 ms, 메인 조건(D = 4 m, λ = 1.65 μm, 제트기류 12 km, 1 kHz, 지연 2프레임). AI 모델은 학습 시드 3개의 평균 ± 표준편차입니다.

| ID | Phase RMS (rad / nm) | Strehl | C_right | C_left | Exoplanet SNR (1e-4 / 3e-5) | Inference (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| M0 보정 없음 | 2.680 / 704 | 0.037 | 1.19e-3 | 1.19e-3 | −0.1 / −0.1 | 해당 없음 |
| M1 적분 제어기 | 0.275 / 72 | 0.920 | 3.32e-5 | 3.06e-5 | 3.0 / 1.1 | 해당 없음 |
| M2 위상 오라클 (지연 0) | 0.153 / 40 | 0.971 | 8.16e-6 | 8.19e-6 | 19.1 / 6.1 | 해당 없음 |
| M3 AI-위상 MSE | 0.205 / 54 | 0.952 | (1.27 ± 0.01)e-5 | (1.26 ± 0.00)e-5 | 16.9 ± 0.3 / 5.3 ± 0.1 | 0.37 |
| M4 AI-전방향 DH | 0.212 / 56 | 0.949 | (1.08 ± 0.01)e-5 | (1.08 ± 0.01)e-5 | 22.5 ± 0.7 / 6.7 ± 0.1 | 0.46 |
| M5a AI-반평면 (동공 밝기) | 0.227 / 60 | 0.943 | (4.28 ± 0.01)e-6 | (3.08 ± 0.01)e-5 | 64.8 ± 0.1 / 18.1 ± 0.0 | 0.40 |
| **M5b AI-반평면 (초점면, 제안)** | 0.221 / 58 | 0.946 | **(4.55 ± 0.06)e-6** | (3.07 ± 0.01)e-5 | 63.4 ± 0.8 / 18.1 ± 0.2 | 0.46 |
| M6 AI-반평면 (기울기만) | 0.223 / 59 | 0.945 | (5.91 ± 0.02)e-6 | (2.99 ± 0.05)e-5 | 32.6 ± 1.6 / 9.6 ± 0.5 | 0.37 |
| 보너스 M5c: 2단계 초점면 전용 (seed 0) | 0.226 / 59 | 0.944 | 6.23e-6 | 4.64e-5 | 45.0 / 13.2 | 0.83 |

C_right, C_left는 우측(관측)·좌측(희생) 반평면의 평균 대비이고, SNR은 +6 λ/D에 넣은 가상 행성의 200 ms 검출 신호 대 잡음비입니다. Inference는 Batch 1 제어 한 스텝의 시간(CUDA 그래프, 스텝별 중앙값)입니다.

- **제안 모델 M5b는 지연 0인 위상 오라클 M2보다 우측 대비가 1.8배 낮습니다** (4.55e-6 대 8.16e-6). 별보다 3만 배 어두운 행성의 검출 SNR은 3배입니다(18.1 대 6.1).
- 그 대가로 좌측 반평면은 우측보다 6.8배 밝습니다(3.07e-5).
- M5b의 위상 RMS(58 nm)는 M2(40 nm)보다 큽니다. 파면이 더 평평하다고 다크홀이 더 어두운 것은 아닙니다.
- 비공통경로수차(NCPA) 25 nm가 있어도 M5b는 4.65e-6을 유지합니다. 동공 밝기를 쓰는 M5a는 1.13e-5, M2는 1.54e-5입니다.
- 제트기류 고도를 0에서 15 km로 올리면 M2는 15배 나빠지고 M5b는 4.4–4.8e-6에 머뭅니다. 약 8.5 km에서 순위가 뒤집힙니다.
- 보너스 M5c는 파면센서 입력 없이 초점면 영상만으로 M3의 잔차를 2배 줄여 M2를 넘었습니다(6.23e-6, seed 하나).

스윕 전체 표는 `reports/checkpoint3.md`에 있습니다.

## 그림

| 그림 | 내용 |
|:--|:--|
| `figs/fig1_error_budget.png` | 오차 예산 지도: 섬광이 병목이 되는 조건 |
| `figs/fig2_pipeline.png` | 전체 파이프라인 도식 |
| `figs/fig3_focal_images.png` | 모델별 초점면 영상 (같은 컬러바, 행성 주입) |
| `figs/fig4_paradox.png` | 위상 RMS 대 다크홀 대비, 좌우 비대칭, NCPA 비교, 반경 곡선 |
| `figs/fig5_sweeps.png` | 고도·대역폭·광자 수·boiling·풍속·풍향 급변 스윕 |
| `figs/fig6_closed_loop.mp4` (`.gif`) | 200 ms 폐루프 동작 비교 영상 |

## 저장소 구조

| 경로 | 내용 |
|:--|:--|
| `src/optics.py` | 광학 시뮬레이터: 2층 대기, 프레넬 전파, DM, SH-WFS, charge-4 vortex 코로나그래프, NCPA |
| `src/loop.py` | 폐루프 엔진 (2프레임 지연, 측정, 지표 집계) |
| `src/baselines.py` | M0, M1, M2와 오라클(정적·인과적 반평면 한계) |
| `src/model.py` | ConvGRU 제어기와 초점면↔동공 정렬, 프로브 없는 전기장 추정기 |
| `src/train.py` | 폐루프 BPTT 학습 |
| `src/evaluate.py` | 본 평가, 행성 SNR, 스윕, 추론 시간 |
| `src/deploy.py` | 실시간 경로 (제어 한 스텝을 CUDA 그래프로 고정) |
| `src/figures.py` | Fig 1–6 |
| `tests/test_physics.py` | 물리 단위 테스트 UT-1~4 |
| `experiments/` | 오차 예산(Exp 0), 학습 스케줄, 보고서 생성 |
| `results/` | 수치 결과 JSON (`results_summary.json`이 전체 요약) |
| `reports/` | Checkpoint 1–4 보고서, 발표 스크립트, 심사 Q&A |
| `logs/train_*.jsonl` | 학습 곡선 |

학습된 가중치(`ckpt/`, 모델당 약 84 MB)는 용량 때문에 저장소에 넣지 않았습니다. 아래 명령으로 다시 만들 수 있습니다.

## 재현 방법

Python 3.12, PyTorch 2.16(CUDA)에서 확인했습니다. GPU 1개를 씁니다.

```bash
pip install -r requirements.txt

python -m pytest tests/test_physics.py -q          # 물리 관문 UT-1~4 (11 passed)
python experiments/exp0_error_budget.py            # 오차 예산 → results/exp0.json

bash experiments/run_training.sh seed0             # M3, M4, M5a, M5b, M6 (seed 0)
bash experiments/run_training.sh rest              # seed 1, 2
bash experiments/run_finetunes.sh                  # M5a, M5b의 NCPA 미세조정
python -m src.train --variant M5c --seed 0 --steps 3000   # 보너스: 2단계 초점면 전용 (M3_s0 필요)

python -m src.evaluate main --seeds 0 1 2          # 본 평가 → results/main_seeds012.json
python -m src.evaluate sweeps --seeds 0 1 2        # 스윕 → results/sweeps.json
python -m src.evaluate latency                     # Batch 1 추론 시간 → results/latency.json
python -m src.figures 1 2 3 4 5 6                  # 그림
python experiments/make_report.py summary          # results/results_summary.json
```

학습은 모델 하나에 3000스텝이고, GPU 한 장을 여섯 실행이 나눠 쓸 때 실행당 1.1–1.7시간이 걸렸습니다.
광학 계산과 복소 FFT는 모두 `float32` / `complex64`입니다. FP16, BF16은 쓰지 않습니다.

## 설계서와 달라진 점

1. **boiling 계수.** 설계서 값(α = 0.990 / 0.999)에서는 이상적인 예측기를 써도 2프레임 지연의 한계가 3.0e-5로, 지연 0인 M2(7.9e-6)보다 3.8배 나쁩니다. "M5b가 M2를 이긴다"가 물리적으로 불가능한 조건이어서 메인 조건을 α = 0.999 / 0.9999(지표층 결맞음 1 s, 제트기류 10 s)로 정했습니다. 설계서 값은 boiling 스윕의 한 점으로 남겼습니다.
2. **메인 망원경 조건.** 오차 예산(Exp 0) 결과에 따라 D = 4 m, λ = 1.65 μm를 골랐습니다. 이 조건에서 M2 바닥의 약 93 %가 섬광입니다.
3. **파면센서 공간 필터.** 없으면 에일리어싱만으로 1.1e-5가 남아 적분 제어기가 불안정했습니다.
4. **코로나그래프 null 보정.** 256 격자 FFT의 vortex는 그대로는 누설이 6.5e-7이어서, 평탄한 동공 성분을 빼는 선형 보정을 넣었습니다.
5. **손실의 Strehl 항.** 손실 = log10(다크홀 평균 대비) − 2·log10(Strehl). 대비만 최소화하면 일부 모델이 저차 수차를 방치해 행성 빛까지 버렸습니다(Strehl 0.67).
6. **모델 크기.** 0.478 M 파라미터로, 설계서의 0.5–2 M 범위보다 조금 작습니다.
7. **M1 적분 제어기의 예열.** 모든 AI 모델은 처음 20프레임을 같은 적분 제어기로 예열한 뒤 넘겨받습니다(학습과 평가에서 동일).

## 한계

- **시뮬레이션 결과입니다.** 실제 망원경이나 실험실 광학계에서 검증하지 않았습니다.
- **이점이 있는 조건이 좁습니다.** 대역폭 20 %에서는 M2 수준(7.76e-6)이 됩니다. 프레임당 광자 10만 개에서는 2.12e-5로 M2보다 나쁘고, 1만 개에서는 적분 제어기보다도 나쁩니다. 제트기류가 약 8–9 km보다 낮으면 위상 오라클이 낫습니다.
- **난류가 빨리 변하면 안 됩니다.** 지표층 결맞음 시간이 약 0.5 s보다 짧으면 M5b가 M2를 이기지 못합니다. 설계서의 원래 값(0.1 s)에서는 5.2배 나쁩니다.
- **관측 중 풍향이 급변하면** 다시 수렴하는 동안 M2 수준이거나 그보다 나쁩니다(90° 8.28e-6, 180° 1.05e-5).
- **NCPA 대응은 학습에 NCPA를 넣었을 때만 됩니다.** 넣지 않은 M5b는 25 nm에서 1.22e-5입니다.
- **추론 시간은 빈 GPU에서 재지 못했습니다.** 측정 GPU를 다른 작업 3개가 함께 쓰고 있었습니다. 스텝별 계산 시간의 중앙값은 M5b 0.46 ms(CUDA 그래프), 0.74 ms(eager)이고, 공유로 인한 대기까지 넣은 평균은 1.86 ms입니다.
- **M5c는 시드 하나이고 스윕이 없습니다.** 1단계 파면센서가 2단계 보정 전의 빛을 본다고 가정했습니다.
- 왼쪽 반평면은 6.8배 밝아지므로 행성의 방향을 미리 알아야 합니다.

## 보고서와 발표 자료

- `reports/checkpoint1.md` — 물리 검증과 오차 예산
- `reports/checkpoint2.md` — seed 0 비교표
- `reports/checkpoint3.md` — 3-seed 최종 수치와 스윕
- `reports/checkpoint4.md` — 최종 점검
- `reports/presentation_script.md` — 중학교 3학년 수준 발표 스크립트
- `reports/judge_qa.md` — 심사위원 예상 질문과 답변
