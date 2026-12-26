# 탐지 모델 실험

한국어 딥보이스 탐지 모델을 만들면서 실행한 스크립트입니다. 번호는 실행 순서이며, 최종 모델은 `29_train_aasist.py`의 E11 설정으로 학습했습니다.

- 환경: [envs/README.md](envs/README.md) (생성기마다 conda 환경이 다름)
- 노트북은 `notebooks/`에 실행 결과를 지운 사본만 둡니다. 결과에 음성과 전사문이 들어 있기 때문입니다.
- 입력 데이터(`data/`)와 문장 목록 CSV는 저장소에 없습니다. KsponSpeech를 받은 뒤 `02`, `06`, `26`으로 다시 만듭니다.

## 데이터 준비와 전처리

| 스크립트 | 내용 |
|---|---|
| `01_inspect_kspon.py` | 파일럿 1단계 — KsponSpeech .pcm/.txt 형식과 분포 점검. |
| `02_select_pilot.py` | 파일럿 2단계 — 공식 eval 에서 평가용 발화 선정 (eval_clean, eval_other 각 N개). |
| `03_preprocess_real.py` | 파일럿 3단계 — 진짜 음성에 전처리 적용 + 전후 지표 비교. |
| `04b_preprocess_compare.py` | 파일럿 4단계 후속 — TTS 음성을 진짜와 같은 전처리로 처리하고 지표를 비교한다. |
| `06_select_long.py` | 파일럿 6단계 준비 — 20초 이상 단일 발화 선정 (입력 길이·판정 창 곡선용). |
| `26_select_s1.py` | S1(1GB) 진짜 음성 선택 + 전처리 — 맥에서 실행 (numpy·scipy 만 필요, analysis 환경) |
| `27_preprocess_s1.py` | S1 가짜 음성 전처리 — 파일럿과 같은 함수(preprocess.process: 16k → 앞뒤 trim → −26dBFS) |
| `38_iphone_real.py` | 실제 iPhone 마이크로 들어온 사람 목소리(Real)를 학습용 구간으로 자른다 (E9 용). |
| `40_qwen3_s1.py` | Qwen3 를 학습 생성기와 같은 방식으로 S1 에 추가 (E12 용). |

## 생성기 분석과 탐지 단서

| 스크립트 | 내용 |
|---|---|
| `07_prosody.py` | 파일럿 7단계 — 억양·쉼·강세의 '평탄함'을 수치로 (생성기 품질 비교 기준). |
| `10_spectral_cues.py` | 생성기별 신호 단서 측정 (탐지기가 보는 16kHz 전처리 음성 기준). |
| `11_mel_cues.py` | 생성기별 강한 단서를 눈으로 확인하는 그림 두 장. |
| `12_cue_classifier.py` | 단서(손으로 설계한 신호 특징)만으로 진짜/가짜를 가르는 간단한 분류기 — 단서가 '모델로서' 쓸모 있는지 확인. |
| `13_qwen3_inspect.py` | 귀로 구분이 안 되는 Qwen3 음성을 진짜와 나란히 놓고 '어디가 다른지' 보는 그림. |
| `14_long_compare.py` | 긴 문장(long 150쌍)으로 진짜 vs 4개 생성기를 다시 비교. |
| `15_presentation_figs.py` | 발표용 지표 그림 — 그림 한 장에 그래프 하나. |
| `18_breath_pause.py` | 문장 안 쉼의 구성 — 디지털 무음 / 배경 잡음 / 숨소리 — 를 진짜와 5개 생성기에 같은 규칙으로 측정 |
| `19_breath_check.py` | 18 의 숨소리·쉼 검출이 맞는지 눈으로 확인하는 그림 (같은 긴 문장, 진짜 + 5개 생성기) |
| `20_breath_figs.py` | 18 결과로 발표용 그림 2장 + 숨소리 검출 확인용 소리 모음 |
| `21_waveform_traces.py` | 파형 생성 흔적 — 성대 진동의 미세한 불규칙성을 진짜와 5개 생성기에 같은 규칙으로 측정 |
| `22_waveform_examples.py` | 파형 생성 흔적이 '어떻게 생겼는지' 보는 그림 — 같은 긴 문장에서 각 음원의 가장 긴 유성(모음) 구간을 확대 |
| `23_trace_controls.py` | 21 의 파형 흔적(jitter·shimmer·HNR)에 대한 두 가지 대조 실험 |

## 공개 모델 점검과 화자 일관성

| 스크립트 | 내용 |
|---|---|
| `16_aasist_scores.py` | 공개 AASIST 점수를 청크 단위로 저장 + 대역 가림 시험 — 맥 capstone 환경에서 실행 (torch·MPS 필요) |
| `17_score_figs.py` | 16_aasist_scores.py 결과로 발표용 그림 3장 (한 장에 그래프 하나, 15 와 같은 색·양식) |
| `24_ecapa_embed.py` | 통화 안 화자 일관성 감시 실험 1단계 — 3초 구간마다 ECAPA 화자 임베딩을 뽑아 저장 (맥 analysis 환경, torch 필요) |
| `25_ecapa_consistency.py` | 통화 안 화자 일관성 감시 실험 2단계 — 24 의 임베딩으로 분석 + 발표용 그림 3장 (numpy·matplotlib 만 필요, VM 가능) |

## 학습과 증강

| 스크립트 | 내용 |
|---|---|
| `28_augment_check.py` | 증강 확인 — ① 귀로 듣는 비교 소리, ② 지름길 단서가 실제로 지워지는지 숫자로 (numpy·scipy 만, VM 가능) |
| `29_train_aasist.py` | S1 AASIST 파인튜닝 + 고정 평가 — 맥(MPS)·Colab(CUDA) 공용. analysis 환경 |
| `33_resynth.py` | 처리 방식별 재합성 — S1 진짜 음성을 공개 보코더·코덱으로 다시 합성해 '파형 생성 계열' 학습 데이터를 만든다 (맥 resynth 환경) |

## 전문가 모델과 점수 결합

| 스크립트 | 내용 |
|---|---|
| `32_experts.py` | 흔적별 전문가 3종 + LLR 보정·합산 — Negroni 외 2026 (arXiv 2607.21127) 방식을 S1 에 재현 (맥 analysis 환경, torch 필요) |
| `32_experts_aug.py` | 흔적별 전문가 3종 + LLR 보정·합산 — Negroni 외 2026 (arXiv 2607.21127) 방식을 S1 에 재현 (맥 analysis 환경, torch 필요) |
| `32_experts_mix.py` | 흔적별 전문가 3종 + LLR 보정·합산 — Negroni 외 2026 (arXiv 2607.21127) 방식을 S1 에 재현 (맥 analysis 환경, torch 필요) |
| `35_fuse.py` | 모델 점수 결합 — E5(고정 XLS-R, 견고) + E6m(sinc, Qwen3 탐지)를 보정 후 합친다 (맥 analysis 환경, torch 필요) |
| `35_fuse_br.py` | [35_fuse_br] 35_fuse + Opus 비트레이트 조건 (16/24/32/64kbps) 과 비트레이트별 보정 |
| `35_fuse_cal.py` | 모델 점수 결합 — E5(고정 XLS-R, 견고) + E6m(sinc, Qwen3 탐지)를 보정 후 합친다 (맥 analysis 환경, torch 필요) |
| `35_fuse_mic.py` | [35_fuse_mic] 마이크 경로까지 넣은 점수 결합·보정 — 어떤 모델 조합을 서버에 올릴지 고른다 (맥 analysis 환경, torch 필요) |

## 평가

| 스크립트 | 내용 |
|---|---|
| `30_channel_eval.py` | 채널 변형 평가 — 같은 평가 음성에 채널 변형을 똑같이 걸고 E0~E3 모델을 같은 기준으로 채점 (맥 analysis 환경, torch 필요) |
| `31_explain.py` | 모델이 무엇을 계산하는지 밝히기 — E0·E1·E2 를 같은 평가 음성·같은 기준으로 (맥 analysis 환경, torch 필요) |
| `34_metrics.py` | Precision·Recall·F1 — 각 모델이 저장한 청크 점수로 계산 (다시 채점하지 않음, numpy 만 필요) |
| `36_narrowband_eval.py` | [36] 협대역(8kHz) 전화망 평가 — 30 과 같은 평가 음성·같은 1초 청크, E5b·E6m 과 결합(35_fuse_br 의 '공통' 보정) 채점 |
| `37_int8_eval.py` | [37] E5b 동적 INT8 전후 비교 — 바꿔도 되는지(비열등) 확인 |
| `39_clone_test.py` | 내 목소리 클론 시험 — 팀원 iPhone 녹음을 참조로 클론을 만들어, 시연 시나리오(아는 사람 목소리 복제 → 디지털 주입)를 검증한다. |

## 공통 모듈

| 스크립트 | 내용 |
|---|---|
| `augment.py` | 학습 중 실시간 증강 — 우리 앱 경로(폰 마이크 → 폰·WebRTC 음성 처리 → 16kHz PCM → 서버)를 흉내 낸다 |
| `gen_common.py` | 생성기 공통 러너 — 노트북은 '모델 로드'와 synth(row, ref) 만 정의하면 된다. |
| `preprocess.py` | 파일럿 3단계 — 진짜·가짜 모든 출처에 똑같이 적용하는 전처리. |

## 노트북

| 노트북 | 내용 |
|---|---|
| `04_melotts_generate`, `04_melotts_generate_long` | MeloTTS 음성 생성 |
| `05_aasist_zeroshot` | 공개 AASIST를 한국어에 그대로 적용 |
| `06_window_curves` | 입력 길이와 판정 창에 따른 성능 |
| `08a`~`08d` | XTTS, GPT-SoVITS, Qwen3-TTS, CosyVoice3 음성 생성 |
| `09_compare_generators` | 생성기 비교 |
`run_all.sh`는 `pilot/` 바로 아래의 노트북을 실행합니다. 쓰려면 `notebooks/`의 파일을 `pilot/`로 복사하세요.

팀원 녹음의 화자는 A·B·C로만 표시합니다. `38_iphone_real.py`와 `39_clone_test.py`를 다시 실행하려면 녹음 폴더 이름도 `VoiceGuard/A_녹음_아이폰표준`처럼 맞춰야 합니다.
