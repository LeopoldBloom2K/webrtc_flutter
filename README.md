# VoiceGuard — 실시간 딥보이스 탐지·보호 통화 앱

통화 상대의 목소리가 AI로 만든 음성인지 1초마다 판정해 알려 주고, 내 목소리에는 복제를 방해하는 신호(VocalCrypt)를 넣어 보내는 VoIP 통화 시스템입니다. 졸업과제(캡스톤)로 만들고 있습니다.

| 사람 목소리 | AI 음성 의심 | AI 음성 확정 |
|---|---|---|
| ![사람](docs/images/human.png) | ![의심](docs/images/suspected.png) | ![확정](docs/images/detected.png) |

## 구조

```
폰A 마이크 ─PCM16 16kHz, 100ms─▶ 서버 /audio ─VocalCrypt─▶ 폰B 스피커
                                    │
                                    └─ 원음 1초 ─▶ 탐지 모델 ─▶ 폰B 화면에 판정 표시
(폰B → 폰A 방향도 같음)
```

- 통화 음성은 서버가 중계합니다. 그래야 상대가 듣는 소리에 보호 신호가 들어가고, 서버가 양방향을 각각 판정할 수 있습니다.
- 탐지는 VocalCrypt를 적용하기 전 원음으로 하고, 통화 중계는 탐지를 기다리지 않습니다.
- 판정: 발화 5초 평균이 기준(LLR 0)을 넘으면 **의심**, 15초 평균이 넘으면 **확정**입니다. 확정은 통화가 끝날 때까지 유지됩니다.

| 폴더 | 내용 |
|---|---|
| `lib/`, `ios/`, `android/` | Flutter 앱 |
| `server/` | FastAPI 서버: 시그널링, 음성 중계, 보호, 탐지 ([상세](server/README.md)) |
| `vocalCrypt/` | 음성 보호 알고리즘 |
| `pilot/` | 탐지 모델 실험: 데이터 전처리, 가짜 음성 생성, 학습, 평가 ([실험 목록](pilot/README.md)) |
| `test/`, `test_ui/`, `server/tests/` | 앱 테스트, 화면 점검, 서버 테스트와 측정 도구 |

## 탐지 모델과 결과

고정한 XLS-R 300M의 층별 특징을 학습된 가중치로 합쳐 AASIST 뒷단에 넣는 구조입니다(최종 모델 E11, 2026-12-16 동결). 진짜 음성은 KsponSpeech와 팀원 녹음을, 가짜 음성은 공개 TTS로 만든 한국어 음성을 썼습니다.

| 생성기 | 학습 사용 | 1초 탐지율 (오경보 1%) | 파일 EER | 통화 확정 |
|---|---|---|---|---|
| MeloTTS | 사용 | 99.4% | 0.0% | 150/150 |
| GPT-SoVITS | 사용 | 98.2% | 0.0% | 150/150 |
| XTTS | 사용 | 85.0% | 0.5% | 150/150 |
| CosyVoice3 | **미사용** | 63.0% | 3.5% | 150/150 |
| Qwen3-TTS | 문장 절반 사용, 나머지로 시험 | 35.7% | 11.3% | 48/69 |

- 진짜 음성 오경보: 파일 단위 3/200(1.5%), 통화 확정 0/150
- 1초 음성 처리 시간: 중앙값 101 ms, p95 126 ms (Mac 서버 실통화 639청크)

**한계**
- 처음 듣는 사람의 진짜 목소리는 1초 단위 오탐이 20~42%입니다(화자를 빼고 학습한 시험).
- Qwen3-TTS는 아직 충분히 잡지 못합니다.
- 스피커로 재생한 가짜 음성은 이번 범위에 넣지 않았습니다.

## 빠른 시작

필요한 것: Python 3.11 이상, Flutter

### 1. 내려받기

```bash
git clone https://github.com/LeopoldBloom2K/webrtc_flutter.git
cd webrtc_flutter
```

### 2. 탐지 모델 넣기

팀에서 받은 모델 파일 **하나**를 아래 위치에 둡니다.

```
webrtc_flutter/
└─ server/
   └─ models/
      ├─ detector.json   ← 저장소에 있음 (보정값, 확인용 해시)
      └─ detector.pth    ← 여기에 넣기 (약 1.5MB)
```

모델은 공개하지 않습니다. 없어도 통화 중계와 음성 보호는 동작하고, AI 음성 탐지만 꺼집니다.

### 3. 서버 켜기

```bash
bash server/start.sh
```

처음에는 가상환경을 만들고 패키지를 설치합니다. 모델이 있으면 탐지를 자동으로 켜고, XLS-R 300M(1GB 이상)을 Hugging Face에서 한 번 내려받습니다. 준비되면 앱에 넣을 주소가 나옵니다.

```
앱에 입력할 서버 주소 → ws://192.168.0.10:8080
```

### 4. 앱 켜기

서버와 같은 네트워크에 연결한 기기 두 대에서 실행합니다. `VG_SERVER`에는 위에서 나온 주소를 넣습니다.

```bash
flutter pub get
flutter run --release --dart-define=VG_SERVER=ws://192.168.0.10:8080 --dart-define=VG_ECHO_CANCEL=false
```

- Android 에뮬레이터는 `VG_SERVER` 없이 실행하면 같은 PC의 서버에 연결됩니다(`ws://10.0.2.2:8080`). 에뮬레이터는 debug 모드만 되므로 `--release`를 뺍니다.
- iPhone은 Xcode에서 `ios/Runner.xcworkspace`를 열고, Signing 설정의 Team과 Bundle Identifier를 본인 것으로 바꿔야 합니다.
- 주소는 앱 첫 화면의 서버 설정에서도 바꿀 수 있습니다.

### 연결이 안 될 때

| 증상 | 확인할 것 |
|---|---|
| 앱에 "연결됨"이 뜨지 않음 | 서버와 기기가 같은 와이파이인지, PC 방화벽이 8080 포트를 막지 않는지 |
| 판정이 나오지 않음 | `http://<서버 IP>:8080/health`의 `detect`가 `on`인지. `off`면 `detector.pth` 위치를 확인 |
| `sha256 불일치`로 서버가 꺼짐 | 받은 모델이 최종 모델인지, 파일이 손상되지 않았는지 |

> 서버는 기본적으로 인증 없이 열립니다. 외부에 공개할 때는 `VOICEGUARD_AUTH_TOKEN`을 설정하세요. 다른 설정은 `server/config.py`에 있습니다.

### 테스트

```bash
server/.venv/bin/pip install httpx websockets
PATH="$PWD/server/.venv/bin:$PATH" bash server/tests/run_all.sh    # 서버
flutter test                                                        # 앱
```

## 공개하지 않는 것

음성 녹음, KsponSpeech 전사문, 학습한 모델은 저장소에 넣지 않습니다. 모델은 팀이 따로 백업합니다. KsponSpeech는 AI Hub에서 직접 받아야 합니다.

## 기여자

| 이름 | 담당 |
|---|---|
| 팀원 A | 음성 보호 알고리즘(VocalCrypt)과 평가 |
| 팀원 B | AI 탐지 모델, 서버, 앱·서버 통합 |
| 팀원 C | 앱 디자인과 Flutter 화면 구현 |

## 외부 코드

`server/detect/aasist/`는 [clovaai/aasist](https://github.com/clovaai/aasist)의 모델 코드입니다(MIT, 같은 폴더의 `LICENSE`·`NOTICE`).
