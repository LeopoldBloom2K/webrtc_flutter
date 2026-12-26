# 파일럿 conda 환경 (모두 Python 3.11, macOS arm64)

생성기마다 transformers 버전이 달라 한 환경에 둘 수 없다 (PyPI 메타데이터로 확인, 2026-10-09)

| 환경 | 용도 | transformers | 비고 |
|---|---|---|---|
| analysis | 전처리·AASIST·비교·ECAPA (01~03, 05~07, 09, 24) | 없음 | scipy>=1.16 (macOS 27) |
| melotts | 04 MeloTTS | ==4.27.4 고정 | setuptools<81, 일본어 MeCab 제외 |
| xtts | 08a XTTS-v2 | >=4.57 | 한국어는 mecab-ko 사용 |
| gptsovits | 08b GPT-SoVITS | >=4.51,<5 | 저장소 requirements 사용 |
| qwen3tts | 08c Qwen3-TTS (검증 전용) | ==4.57.3 고정 | sox 필요 |
| cosyvoice3 | 08d CosyVoice3 (검증 전용) | ==4.51.3 고정 | 저장소 코드 clone 필요, ffmpeg(torchcodec) |
| resynth | 33 처리 방식별 재합성 (Vocos·DAC·SNAC·EnCodec·Mimi·BigVGAN) | ==4.51.3 고정 | protobuf<3.20 (descript-audiotools), BigVGAN 코드 clone |

torch 계열은 모든 환경에서 torch==2.11.0 / torchaudio==2.11.0 으로 맞춘다
- torchaudio 는 2.11.0 이 최신이고, 같은 버전의 torch 와만 맞물린다 (휠에 의존성 표기는 없음)
- torchcodec 0.16 은 torch>=2.11 대응

## 공통 순서
**torch 를 먼저** 설치한 뒤 나머지를 설치한다 (생성기 패키지가 다른 torch 를 끌어오지 않도록)

```bash
cd ~/webrtc_flutter/pilot/envs
```

### analysis
```bash
conda create -n analysis python=3.11 -y && conda activate analysis
pip install -r requirements-analysis.txt
python -m ipykernel install --user --name analysis
```

### melotts
```bash
conda create -n melotts python=3.11 -y && conda activate melotts
pip install torch==2.11.0 torchaudio==2.11.0
pip install -r requirements-melotts.txt
pip install -e ~/webrtc_flutter/MeloTTS --no-deps
python -m ipykernel install --user --name melotts
```

### xtts
```bash
brew install ffmpeg            # torchcodec 이 참조 음성을 읽을 때 필요
conda create -n xtts python=3.11 -y && conda activate xtts
pip install torch==2.11.0 torchaudio==2.11.0 torchcodec==0.16.0
pip install -r requirements-xtts.txt
python -m ipykernel install --user --name xtts
```

### gptsovits (저장소를 ~/tts/GPT-SoVITS 에 clone 한 뒤)
```bash
brew install cmake wget        # cmake: opencc 소스 빌드 / wget: install.sh 가 가중치를 wget 으로 받음 (macOS 기본에 없음)
conda create -n gptsovits python=3.11 -y && conda activate gptsovits
cd ~/tts/GPT-SoVITS && bash install.sh --device MPS --source HF    # 사전학습 가중치 내려받기 (패키지도 설치함)
cd ~/webrtc_flutter/pilot/envs && pip install -r requirements-gptsovits.txt   # torch 2.11 로 맞추고 노트북 패키지 추가
python -m ipykernel install --user --name gptsovits
```

### qwen3tts
```bash
brew install sox
conda create -n qwen3tts python=3.11 -y && conda activate qwen3tts
pip install torch==2.11.0 torchaudio==2.11.0
pip install -r requirements-qwen3tts.txt
python -m ipykernel install --user --name qwen3tts
```

## 설치 후 확인 (각 환경에서)
```bash
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
pip check                       # 의존성 충돌이 없으면 'No broken requirements found.'
```

## 검증 상태
- 모든 핵심 패키지에 macOS arm64 + Python 3.11 휠이 있음 (PyPI 확인)
- qwen3tts, analysis: 의존성 해결 시험 통과 (torch 제외, 리눅스 VM 에서 맥 휠 기준)
- xtts: VM 해결 시험이 'resolution-too-deep' 으로 중단. 리눅스 조건으로 torch 를 고르다 생긴 것으로 보이며 맥에서 `pip check` 로 확인 필요
- cosyvoice3: 의존성 해결 시험 통과 (124개, torch 2.11 가정, 소스 빌드 패키지는 해결 시험에서 제외)
- melotts, gptsovits: 해결 시험 안 함 (소스 빌드 패키지 포함)

## 금지
- 한 환경에 MeCab 계열(mecab-python3, python-mecab-ko, mecab-ko)을 둘 이상 설치하지 않는다 (NOTES 4단계)
- coqui-tts 의 [ja], [all] 옵션 설치 금지

### cosyvoice3 (검증 전용)
```bash
mkdir -p ~/tts && git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git ~/tts/CosyVoice
conda create -n cosyvoice3 python=3.11 -y && conda activate cosyvoice3
conda install -y -c conda-forge ffmpeg   # torchcodec 은 환경 안의 FFmpeg 만 찾음 (brew 것은 못 찾음)
pip install torch==2.11.0 torchaudio==2.11.0 torchcodec==0.16.0
pip install -r requirements-cosyvoice3.txt
python -m ipykernel install --user --name cosyvoice3
```
- 저장소 권장은 Python 3.10 + torch 2.3.1 이지만 다른 환경과 같게 3.11 + 2.11 로 맞춤. 나머지 버전은 저장소 고정값 그대로
- 저장소 코드는 pip 패키지가 아니므로 노트북이 `~/tts/CosyVoice` 와 `third_party/Matcha-TTS` 를 sys.path 에 넣는다
- `pyworld` 소스 빌드 실패 → `xcode-select --install`
- 맥에서는 GPU 가 아닌 CPU 로 돌 가능성이 큼 (저장소에 MPS 언급 없음)
