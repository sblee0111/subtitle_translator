# 실시간 자막 번역기

동영상 화면에 나오는 외국어 자막을 실시간으로 캡처(OCR)해서 한국어로 번역해 오버레이로 보여주는 프로젝트.

## 환경

- Windows 11 / Python 3.12 (`.venv` 가상환경)
- GPU: NVIDIA RTX 3060 Laptop
- OCR: **PaddleOCR** (GPU, 회당 ~45ms) — 예능의 장식 글꼴 자막도 정확히 읽음
  (EasyOCR은 장식 글꼴에서 신뢰도 0.0으로 실패해서 교체함)
- 번역: 구글 번역 gtx 엔드포인트 직접 호출 (연결 재사용, 평시 ~200ms)
- 화면 캡처: mss / 오버레이: tkinter
- ⚠️ paddle은 CUDA 11.8 빌드(cuDNN 8), torch는 CUDA 12.6 빌드(cuDNN 9)를 써야
  DLL 충돌이 없음. 코드에서 torch → paddleocr → paddle 순서로 import해야 함

## VS Code에서 여는 법

1. VS Code에서 이 폴더를 연다
2. 우측 하단 또는 `Ctrl+Shift+P` → "Python: Select Interpreter" → `.venv` 선택
3. 터미널에서 실행:

```
.venv\Scripts\python.exe test_setup.py   # 설치 확인
.venv\Scripts\python.exe main.py         # 자막 번역기 실행
```

## 사용법

- `main.py` 실행 → 화면이 어두워지면 **자막이 나오는 자리를 마우스로 드래그**해서 지정
- 그 영역에 자막이 나타나면 **바로 그 자리에** 한국어 번역이 덮어씌워짐 (자막이 없으면 투명)
- 지정한 영역은 `region.json`에 저장 → 다음부터는 바로 시작. 위치 변경은 `--select`
- 오버레이는 클릭이 통과되고 화면 캡처에서도 제외됨(되먹임 방지). 종료는 터미널에서 `Ctrl+C`
- 자막 언어 변경: `main.py` 상단의 `SOURCE_LANGS` 수정 (지금은 중국어 간체+영어. 일본어는 `["ja"]`)

## 실행 모드

| 명령 | 용도 |
|---|---|
| `python main.py` | 화면 자막 OCR 번역 (기본) |
| `python main.py --select` | 자막 영역 다시 지정 |
| `python main.py --collect` | 원문-번역 쌍을 collected_data.jsonl에 저장 (● REC 표시) |

## 다음 단계 (로드맵)

1. ✅ 화면 자막 OCR → 번역 오버레이
2. 공식 한국어 자막 콘텐츠에서 정답 쌍 수집 → 소형 로컬 모델 QLoRA 파인튜닝 (구어체)
