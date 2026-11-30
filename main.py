# -*- coding: utf-8 -*-
r"""
실시간 자막 번역기

  python main.py           # 저장된 자막 영역 사용 (없으면 드래그로 지정)
  python main.py --select  # 자막 영역 다시 지정

동작 방식:
  1. 시작 시 화면이 어두워지면 자막이 나오는 곳을 마우스 드래그로 지정
     (region.json에 저장되어 다음부터 재사용)
  2. 그 영역만 계속 캡처 → 화면이 바뀌었을 때만 EasyOCR(GPU)로 인식
  3. 구글 번역으로 한국어 번역
  4. 번역문을 바로 그 영역 위에 덮어서 표시. 자막이 사라지면 투명해짐.
     오버레이 창은 화면 캡처에서 제외(WDA_EXCLUDEFROMCAPTURE)되므로
     자기가 띄운 번역문을 다시 읽는 되먹임이 없고, 클릭은 통과되어
     영상 조작을 방해하지 않음.

종료: 실행한 터미널에서 Ctrl+C
"""

import collections
import ctypes
import difflib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import tkinter as tk
from mss import mss
from deep_translator import GoogleTranslator

from subtitle_clean import clean_source  # 학습(build_dataset.py)과 같은 정제 규칙
import glossary                          # 모델이 못 배운 고유명사 보정

# 모르는 낱말을 뒤에서 Gemini에 물어 용어집에 채운다.
# 시청 중에 동기로 물으면 1.5배속 예산(현재 220~650ms)을 넘기므로 반드시 비동기.
# 이번 자막은 그냥 넘어가고, 다음에 같은 낱말이 나오면 맞게 나온다 = 볼수록 자란다.
learn_q: "queue.Queue[list]" = queue.Queue()


def _glossary_worker():
    import urllib.request
    key_file = Path(__file__).with_name("gemini_key.txt")
    if not key_file.exists():
        return
    key = key_file.read_text(encoding="utf-8").strip()
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-flash-lite-latest:generateContent?key={key}")
    asked: set[str] = set()
    while True:
        terms = [t for t in learn_q.get() if t not in asked]
        for t in terms[:3]:               # 폭주 방지
            asked.add(t)
            try:
                prompt = (f"중국어 '{t}' 를 한국어로 어떻게 옮기나요? "
                          "고유명사면 한글 음차로, 일반 용어면 뜻으로. "
                          "설명 없이 한국어 표기 하나만 출력하세요.")
                body = json.dumps({
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0, "maxOutputTokens": 32},
                }).encode()
                req = urllib.request.Request(
                    url, data=body, headers={"Content-Type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=20))
                ko = "".join(p.get("text", "") for p in
                             d["candidates"][0]["content"]["parts"]).strip()
                ko = re.sub(r"[\"'`\s]|\(.*?\)", "", ko)
                # 한자가 섞여 오거나 너무 길면 버린다(설명문일 가능성)
                if ko and len(ko) <= 12 and not re.search(r"[一-鿿]", ko):
                    glossary.learn(t, ko)
                    print(f"[용어집] {t} = {ko}", flush=True)
            except Exception:
                pass
            time.sleep(4)                 # 무료 티어 여유

# 한국어 Windows 콘솔(cp949)에서 EasyOCR 진행 바(█ 문자) 출력이 깨지며
# 스레드가 죽는 것을 방지 — 표준 출력을 UTF-8로 강제
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None:
        _stream.reconfigure(encoding="utf-8", errors="replace")

# tkinter 좌표와 mss 캡처 좌표(실제 픽셀)를 일치시키기 위해 DPI 인식 활성화
ctypes.windll.shcore.SetProcessDpiAwareness(2)

# ─────────────── 설정 ───────────────
OCR_LANG = "ch"     # 자막 언어: "ch"(중국어+영어), "japan", "korean", "en" 등
TARGET_LANG = "ko"  # 번역할 언어

OCR_INTERVAL = 0.12     # 초 단위 OCR 주기 (1.5배속 시청 기준으로 맞춤.
                        # 배속이 빠를수록 자막이 화면에 머무는 시간이 짧아
                        # 주기가 길면 통째로 놓친다. 1배속만 본다면 0.2도 충분)
CHANGED_PIXEL_RATIO = 0.002  # 전체 픽셀 중 이 비율 이상 변해야 "화면이 바뀜"
FORCE_OCR_EVERY = 4     # 변화가 감지되지 않아도 이 횟수마다 한 번은 OCR 실행
MIN_CONFIDENCE = 0.5    # 이 값보다 인식 신뢰도가 낮은 텍스트는 무시
                        # (PaddleOCR은 제대로 읽으면 0.9+, 오인식은 대체로 그 미만)

# 로컬 파인튜닝 7B 번역 서버 (llama.cpp). 모델 파일이 있으면 자동 기동됨.
LLAMA_PORT = 8090
LLAMA_MODEL = Path(__file__).with_name("models") / "qwen7b-subtitle-q4km.gguf"
LLAMA_EXE = Path(__file__).with_name("llama_cpp") / "llama-server.exe"
LLAMA_NGL = 99          # GPU 오프로드 레이어 수 (99=전부; VRAM 부족하면 24 정도로)
# ────────────────────────────────────

REGION_FILE = Path(__file__).with_name("region.json")
COLLECT_FILE = Path(__file__).with_name("collected_data.jsonl")
WDA_EXCLUDEFROMCAPTURE = 0x00000011
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020


class ClaudeTranslator:
    """Claude API로 자연스러운 한국어 구어체 번역.

    ANTHROPIC_API_KEY 환경변수가 있을 때만 사용됨 (main()에서 자동 선택).
    실시간 자막용이라 속도가 빠른 Haiku를 기본으로 함 — 번역 품질을
    더 높이고 싶으면 LLM_MODEL을 "claude-opus-4-8"로 바꾸면 됨.
    """

    LLM_MODEL = "claude-haiku-4-5"
    SYSTEM = (
        "당신은 영상 자막 번역가입니다. 입력된 자막(중국어/영어 등)을 "
        "자연스러운 한국어 입말(구어체)로 번역하세요. 예능 자막 느낌으로 "
        "짧고 생동감 있게. OCR 오타는 문맥으로 보정하세요. "
        "번역문만 출력하고 설명은 하지 마세요."
    )

    def __init__(self):
        import anthropic
        self._client = anthropic.Anthropic()
        self._cache: dict[str, str] = {}

    def translate(self, text: str) -> str:
        if text in self._cache:
            return self._cache[text]
        try:
            r = self._client.messages.create(
                model=self.LLM_MODEL, max_tokens=300,
                system=self.SYSTEM,
                messages=[{"role": "user", "content": text}],
            )
            result = "".join(b.text for b in r.content
                             if b.type == "text").strip()
        except Exception as e:
            result = f"[번역 오류: {e}]"
        self._cache[text] = result
        return result


class Translator:
    """구글 번역 gtx 엔드포인트를 연결 재사용(Session)으로 직접 호출.

    deep-translator는 매 문장마다 새로 접속해 0.7~1.8초가 걸리지만,
    이 방식은 같은 구글 번역을 200~400ms에 받아옴. 실패하면
    deep-translator로 폴백. 결과는 캐시되어 같은 문장은 재번역 없음.
    """

    URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(self):
        self._session = requests.Session()
        self._fallback = GoogleTranslator(source="auto", target=TARGET_LANG)
        self._cache: dict[str, str] = {}

    def translate(self, text: str) -> str:
        if text in self._cache:
            return self._cache[text]
        try:
            r = self._session.get(self.URL, params={
                "client": "gtx", "sl": "auto", "tl": TARGET_LANG,
                "dt": "t", "q": text}, timeout=5)
            r.raise_for_status()
            result = "".join(seg[0] for seg in r.json()[0]
                             if seg and seg[0]).strip()
        except Exception:
            try:
                result = self._fallback.translate(text) or ""
            except Exception as e:
                result = f"[번역 오류: {e}]"
        self._cache[text] = result
        return result


class LocalTranslator:
    """직접 파인튜닝한 7B 모델(llama.cpp 서버)로 구어체 번역.

    예능 자막 1.7만 쌍으로 학습한 Qwen2.5-7B GGUF를 로컬 GPU에서 돌림
    (문장당 ~0.4초, VRAM 5.3GB — PaddleOCR과 동거 확인됨).
    서버가 안 떠 있으면 ensure_llama_server()가 자동 기동.
    실패 시 구글 번역으로 폴백.
    """

    # v5(문맥 학습) 모델의 학습 프롬프트와 정확히 일치시킴 (build_dataset.py의 SYSTEM)
    SYSTEM = (
        "당신은 중국 예능 자막을 자연스러운 한국어 구어체로 번역하는 "
        "전문 번역가입니다. 짧고 생동감 있는 입말로 번역하세요. "
        "[이전]은 흐름 참고용이고, [현재] 자막만 번역해 출력하세요."
    )

    def __init__(self):
        self._session = requests.Session()
        self._fallback = Translator()
        self._cache: dict[str, str] = {}

    def translate(self, text: str,
                  prev: "list[tuple[str, str]] | tuple[str, str] | None" = None
                  ) -> str:
        """prev = 앞선 자막들의 [(원문, 번역), …] — 오래된 것부터 최신 순.

        한 줄만 넣으면 부족하다(실측): 단서가 3~4줄 앞에 있으면 못 잡는다.
          `这公鸡挺凶的` → 1줄 "이 닭" / 2줄 "이 **암탉**"(성별 반대) / **4줄 "이 수탉"** ✓
          `不是便衣啊`   → 1줄 "위장한 사람" / **3줄 "위장한 경찰"** ✓
        지연은 217~337ms로 깊이와 무관해서 늘리는 편이 이득이다.
        """
        if prev and isinstance(prev[0], str):     # (원문, 번역) 한 쌍만 온 경우
            prev = [prev]                          # type: ignore[list-item]
        # 학습 데이터는 워터마크를 걷어낸 원문으로 만들어졌다.
        # 여기서도 같은 정제를 해야 모델이 학습 때 본 것과 같은 입력을 받는다.
        text = clean_source(text) or text
        # 용어집: 모델이 못 배운 고유명사를 번역 직전에 한글 표기로 바꾸고,
        # "이 표기를 그대로 쓰라"고 못박는다. 학습으로는 20회 이상 나와야 외워지는데
        # 새 출연진은 데이터에 0건이라 이 방법 말고는 답이 없다.
        pin = ""
        try:
            text, pin, _unknown = glossary.annotate(text)
            # ★Gemini 자동 학습은 껐다 (2026-07-26). 고유명사가 아닌 구절까지 등록해
            #   원문을 파괴했다: 带离国境线="국경선밖으로데려가다"(동사구),
            #   翟丰茂胁迫="자이펑마오협박"(이름+동사), 开庭="개판"(오역).
            #   그걸 원문에 치환하니 문장이 깨져 모델이 조각만 되뇌었다('증인, 협박' 반복).
            #   이름 소개 패턴에서 뽑는 자동 음차만 남긴다 — 그쪽은 검증됨(5/6, 부작용 0).
        except Exception:
            pass
        if prev:
            lines = [f"[이전] {clean_source(z) or z} → {k}" for z, k in prev]
            user = "\n".join(lines) + f"\n[현재] {text}"
        else:
            user = f"[현재] {text}"
        # 캐시는 '현재 자막'만으로 건다. 문맥까지 키에 넣으면 같은 자막이라도
        # 앞 문장이 바뀔 때마다 캐시가 빗나가 매번 새로 번역하게 된다
        # (문맥을 넣은 뒤 반복 자막에서 이게 눈에 띄게 느려졌다).
        if text in self._cache:
            return self._cache[text]
        try:
            r = self._session.post(
                f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
                json={"messages": [
                          {"role": "system", "content": self.SYSTEM + pin},
                          {"role": "user", "content": user}],
                      "max_tokens": 128, "temperature": 0},
                timeout=15)
            r.raise_for_status()
            result = r.json()["choices"][0]["message"]["content"].strip()
            # 출력 정화: 프롬프트 마커 유출·반복 폭주 수습
            result = result.replace("[이전]", "").replace("[현재]", "").strip()
            result = re.sub(r"(.{1,8}?)\1{3,}", r"\1", result)  # 반복 폭주 압축
            # 한국어 자막에 한자가 나올 일은 없음 → 1개라도 섞이면 구글로 대체
            # 출력이 입력의 4배를 넘으면 폭주로 간주 → 구글로 대체
            if any("一" <= c <= "鿿" for c in result)                     or len(result) > max(20, len(text) * 4):
                result = self._fallback.translate(text)
        except Exception:
            result = self._fallback.translate(text)
        self._cache[text] = result
        return result


def same_subtitle(a: str, b: str) -> bool:
    """OCR 흔들림 판정: 공백 제거 후 85% 이상 겹치면 같은 자막으로 취급.

    같은 자막을 프레임마다 미세하게 다르게 읽어(워터마크 조각·공백 차이)
    번역이 여러 번 바뀌는 문제를 막는다.
    """
    a = re.sub(r"\s+", "", a)
    b = re.sub(r"\s+", "", b)
    if not a or not b:
        return False
    if a == b:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


# 배치 추출(batch_extract_subs.py)은 MIN_HANZI_RATIO=0.3 으로 로고·워터마크를 걸러내는데
# 실시간 앱엔 그 검사가 빠져 있었다. 그래서 'mbia' 'SPORTS & CASINO' 'Jn' '10%7%音N'
# 같은 화면 잡동사니가 그대로 번역기로 들어가 엉뚱한 자막이 떴다(응답 지연도 유발).
# 학습 데이터가 '한자 자막'만 담고 있으므로, 추론 입력도 같은 기준으로 맞춘다.
MIN_HANZI_RATIO = 0.3


def has_hanzi(s: str) -> bool:
    """한자가 하나라도 있는지 — OCR 조각이 자막인지 로고인지 가르는 기준."""
    return any("一" <= c <= "鿿" for c in s)


# 화면에 붙박이로 떠 있는 글자(법정 명패 证人·书记员·被告人, 연도 표기, 로고 등)를
# 자막과 구분한다. 이런 건 캡처 영역 안에 같이 잡혀서 대사와 한 줄로 합쳐지고
# ('2005년 증인', '내가 증인, 자이펑마오협박'), 혼자 남으면 '증인'만 반복 번역된다.
#
# 문제는 두 갈래라 대처도 둘이다.
#  (가) 섞임 — 한 프레임에 명패와 대사가 같이 잡혀 '2005년 증인'처럼 합쳐진다. 제일 해롭다.
#       → 명패는 짧고 대사는 길다. 한 프레임에 여럿이면 **가장 긴 것 위주로** 남긴다.
#  (나) 도배 — 명패만 잡힌 프레임이 반복돼 '증인'만 계속 번역된다.
#       → **짧은 글자가 다른 자막들을 사이에 두고 거듭 재등장하면** 붙박이로 본다.
#         (긴 대사는 건드리지 않아, 반복되는 짧은 대사까지 잘못 지우는 일을 줄인다)
# '몇 번 반복되나'로 가르려다 실패했다 — 예능에선 '走吧·好' 같은 짧은 대사가
# 수백 번 반복돼서(코퍼스에 '맞아' 118회) 진짜 대사까지 지워졌다.
# 그래서 **화면 세로 위치**로 가른다. 자막은 늘 같은 높이에 뜨고 명패는 다른 높이다.
# 실측(법정 장면): 자막 y49~52, 연도자막 y48, 명패(证人·被告人) y82~90.
# 처음엔 24px 칸으로 묶고 '±1칸 허용'을 썼는데, 35px 차이가 딱 1칸이라 안 걸렸다.
# 그래서 칸 나누기를 버리고 **자막 y의 중앙값에서 몇 px 떨어졌나**로 판정한다.
_band_ys: "collections.deque[float]" = collections.deque(maxlen=60)
BAND_TOL_PX = 12            # 자막 중앙값에서 이보다 멀면 명패·로고로 본다.
                            # 20이면 아슬아슬하다 — 실측에서 자막 y58~63, 명패 y74~78로
                            # 15px밖에 안 떨어진 장면이 있었다. 자막 자체의 흔들림은
                            # ±3px 수준이라 12로 좁혀도 4배 여유가 있다.
                            # (두 줄 자막의 아랫줄은 걸러질 수 있다 — 그 경우 이 값을 키울 것)
BAND_MIN_LEN = 5            # 이만큼 긴 글자만 자막 위치 학습에 반영(명패는 짧다)
BAND_MIN_HITS = 5           # 이만큼 관측되면 신뢰하고 걸러내기 시작

# 명패가 늘 같은 자리에 뜨는 건 아니다 — 실측에서 书记员이 y89에도, 자막과 같은
# y48에도 나왔다. 그래서 '한 번 명패 자리에서 본 글자'는 기억해 두고 어디서 나오든 막는다.
# 길이 제한(4자)을 두는 이유: 두 줄 자막의 아랫줄이 밴드 밖으로 나가도
# 그건 대개 4자보다 길어서 영구 차단되는 사고를 피할 수 있다.
_label_seen: "collections.Counter[str]" = collections.Counter()
LABEL_MAX_LEN = 4           # 이 길이 이하만 명패 후보
LABEL_MIN_FAR = 2           # 명패 자리에서 이만큼 보이면 확정
_blank_streak = 0           # 연속으로 '전부 걸러짐'이 난 횟수
RESET_AFTER_BLANK = 12      # 이만큼 이어지면 기준선이 낡은 것 → 초기화하고 다시 배운다


def drop_furniture(pieces: list[str],
                   ys: "list[float] | None" = None) -> list[str]:
    """명패·로고 같은 붙박이 글자를 걸러낸 자막 조각만 돌려준다.

    ys = 각 조각의 화면 세로 중심(px). 없으면 길이 기준만 적용한다.
    """
    # (가0) 낱글자만 여러 개면 통째로 버린다. 세로 명패가 쪼개져 들어오는 모양이다
    # (실측: '女'(y53) | '文'(y54) → '여자'). 진짜 자막은 한 덩어리로 인식되므로
    # 낱글자만 흩어져 있는 프레임은 자막이 아니다.
    if len(pieces) > 1 and all(len(p) == 1 for p in pieces):
        return []

    # (가) 한 프레임에 여럿이면 짧은 곁다리를 버린다 (명패가 대사에 붙는 것 차단)
    if len(pieces) > 1:
        longest = max(len(p) for p in pieces)
        keep_idx = [i for i, p in enumerate(pieces) if len(p) * 2 >= longest]
        if ys and len(ys) == len(pieces):
            ys = [ys[i] for i in keep_idx]
        pieces = [pieces[i] for i in keep_idx]

    if not ys or len(ys) != len(pieces):
        return pieces

    # (나) 자막이 주로 뜨는 높이를 학습한다 (긴 글자 = 대사일 확률이 높다).
    # 단 화면 UI 글자는 투표에서 뺀다 — 유튜브 제목
    # ('领足球队干农活|种地吧4 FULL| Become a', y30) 같은 게 섞이면 기준선이 위로 끌려가
    # 정작 진짜 자막(y50)이 경계 밖으로 밀려 초반에 통째로 버려진다.
    # 대사는 거의 순수 한자다 — 라틴문자·구분자가 섞이면 UI로 본다.
    for p, y in zip(pieces, ys):
        if len(p) < BAND_MIN_LEN or re.search(r"[A-Za-z|/]", p):
            continue
        core = re.sub(r"\s", "", p)
        hanzi = sum(1 for c in core if "一" <= c <= "鿿")
        if core and hanzi / len(core) >= 0.8:
            _band_ys.append(y)
    if len(_band_ys) < BAND_MIN_HITS:
        return pieces                            # 아직 학습 전이면 손대지 않는다

    ref = sorted(_band_ys)[len(_band_ys) // 2]   # 중앙값 = 자막 높이
    # 명패 자리에서 본 짧은 글자는 기억해 둔다 (다음엔 어디 뜨든 막기 위해)
    for p, y in zip(pieces, ys):
        if abs(y - ref) > BAND_TOL_PX and len(p) <= LABEL_MAX_LEN:
            _label_seen[p] += 1
    kept = [p for p, y in zip(pieces, ys)
            if abs(y - ref) <= BAND_TOL_PX
            and _label_seen.get(p, 0) < LABEL_MIN_FAR]

    # 자가 복구: 글자는 계속 잡히는데 전부 걸러내는 상태가 이어지면 기준선이 낡은 것이다
    # (영상을 바꿔 자막 위치가 달라진 경우). 그대로 두면 '번역이 아예 안 뜨는' 것처럼 보인다.
    global _blank_streak
    _blank_streak = 0 if kept else _blank_streak + 1
    if _blank_streak >= RESET_AFTER_BLANK:
        _band_ys.clear()
        _label_seen.clear()
        _blank_streak = 0
        return pieces                            # 이번 것은 살려 보내고 다시 학습
    return kept


def is_chinese_subtitle(text: str) -> bool:
    """한자 비율이 충분해야 진짜 자막으로 본다 (로고·잡음 조각 차단).

    숫자는 분모에서 뺀다 — '2005年'(한자 1/5자=0.2)이 걸려서 연도 자막이
    통째로 사라졌었다. 숫자를 빼면 '年' 하나가 100%가 되어 통과하고,
    '10-20M'·'1SOTMW-JS' 같은 진짜 잡음은 한자가 0이라 여전히 막힌다.
    """
    core = re.sub(r"[\s\d]+", "", text)
    if len(re.sub(r"\s+", "", text)) < 2 or not core:
        return False
    hanzi = sum(1 for c in core if "一" <= c <= "鿿")
    return hanzi / len(core) >= MIN_HANZI_RATIO


def llama_server_alive() -> bool:
    try:
        r = requests.get(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def ensure_llama_server() -> bool:
    """로컬 번역 서버가 없으면 띄운다. 성공(사용 가능)하면 True."""
    if llama_server_alive():
        return True
    if not (LLAMA_MODEL.exists() and LLAMA_EXE.exists()):
        return False
    print("[번역 엔진] 로컬 7B 서버 시작 중... (~10초)", flush=True)
    subprocess.Popen(
        [str(LLAMA_EXE), "-m", str(LLAMA_MODEL), "-ngl", str(LLAMA_NGL),
         "-c", "2048", "--port", str(LLAMA_PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(30):
        time.sleep(2)
        if llama_server_alive():
            return True
    return False


def pick_translator():
    """우선순위: 로컬 7B > Claude(키 있을 때) > 구글."""
    if ensure_llama_server():
        print("[번역 엔진] 로컬 7B (직접 파인튜닝, 구어체)", flush=True)
        return LocalTranslator(), "local-7b"
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("[번역 엔진] Claude (한국어 구어체)", flush=True)
        return ClaudeTranslator(), "claude"
    print("[번역 엔진] 구글 번역 (로컬 모델/모델 파일 없음)", flush=True)
    return Translator(), "google"


def select_region() -> dict:
    """전체 화면을 어둡게 덮고, 자막이 나오는 곳을 마우스 드래그로 지정."""
    sel = {}
    root = tk.Tk()
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.35)
    root.configure(bg="black", cursor="crosshair")

    canvas = tk.Canvas(root, bg="black", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    canvas.create_text(
        root.winfo_screenwidth() // 2, 80,
        text="영상 자막이 나오는 곳을 마우스로 드래그해서 지정하세요",
        font=("Malgun Gothic", 22, "bold"), fill="white",
    )

    state = {"x": 0, "y": 0, "rect": None}

    def on_press(e):
        state["x"], state["y"] = e.x_root, e.y_root
        state["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y,
                                                outline="red", width=3)

    def on_drag(e):
        if state["rect"]:
            canvas.coords(state["rect"], state["x"], state["y"], e.x, e.y)

    def on_release(e):
        x1, y1 = state["x"], state["y"]
        x2, y2 = e.x_root, e.y_root
        left, top = min(x1, x2), min(y1, y2)
        w, h = abs(x2 - x1), abs(y2 - y1)
        if w > 30 and h > 20:  # 너무 작은 드래그는 무시하고 다시 드래그 대기
            sel.update({"left": left, "top": top, "width": w, "height": h})
            root.destroy()

    canvas.bind("<Button-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.mainloop()
    if not sel:
        sys.exit("영역이 지정되지 않아 종료합니다.")
    return sel


def load_or_select_region(force_select: bool) -> dict:
    if not force_select and REGION_FILE.exists():
        return json.loads(REGION_FILE.read_text(encoding="utf-8"))
    region = select_region()
    REGION_FILE.write_text(json.dumps(region), encoding="utf-8")
    return region


class RegionOverlay:
    """지정한 자막 영역 바로 위에 번역문을 덮어서 보여주는 창.

    투명한 부분은 클릭이 아래로 통과되고, 보이는 부분(번역 박스와
    좌측 상단 손잡이 ⣿)은 마우스로 잡아서 옮길 수 있음. 옮기면
    캡처 영역도 함께 이동하고 region.json에 자동 저장됨.
    """

    TRANSPARENT = "#010203"  # 이 색으로 칠한 부분은 완전히 투명해짐

    def __init__(self, region: dict, collecting: bool = False):
        self.region = region
        self.collecting = collecting  # 수집 모드면 ● REC 토글 버튼 표시
        self.paused = False           # 수집 일시정지 상태 (버튼으로 토글)
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", self.TRANSPARENT)
        self.root.configure(bg=self.TRANSPARENT)
        self.root.geometry(f"{region['width']}x{region['height']}"
                           f"+{region['left']}+{region['top']}")

        self.canvas = tk.Canvas(self.root, bg=self.TRANSPARENT,
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._text = ""

        # 드래그로 이동 (투명 픽셀은 클릭이 통과되므로 보이는 부분만 잡힘)
        self.canvas.bind("<Button-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.root.bind("<Escape>", lambda e: self.root.destroy())

        # 캡처 제외 — 오버레이 자신이 OCR에 찍히는 되먹임 방지
        self.root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
        ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)

        self._redraw()

    GRIP = 26  # 손잡이 크기(px)

    def _drag_start(self, e):
        w, h = self.region["width"], self.region["height"]
        # 우측 상단 ✕: 프로그램 종료
        if e.x > w - self.GRIP - 6 and e.y < self.GRIP + 6:
            self.root.destroy()
            return
        # 수집 모드: ● REC / ❚❚ 정지 버튼 클릭 → 일시정지 토글
        g = self.GRIP
        if self.collecting and g + 6 <= e.x <= g + 106 and e.y <= g + 6:
            self.paused = not self.paused
            self._redraw()
            return
        # 우측 하단 모서리를 잡으면 크기 조절, 그 외는 이동
        self._resizing = e.x > w - self.GRIP - 6 and e.y > h - self.GRIP - 6
        self._ox, self._oy = e.x, e.y

    def _drag_move(self, e):
        if self._resizing:
            w = max(80, e.x)
            h = max(40, e.y)
            self.region = {**self.region, "width": w, "height": h}
            self.root.geometry(f"{w}x{h}")
            self._redraw()
        else:
            x = self.root.winfo_x() + e.x - self._ox
            y = self.root.winfo_y() + e.y - self._oy
            self.root.geometry(f"+{x}+{y}")

    def _drag_end(self, e):
        # 새 위치·크기를 캡처 영역에 반영하고 저장
        self.region = {**self.region,
                       "left": self.root.winfo_x(),
                       "top": self.root.winfo_y()}
        REGION_FILE.write_text(json.dumps(self.region), encoding="utf-8")

    def _redraw(self):
        self.canvas.delete("all")
        w, h = self.region["width"], self.region["height"]
        # 박스는 항상 보임: 검은 배경 + 테두리(이 테두리 안이 곧 OCR 영역)
        self.canvas.create_rectangle(0, 0, w, h, fill="black",
                                     outline="#666666", width=2)
        font_size = max(14, min(int(h * 0.4), 44))
        if self._text:
            self.canvas.create_text(
                w // 2, h // 2, text=self._text, fill="white", width=w - 20,
                font=("Malgun Gothic", -font_size, "bold"), justify="center",
            )
        else:
            self.canvas.create_text(
                w // 2, h // 2, text="자막 대기 중…", fill="#555555",
                width=w - 20, font=("Malgun Gothic", -font_size), justify="center",
            )
        # 좌측 상단 손잡이(이동) — 자막이 없을 때도 이걸 잡고 옮길 수 있음
        g = self.GRIP
        self.canvas.create_rectangle(0, 0, g, g, fill="#333333", outline="")
        self.canvas.create_text(g // 2, g // 2, text="⣿", fill="#aaaaaa",
                                font=("Segoe UI", 12))
        # 우측 하단 손잡이(크기 조절)
        self.canvas.create_rectangle(w - g, h - g, w, h,
                                     fill="#333333", outline="")
        self.canvas.create_text(w - g // 2, h - g // 2, text="◢",
                                fill="#aaaaaa", font=("Segoe UI", 11))
        # 우측 상단 ✕(종료)
        self.canvas.create_rectangle(w - g, 0, w, g, fill="#5a2222",
                                     outline="")
        self.canvas.create_text(w - g // 2, g // 2, text="✕",
                                fill="#ffaaaa", font=("Segoe UI", 11, "bold"))
        # 수집 모드: 일시정지/재개 토글 버튼
        if self.collecting:
            if self.paused:
                self.canvas.create_rectangle(g + 6, 0, g + 106, g,
                                             fill="#555533", outline="")
                self.canvas.create_text(g + 56, g // 2, text="❚❚ 정지됨",
                                        fill="#ffee58",
                                        font=("Segoe UI", 10, "bold"))
            else:
                self.canvas.create_rectangle(g + 6, 0, g + 106, g,
                                             fill="#3a1a1a", outline="")
                self.canvas.create_text(g + 56, g // 2, text="● REC",
                                        fill="#ff4444",
                                        font=("Segoe UI", 10, "bold"))

    def set_text(self, text: str):
        def apply():
            self._text = text
            self._redraw()
        self.root.after(0, apply)

    def run(self):
        # 200ms마다 깨어나서 Ctrl+C(KeyboardInterrupt)가 처리되게 함
        def poll():
            self.root.after(200, poll)
        poll()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass


def save_pair(source: str, translated: str, engine: str):
    """수집 모드: 원문-번역문 쌍을 JSONL로 저장."""
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source,
        "translation": translated,
        "engine": engine,
    }
    with COLLECT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def capture_loop(overlay: RegionOverlay, region: dict, collect: bool = False):
    # 첫 로딩이 느려서 스레드 안에서 import.
    # PaddleOCR: 예능의 장식 글꼴 자막도 잘 읽음 (EasyOCR은 신뢰도 0.0으로 실패).
    # enable_mkldnn=False는 Windows oneDNN 크래시 회피용.
    #
    # import 순서 중요: torch(cuDNN 9 내장)가 paddle(cuDNN 8)의 CUDA DLL보다
    # 먼저 로드되어야 함. paddle을 먼저 올리면 paddleocr가 내부적으로 부르는
    # torch가 DLL 충돌로 깨짐. (paddleocr import가 torch를 먼저 당겨오고,
    # paddle 자체는 그 뒤에 import해야 안전)
    import torch  # noqa: F401
    from paddleocr import PaddleOCR
    import paddle

    overlay.set_text("OCR 모델 로딩 중...")
    device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
    ocr = PaddleOCR(lang=OCR_LANG, device=device,
                    use_textline_orientation=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False, enable_mkldnn=False)

    # 우선순위: 로컬 7B(자동 기동) > Claude(키 있을 때) > 구글
    translator, engine = pick_translator()
    if collect:
        print(f"[수집 모드] 원문-번역 쌍을 저장합니다 -> {COLLECT_FILE}",
              flush=True)
    overlay.set_text("")

    # 번역 워커: 캡처 루프가 LLM 응답(150~600ms)을 기다리느라 멈추면
    # 그동안의 자막을 통째로 놓친다. 번역을 별도 스레드로 빼서 캡처는 계속 돈다.
    job_q: "queue.Queue[tuple]" = queue.Queue()
    # 최근 번역 이력 = 문맥. 4줄로 뒀더니 1.5배속에서 지연이 늘어 자막을 더 놓쳤다
    # (실측 중앙값: 0줄 179ms / 1줄 184ms / 2줄 213ms / 4줄 234ms).
    # 문맥 이득은 1~2줄에서 대부분 나오므로(走私 케이스는 1줄로 이미 해결) 2줄로 맞춘다.
    ctx_hist: "collections.deque[tuple[str, str]]" = collections.deque(maxlen=2)

    def _translate_worker():
        while True:
            text, _, ts = job_q.get()
            # 밀렸으면 최신 자막만 번역 (오래된 건 이미 화면에서 사라짐)
            while not job_q.empty():
                text, _, ts = job_q.get()
            t0 = time.perf_counter()
            try:
                # 이력 전체를 문맥으로 넘긴다(오래된 것부터). 한 줄만으론 부족하다.
                ctx = [p for p in ctx_hist if p[0] != text] or None
                out = translator.translate(text, prev=ctx)
            except Exception as e:
                print(f"[번역 실패] {e}", flush=True)
                continue
            print(f"[번역 {(time.perf_counter()-t0)*1000:.0f}ms] -> {out!r}",
                  flush=True)
            overlay.set_text(out)
            translated_box[0] = (text, out, ts)
            ctx_hist.append((text, out))

    translated_box = [None]   # 워커가 채우는 최신 번역 (수집 모드가 참조)
    threading.Thread(target=_translate_worker, daemon=True).start()
    # _glossary_worker(Gemini 자동 등록)는 띄우지 않는다 — 위 translate() 주석 참조.

    with mss() as sct:
        prev_gray = None
        last_text = ""
        last_raw = ""
        skip_streak = 0
        pending = None  # 수집 모드: (자막, 번역, 표시 시작 시각)

        while True:
            # 사용자가 박스를 옮겼으면 새 위치를 따라감
            frame = np.array(sct.grab(overlay.region))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)

            # 화면이 거의 안 바뀌었으면 OCR 생략 (GPU 절약).
            # "의미 있게 변한 픽셀의 비율"로 판단해 자막 등장에 민감하게 반응하고,
            # 그래도 놓칠 수 있으니 FORCE_OCR_EVERY번에 한 번은 무조건 OCR.
            # (크기 조절 직후에는 프레임 크기가 달라지므로 비교 생략)
            if prev_gray is not None and prev_gray.shape == gray.shape:
                changed = (cv2.absdiff(gray, prev_gray) > 20).mean()
                if changed < CHANGED_PIXEL_RATIO and skip_streak < FORCE_OCR_EVERY:
                    skip_streak += 1
                    time.sleep(OCR_INTERVAL)
                    continue
            skip_streak = 0
            prev_gray = gray

            t0 = time.perf_counter()
            page = ocr.predict(cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR))[0]
            results = list(zip(page["rec_texts"], page["rec_scores"]))
            # 글자마다 화면 세로 위치도 같이 받는다 — 자막인지 명패인지 가르는 데 쓴다
            boxes = page.get("rec_polys") or page.get("dt_polys") or []
            ys = [float(np.mean([pt[1] for pt in b])) for b in boxes]
            ocr_ms = (time.perf_counter() - t0) * 1000

            # 진단 로그: 신뢰도 미달로 걸러진 것까지 전부 기록.
            # y=화면 세로 위치 — 자막과 명패를 가르는 기준이라 같이 찍는다.
            raw = " | ".join(
                f"{t.strip()!r}({conf:.2f}"
                f"{'' if conf >= MIN_CONFIDENCE else ' 제외'}"
                f"{f',y{ys[i]:.0f}' if i < len(ys) else ''})"
                for i, (t, conf) in enumerate(results))
            if raw != last_raw:
                last_raw = raw
                print(f"[인식 {ocr_ms:.0f}ms] {raw or '(없음)'}", flush=True)

            # 조각을 '합치기 전에' 거른다. 화면 곳곳의 로고·로마자 워터마크
            # (HOUDOUMEN, Desert Oasis, BURGERS, 낱글자 H/E/N …)가 진짜 자막과
            # 한 줄로 합쳐지면, 합친 결과는 한자 비율을 통과해버려 그대로 번역된다.
            # 그 결과 엉뚱한 자막이 뜨고 문장이 길어져 응답도 2~3초로 느려졌다.
            # 신뢰도 필터를 통과한 조각만 위치와 짝지어 둔다
            keep = [i for i, (_, c) in enumerate(results) if c >= MIN_CONFIDENCE]
            pieces = [results[i][0].strip() for i in keep]
            piece_ys = [ys[i] for i in keep] if len(ys) == len(results) else None
            if piece_ys is not None:
                piece_ys = [y for p, y in zip(pieces, piece_ys) if has_hanzi(p)]
            pieces = [p for p in pieces if has_hanzi(p)]
            pieces = drop_furniture(pieces, piece_ys)   # 명패·로고 제거
            text = " ".join(p for p in pieces if p).strip()

            # 번역문은 지우지 않고 다음 자막이 올 때까지 유지.
            # 완전 일치 대신 유사도 판정 — OCR 흔들림으로 인한 재번역 방지
            if len(text) >= 2 and is_chinese_subtitle(text) \
                    and not same_subtitle(text, last_text):
                last_text = text
                now = time.time()

                # 이전 자막의 표시가 끝났으므로 그 원문-번역 쌍을 저장
                if collect and not overlay.paused and pending is not None:
                    # 번역은 워커가 비동기로 채우므로 최신 결과에서 가져온다
                    done = translated_box[0]
                    prev_tr = (done[1] if done and done[0] == pending[0]
                               else None)
                    if prev_tr:
                        save_pair(pending[0], prev_tr, engine)

                # 번역은 워커에 넘기고 즉시 다음 프레임을 잡으러 간다.
                # (여기서 기다리면 그 사이 자막이 바뀌어 통째로 놓친다 —
                #  특히 1.5배속에서 치명적)
                # 문맥(최근 4줄)은 워커가 ctx_hist 로 직접 관리한다.
                # 예전엔 여기서 '직전 자막의 번역이 정확히 끝났을 때'만 한 줄 넘겼는데,
                # 1.5배속에선 워커가 밀린 자막을 건너뛰어 그 조건이 자주 깨졌고,
                # 결국 문맥 없이 번역되는 일이 잦았다.
                job_q.put((text, None, now))
                pending = (text, None, now)

            time.sleep(OCR_INTERVAL)


def main():
    collect = "--collect" in sys.argv
    region = load_or_select_region("--select" in sys.argv)
    overlay = RegionOverlay(region, collecting=collect)
    threading.Thread(target=capture_loop, args=(overlay, region, collect),
                     daemon=True).start()
    overlay.run()


if __name__ == "__main__":
    main()
