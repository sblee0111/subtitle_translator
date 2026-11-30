# -*- coding: utf-8 -*-
r"""용어집 — 모델이 못 배운 어휘를 번역 직전에 바로잡는다.

배경(2026-07-26 실측):
  - 고유명사는 학습 데이터에 **20회 이상** 나와야 모델이 기억한다.
    (晧运 77회→정확 / 后陡门 8회→'후두문'으로 틀림)
  - 그런데 새 시즌 출연진(图图·特特·小江…)은 학습 데이터에 **0건**이라
    아무리 재학습해도 못 맞힌다. 영상을 더 모아도 소용없다
    (편당 새 어휘가 48.9개→5.9개로 포화).
  → 학습이 아니라 '번역 직전 치환'으로 푼다. 원문 치환 + 표기 고정 지시로 10/11 성공.

안전장치(중요):
  1. **jieba 토큰 경계로만 치환.** 단순 문자열 치환이면 无忧(이름)을 바꿀 때
     无忧无虑(근심 없이)까지 깨진다. 토큰이 다르므로 경계 기준이면 안전하다.
  2. **이미 학습된 단어(20회+)는 절대 건드리지 않는다.** 그런 단어는 모델이 이미 알고,
     흔한 만큼 다의어일 확률이 높다(亲=직접/사랑하는/여러분, 挂了, 东西…).
  3. 새 이름은 **호칭 패턴**(叫我X·我叫X…)에서만 발굴한다. 아무 데서나 줍지 않는다.
"""
import json
import re
from pathlib import Path

import jieba

jieba.setLogLevel(60)

ROOT = Path(__file__).parent
GLOSS_FILE = ROOT / "dataset" / "glossary.json"
KNOWN_FILE = ROOT / "dataset" / "known_words.json"

# 이름이 '소개되는' 자리. 여기서만 새 이름을 발굴한다.
# 이름 자체는 정규식으로 자르지 않는다 — `喊我无忧就行` 에서 '无忧就行'까지 삼켰다.
# 대신 이 표지 '뒤에 오는 jieba 낱말'을 이름으로 본다.
NAME_INTRO = re.compile(
    r"(?:叫我|我叫|喊我|我是|称呼我|叫他|叫她"
    r"|小名叫|名字叫|外号叫|名叫|昵称叫|大名叫)")

_known: set[str] = set()
_gloss: dict[str, str] = {}


def load() -> None:
    """용어집과 '이미 학습된 단어' 목록을 읽어들인다."""
    global _known, _gloss
    if KNOWN_FILE.exists():
        _known = set(json.loads(KNOWN_FILE.read_text(encoding="utf-8")))
    if GLOSS_FILE.exists():
        _gloss = json.loads(GLOSS_FILE.read_text(encoding="utf-8"))
    for w in _gloss:                      # 용어집 표제어는 jieba가 한 덩어리로 끊게
        jieba.add_word(w)


def save() -> None:
    GLOSS_FILE.parent.mkdir(exist_ok=True)
    GLOSS_FILE.write_text(
        json.dumps(_gloss, ensure_ascii=False, indent=1, sort_keys=True),
        encoding="utf-8")


def learn(zh: str, ko: str) -> None:
    """새 대응을 용어집에 넣는다(이미 학습된 흔한 단어는 거부)."""
    if not zh or not ko or zh in _known:
        return
    if _gloss.get(zh) == ko:
        return
    _gloss[zh] = ko
    jieba.add_word(zh)
    save()


# 조사·대명사·부사 등 기능어 품사. 고유명사 후보를 만들 때 이런 건 끼워넣지 않는다.
# jieba 품사는 uj·ug·rr 처럼 두 글자도 있어서 **첫 글자로** 판정한다.
# (이걸 놓쳐 조사 的(uj)가 후보에 섞여 '的英文歌翻译成中文' 같은 토막이 나왔다)
FUNC_POS = set("rpducyeowmqtfz")   # a(형용사)·v(동사)는 빼면 안 됨: 便衣·高周转이 누락된다


def _is_rare_hanzi(w: str) -> bool:
    return bool(w) and w[0] >= "一" and w not in _known


def _candidates(zh: str) -> list[str]:
    """모델이 모를 법한 어휘. 붙어 있는 미등록 조각은 하나로 합친다.

    jieba가 낯선 고유명사를 쪼개기 때문이다(后陡门 → 后 + 陡门).
    쪼갠 채로 두면 '陡门'만 조회하게 되어 엉뚱한 뜻이 들어온다.
    단, 기능어(他·地·就·是…)까지 삼키면 후보가 문장 토막이 되므로 품사로 걸러낸다.
    """
    import jieba.posseg as pg

    out, run, has_core = [], "", False
    for w, flag in pg.cut(zh):
        usable = (_is_rare_hanzi(w) and flag[:1] not in FUNC_POS)
        if usable:
            run += w
            has_core = has_core or len(w) >= 2
        else:
            if len(run) >= 2 and has_core:
                out.append(run)
            run, has_core = "", False
    if len(run) >= 2 and has_core:
        out.append(run)
    return out


def annotate(zh: str) -> tuple[str, str, list[str]]:
    """번역 직전 처리.

    반환: (모델에 넣을 원문, 시스템 프롬프트에 덧붙일 표기고정 문구, 미등록 어휘)
      - 용어집에 있는 낱말은 한글 표기로 미리 바꾼다(토큰 경계 기준).
      - 호칭 패턴에 걸린 새 이름은 병음 자동 음차로 즉석 등록한다.
      - 그 외 미등록 어휘는 나중에 Gemini로 채우도록 목록만 돌려준다.
    """
    # 1) 호칭 표지 '바로 뒤에 오는 낱말'을 새 이름으로 보고 자동 음차 등록
    spans = list(jieba.tokenize(zh))          # (낱말, 시작, 끝)
    for m in NAME_INTRO.finditer(zh):
        name = next((w for w, s, _ in spans
                     if s == m.end() and len(w) >= 2 and _is_rare_hanzi(w)), None)
        if not name or name in _gloss:
            continue
        try:
            from hanzi_hangul import to_hangul
            ko = to_hangul(name)
        except Exception:
            continue
        if ko and ko != name:
            learn(name, ko)
        spans = list(jieba.tokenize(zh))       # 새 낱말 등록 후 재분절

    # 2) 토큰 경계로만 치환 (문자열 치환은 无忧/无忧无虑 같은 걸 깨뜨린다)
    out, pinned = [], []
    for tok in jieba.cut(zh):
        ko = _gloss.get(tok)
        if ko and tok not in _known:
            out.append(ko)
            pinned.append(ko)
        else:
            out.append(tok)
    src = "".join(out)

    pin = ""
    if pinned:
        pin = ("\n\n[표기 고정] " + ", ".join(dict.fromkeys(pinned))
               + " — 이 한글 표기를 절대 바꾸지 말고 그대로 쓰세요.")

    unknown = [w for w in _candidates(zh) if w not in _gloss]
    return src, pin, unknown


load()

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for t in (sys.argv[1:] or
              ["可以叫我图图", "他从小无忧无虑地长大", "然后大家喊我无忧就行",
               "我们今天去大棚", "我们后陡门"]):
        s, p, u = annotate(t)
        print(f"{t}\n   → 원문 {s}\n   → 고정 {p.strip() or '-'}\n   → 미등록 {u}")
