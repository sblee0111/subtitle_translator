# -*- coding: utf-8 -*-
r"""중국어 고유명사 → 한글 음차 자동 변환 (외래어 표기법: 중국어 표기 세칙 기준).

왜 필요한가:
  용어집(수작업 목록)은 '새로 나온 이름'을 절대 따라잡지 못한다. 새 시즌이 나오면
  出연진이 통째로 바뀌고, 그때마다 사람이 목록을 채워야 한다.
  병음은 기계적으로 뽑히므로, 병음→한글 규칙을 한 번 만들어두면
  **처음 보는 이름도 자동으로 일관된 표기**가 나온다.

한계(중요):
  - 이 변환은 '음차'만 한다. 의역이 관례인 것(中餐厅=중식당)은 용어집이 담당.
  - 일반어와 겹치는 표기(无忧=근심 없이 vs 이름 우유)는 여기서 판단하지 않는다.
    호출하는 쪽이 '이름 문맥'인지 먼저 가려야 한다.
"""
from pypinyin import Style, pinyin

# 성모(초성)
INITIALS = {
    "b": "ㅂ", "p": "ㅍ", "m": "ㅁ", "f": "ㅍ",
    "d": "ㄷ", "t": "ㅌ", "n": "ㄴ", "l": "ㄹ",
    "g": "ㄱ", "k": "ㅋ", "h": "ㅎ",
    "j": "ㅈ", "q": "ㅊ", "x": "ㅅ",
    "zh": "ㅈ", "ch": "ㅊ", "sh": "ㅅ", "r": "ㄹ",
    "z": "ㅉ", "c": "ㅊ", "s": "ㅆ",
}
# 운모(중성+종성) → (중성, 종성)
FINALS = {
    "a": ("ㅏ", ""), "o": ("ㅗ", ""), "e": ("ㅓ", ""), "ê": ("ㅔ", ""),
    "i": ("ㅣ", ""), "u": ("ㅜ", ""), "v": ("ㅟ", ""),
    "ai": ("ㅏ", "") , "ei": ("ㅔ", ""), "ao": ("ㅏ", ""), "ou": ("ㅓ", ""),
    "an": ("ㅏ", "ㄴ"), "en": ("ㅓ", "ㄴ"), "ang": ("ㅏ", "ㅇ"),
    "eng": ("ㅓ", "ㅇ"), "ong": ("ㅜ", "ㅇ"), "er": ("ㅓ", "ㄹ"),
    "ia": ("ㅑ", ""), "ie": ("ㅖ", ""), "iao": ("ㅑ", ""), "iu": ("ㅠ", ""),
    "ian": ("ㅖ", "ㄴ"), "in": ("ㅣ", "ㄴ"), "iang": ("ㅑ", "ㅇ"),
    "ing": ("ㅣ", "ㅇ"), "iong": ("ㅠ", "ㅇ"),
    "ua": ("ㅘ", ""), "uo": ("ㅝ", ""), "uai": ("ㅘ", ""), "ui": ("ㅞ", ""),
    "uan": ("ㅘ", "ㄴ"), "un": ("ㅜ", "ㄴ"), "uang": ("ㅘ", "ㅇ"),
    "ueng": ("ㅝ", "ㅇ"),
    "ve": ("ㅞ", ""), "van": ("ㅟ", ""), "vn": ("ㅟ", "ㄴ"),
    "ue": ("ㅞ", ""), "uen": ("ㅝ", "ㄴ"),
}
# 이중모음은 뒤에 따로 음절이 붙는다: ai=아이, ei=에이, ao=아오, ou=어우 …
TAIL = {"ai": "이", "ei": "이", "ao": "오", "ou": "우",
        "iao": "오", "uai": "이", "ui": "이", "van": "안"}
# y/w 로 시작하는 표기를 i/u/v 계열로 되돌린다
YW = {
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iu",
    "yan": "ian", "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui",
    "wan": "uan", "wen": "uen", "wang": "uang", "weng": "ueng",
}
CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
# ★리스트여야 한다. "".join(...) 으로 만들면 맨 앞 빈 문자열이 사라져
#   종성 인덱스가 전부 한 칸씩 밀린다(왕→왔, 장→잤 같은 깨짐의 원인이었음).
JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ",
        "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ",
        "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]


def _compose(cho: str, jung: str, jong: str = "") -> str:
    """초·중·종성 자모를 한 글자로 합친다."""
    return chr(0xAC00 + (CHO.index(cho) * 21 + JUNG.index(jung)) * 28
               + JONG.index(jong or ""))


def syllable_to_hangul(syl: str) -> str:
    """병음 한 음절 → 한글 (예: xiao→샤오, zhong→중, hou→허우)."""
    s = YW.get(syl, syl)
    init = ""
    for cand in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
                 "g", "k", "h", "j", "q", "x", "r", "z", "c", "s"):
        if s.startswith(cand):
            init, s = cand, s[len(cand):]
            break
    # 병음 표기 규칙: j·q·x·y 뒤에서는 u 가 실제로 ü 다 (xu=쉬, jun=쥔)
    if init in ("j", "q", "x") and s.startswith("u"):
        s = "v" + s[1:]
    if not s:                       # zhi/chi/shi/ri/zi/ci/si 처럼 운모가 i 하나
        s = "i"
    # 권설음·설치음 뒤의 i 는 '으' 소리
    if s == "i" and init in ("zh", "ch", "sh", "r", "z", "c", "s"):
        return _compose(INITIALS[init], "ㅡ")
    jung, jong = FINALS.get(s, ("ㅡ", ""))
    # 자음 뒤의 -ui 는 '우이'다 — 桂=구이, 水=수이, 会=후이 ('궤이·쉐이'가 아니다).
    # 홀로 쓰인 wei 는 '웨이'라서(魏=웨이) 자음이 있을 때만 바꾼다.
    if s == "ui" and init:
        jung = "ㅜ"
    # j·q·x 뒤에서는 i 활음이 흡수된다: jiang=장(쟝X), jia=자, jie=제.
    # 단 iao 는 예외 — 小=샤오, 桥=차오 처럼 활음이 살아남는다.
    # ★x(ㅅ)는 여기 넣으면 안 된다. 표기법이 활음을 죽이는 건 ㅈ·ㅉ·ㅊ 뒤뿐이라
    #   x는 그대로 살아있다 — 夏=샤(사 아님), 谢=셰(세 아님).
    if init in ("j", "q") and s != "iao":
        jung = {"ㅑ": "ㅏ", "ㅕ": "ㅓ", "ㅛ": "ㅗ", "ㅠ": "ㅜ",
                "ㅖ": "ㅔ"}.get(jung, jung)
    cho = INITIALS.get(init, "ㅇ")
    out = _compose(cho, jung, jong)
    if s in TAIL:                   # 아이·아오·어우 처럼 한 글자가 더 붙는 경우
        out += TAIL[s]
    return out


def to_hangul(word: str) -> str:
    """한자 낱말 → 한글 음차 (한자가 아닌 글자는 그대로 둔다)."""
    out = []
    for ch in word:
        if "一" <= ch <= "鿿":
            p = pinyin(ch, style=Style.NORMAL, errors="ignore")
            out.append(syllable_to_hangul(p[0][0]) if p else ch)
        else:
            out.append(ch)
    return "".join(out)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for w in sys.argv[1:] or ["图图", "亮亮", "后陡门", "宏景八中", "赵一博"]:
        print(f"{w} -> {to_hangul(w)}")
