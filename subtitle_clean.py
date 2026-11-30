# -*- coding: utf-8 -*-
"""자막 원문(中) 정제 — 학습(build_dataset.py)과 추론(main.py)이 공유.

두 곳이 따로 정규식을 들고 있으면 학습 입력과 실제 입력이 어긋난다.
(모델은 깨끗한 문장으로 배웠는데 실전에선 워터마크가 붙은 문장이 들어옴)
반드시 이 모듈 하나만 고칠 것.
"""
import re

# 방송사·협찬 워터마크. OCR이 글자를 자주 뭉개므로 변형까지 흡수한다.
JUNK = re.compile(
    r"芒果tv|会员抢先看|VIP看大结局|皮炎平|AQUAFINA|阿维塔|新浪娱乐|"
    r"CHAZY|SVIP|H!6|HI6|H16|DIDA|RIO微醺|SATURDAY|"
    # 보물찾기(忙忙碌碌寻宝藏) 로고. OCR이 TREASURE를 TRCASURE/THEASURE/TREURE로,
    # HUNT2를 HUN 등으로 뭉갠다. (?-i:...)로 대문자만 잡아 'enjoy'·'POOL' 같은
    # 실제 대사 영단어는 건드리지 않는다.
    r"(?-i:CRAZY?|HUNT?\d?|T[RH][A-Z]ASUR\w?|TREURE)|"
    # 협찬 브랜드가 대사 줄에 그대로 붙어 나오는 것들 (번역문엔 없음)
    # 주의: 奥德赛·淘宝·快递는 실제 대사에도 쓰이므로 넣지 말 것
    r"安慕希?|可爱多|送重要物品，?用?闪送。?|闪送|迪达|美年达|元气森林|"
    # 런닝맨 중국판(奔跑吧)
    r"Keep ?Run+ing|王老吉|WALOV[I!]?|王老士|王的荔?汁|"
    # 농사짓자(种地吧). 로마자 로고 ZHONGDIBA를 ZHONGD/ZHONGDIR/ZBONGDIBA 등으로 뭉갠다.
    r"(?-i:ZHON\w*|\w*ONGDIB\w*)|"
    # 种地吧 고정 슬로건이 자막에 박힌다. 항상 세트로 나오므로 워터마크.
    # '努力奋斗'는 일반 대사로도 쓰이므로 '勤劳开垦' 뒤에 붙은 세트일 때만 함께 제거.
    r"精耕细作|挥洒汗水|勤劳开垦(?:\s*努力奋斗)?|"
    # 대탈출(密室大逃脱). OCR이 "GREAT ESCAPE" 로고를 극도로 다양하게 뭉갠다:
    #   GREAT/OREAT/GRSAT/ORBAT/GREAY/BREAT/DREAT... ESCAPE/SSCAPE/RSCAPE/EBGAPE...
    #   붙은 GREATESCAPE, 줄 끝에 잘린 GREAT ESC 도 흔하다.
    # (?-i:)로 대문자만 잡아 소문자 'escape'·'cape' 대사는 보존한다.
    # GREAT 뒤에 ESC…가 붙으면 함께 제거하되, 독립 ESC(게임 조작키)는 남긴다.
    r"(?-i:GREATES\w*|[GOBD][RN][A-Z]A[TY](?:\s*ESC\w*)?|[A-Z]{0,3}[CG]APES?)|"
    # 우리의 기숙사(我们的宿舍) — "Welcome Home"가 매 프레임 박혀 있고
    # OCR이 Welcom/Welcame/Weleomeltme/Hone/fome/THome 등으로 제각각 읽는다
    r"Wel[a-z]{0,3}m[e2]?\w*|Tiome|\b[HhTtFf]{1,2}[oi]?[mn]e\b",
    re.IGNORECASE)

# 출연자 이름은 지우지 않는다.
#
# 예전에는 화자 라벨로 보고 원문에서 지웠는데, 이름은 대사의 일부이기도 해서
# 멀쩡한 문장이 껍데기가 됐다(604쌍 오염):
#     원문 "杨迪 小王安宇"        -> "小"        / 번역 "우리의 왕안위입니다"
#     원문 "万妮达 王安字 庞博 武艺" -> ""         / 번역 "완니다, 왕안위, 팡보, 우이"
# 원문엔 없는 이름이 번역에만 남아, 모델에게 이름을 지어내라고 가르치는 꼴이었다.
# 이름을 남겨두면 (a) 라벨일 땐 번역문에 없으므로 무시하는 법을,
# (b) 진짜 호명일 땐 杨迪->양디 대응을 배운다. 추론 때 OCR도 똑같이 이름을 읽으므로
# 학습·추론 입력이 일치한다.


# 번체(繁體) → 간체 변환. 학습 데이터의 99.95%가 간체라, 번체 자막(대만 드라마 등)이
# 그대로 들어오면 모델이 파인튜닝에서 본 적 없는 입력을 받아 품질이 무너진다.
# 간체 입력엔 변환이 항등이라 부작용 없음.
try:
    from opencc import OpenCC
    _t2s = OpenCC("t2s")
except Exception:      # opencc 미설치 환경에서도 동작은 하도록
    _t2s = None


def clean_source(s: str) -> str:
    """OCR이 읽은 중국어 자막에서 워터마크를 걷어낸다 (이름·대사는 보존)."""
    if _t2s is not None:
        s = _t2s.convert(s)
    return re.sub(r"\s+", " ", JUNK.sub("", s)).strip()
