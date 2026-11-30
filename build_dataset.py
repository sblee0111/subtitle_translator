# -*- coding: utf-8 -*-
r"""data/*.jsonl 의 (중국어 자막, 구어체 번역) 쌍을 학습용 데이터셋으로 통합.

v2 (2026-07-11):
- 노이즈 청소: 번역문에 남은 워터마크/한자/원문에 없는 영단어 조각을 걸러냄
  (모델이 'gages' 같은 쓰레기를 배우던 원인 제거)
- 문맥 인식 형식: 직전 자막(8초 이내)을 입력에 포함 → 말투·대명사 일관성 학습
  * 앱(main.py)도 다음 모델부터 같은 형식으로 호출해야 함

- 결과: dataset/train.jsonl  (SFT chat 형식, 문맥 포함)
       dataset/train_pairs.jsonl (단순 中→韓 쌍, 검수용)
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "dataset"
OUT_DIR.mkdir(exist_ok=True)

from subtitle_clean import JUNK, clean_source  # main.py와 공유 (반드시 같은 규칙)

SYSTEM = ("당신은 중국 예능 자막을 자연스러운 한국어 구어체로 번역하는 "
          "전문 번역가입니다. 짧고 생동감 있는 입말로 번역하세요. "
          "[이전]은 흐름 참고용이고, [현재] 자막만 번역해 출력하세요.")

HANGUL = re.compile(r"[가-힣]")
HANZI = re.compile(r"[一-鿿]")
LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
CTX_GAP_SEC = 8   # 직전 자막이 이 간격 안이면 문맥으로 포함


# 인명 표기 통일: 같은 사람이 음차(황샤오밍)와 한자음(황효명)으로 뒤섞여 있었다.
# 모델이 두 표기를 다 배워 출력이 흔들리므로, 한국 매체 관례인 음차로 고정한다.
# 치환은 '원문에 그 사람의 한자 이름이 있을 때만' 하므로
# 주심(심판)·이천(지명)·백록(흰 사슴) 같은 일반어를 잘못 건드리지 않는다.
NAME_CANON = {
    "黄晓明": ("황샤오밍", ["황효명"]),
    "王俊凯": ("왕쥔카이", ["왕준개", "왕준카이"]),
    "张真源": ("장전위안", ["장진원"]),
    "李雪琴": ("리쉐친", ["이설금"]),
    "郑恺": ("정카이", ["정개"]),
    "宋亚轩": ("쑹야쉬안", ["송아헌"]),
    "吴泽林": ("우쩌린", ["오택림"]),
    "范丞丞": ("판청청", ["범승승"]),
    "周深": ("저우선", ["주심"]),
    "李晨": ("리천", ["이천"]),
    "黄子弘凡": ("황쯔훙판", ["황자홍범"]),
    "辛云来": ("신윈라이", ["신운래"]),
    "翟潇闻": ("자이샤오원", ["자소문"]),
    "白鹿": ("바이루", ["백록"]),
    "陈哲远": ("천저위안", ["천철원"]),
    "丁程鑫": ("딩청신", ["정정흠", "정청신"]),
    "张颜齐": ("장옌치", ["장안제"]),
    "唐九洲": ("탕주저우", ["당구주"]),
    "大张伟": ("다장웨이", ["대장위"]),
    "张婧仪": ("장징이", ["장정의"]),
    "庾澄庆": ("위청칭", ["유징경"]),
    "武艺": ("우이", ["무예"]),
    "田曦薇": ("톈시웨이", ["전희미"]),
    "王安宇": ("왕안위", ["왕안우"]),
    "杨迪": ("양디", ["양적"]),
    "李小冉": ("리샤오란", ["이소염"]),
    "章若楠": ("장뤄난", ["장약남"]),
    "孙怡": ("쑨이", ["손이"]),
    "刘耀文": ("류야오원", ["유요문"]),
    "王星越": ("왕싱웨", ["왕싱웨이", "왕성월"]),
    "高瀚宇": ("가오한위", ["고한우"]),
    "许魏洲": ("쉬웨이저우", ["허위주"]),
    "徐志胜": ("쉬즈성", ["서지승", "쉬즈셩"]),
    "苗苗": ("먀오먀오", ["묘묘"]),
    "靳梦佳": ("진멍자", ["근몽가"]),
    "王迅": ("왕쉰", ["왕신"]),
    # 농사짓자(种地吧) 출연진. 赵는 음차 '자오'로 통일(赵一博=자오이보와 일관)
    "赵小童": ("자오샤오퉁", ["조샤오퉁", "조소동"]),  # 애칭 '샤오퉁' 유지
    # 순수 애칭 '소동'(성 없이)은 안 넣는다: 흔한 일반어 騷動(소동)과 충돌
    "卓沅": ("줘위안", ["탁원"]),
    "陈少熙": ("천샤오시", ["천사오시"]),
    "鹭卓": ("루줘", ["노탁", "육탁"]),
    "龚俊": ("궁쥔", ["공준"]),
    "呼兰": ("후란", ["호란"]),
    "周培中": ("저우페이중", ["주배중"]),
    # 农사 프로그램(种地吧) 주요 출연진 — 성명형 한자음을 음차로 통일 (애칭은 유지)
    "赵一博": ("자오이보", ["조일박", "조일보"]),
    "蒋敦豪": ("장둔하오", ["장돈호"]),
    "李耕耘": ("리겅윈", ["이경운"]),
    "何浩楠": ("허하오난", ["하호남"]),
    "李昊": ("리하오", ["이호"]),   # '이호'는 李昊 줄에서만 치환 → 일반어 '2호'와 무관
    "王一珩": ("왕이헝", ["왕일형"]),
    "陈山熙": ("천샤오시", ["천사오시"]),  # 陈少熙의 OCR 오독본(山=少)
    # 赵小童의 한자음 '소동'은 넣지 않는다: 일반어 騷動(소동)과 겹칠 위험
    "徐梦洁": ("쉬멍지에", ["쉬멍제", "서몽결"]),
    "沈梦辰": ("선멍천", ["션멍천"]),
    "中餐厅": ("중식당", ["중찬팅"]),   # 프로그램명: 의역으로 통일 (음차 '중찬팅' 흡수)
    # 드라마(test85/86) 남주 — 4곳 '루시샤오' vs 1곳 '육서효'(한자음) 흔들림 확인 후 통일
    "陆西骁": ("루시샤오", ["육서효"]),
    # 드라마(test82~84) 회사명 晧运 — OCR로 晧运/皓运/哈运 세 형태가 섞이고
    # 번역도 하오윈(다수)/호운/하운/하이윈 네 갈래로 흔들림. 다수인 '하오윈'으로 통일
    "晧运": ("하오윈", ["호운", "하운", "하이윈"]),
    "皓运": ("하오윈", ["호운", "하운", "하이윈"]),
    "哈运": ("하오윈", ["호운", "하운", "하이윈"]),
    # 드라마(test87/88) — 조연 骆河: 뤄허(다수)/루오허/낙하/루허 네 갈래 → 뤄허로 통일
    "骆河": ("뤄허", ["루오허", "낙하", "루허"]),
    # 周挽은 위(test85/86)에서 저우완으로 잡았으나 test87에 '주완' 표기가 새로 등장.
    # 아래 SUBFIX/여기 variants로 저완·주완 모두 저우완에 흡수시킨다.
    "周挽": ("저우완", ["저완", "주완", "주만"]),
    # 아래는 의도적으로 넣지 않는다 — 한자음/음차 표기가 일반어와 겹쳐 위험:
    #   李维嘉('이유가') : 原因是什么 -> "이유가 뭐예요?"
    #   沙溢  ('사이')   : 표기가 사일/사이/샤이로 갈리나 '사이'가 관계어(우리 사이)와 충돌
}

# 부분 음차 통일: 이름 일부만 다르게 옮긴 경우. (canon, variants) 구조로는
# 한 인물을 두 목표(성 있는 '리쉐친' vs 애칭 '쉐친')로 못 보내므로 별도 처리.
# 예능에서 성 뗀 애칭('쉐친아')은 자연스러우므로 유지하고, 雪의 음차(쉬에→쉐)만 맞춘다.
#   리쉬에친 -> 리쉐친,  쉬에친 -> 쉐친  (둘 다 아래 한 줄로 해결)
NAME_SUBFIX = {
    "李雪琴": [("쉬에친", "쉐친")],
    # 陈少熙 애칭 '소희'(한국 이름과 겹침)를 음차 '샤오시'로. 성명형 '천샤오시'는 NAME_CANON이 처리
    "陈少熙": [("소희", "샤오시")],
}


def normalize_name_subfix(zh: str, ko: str) -> str:
    for hanzi, subs in NAME_SUBFIX.items():
        if hanzi not in zh:
            continue
        for old, new in subs:
            ko = ko.replace(old, new)
    return ko


def normalize_names(zh: str, ko: str) -> str:
    for hanzi, (canon, variants) in NAME_CANON.items():
        if hanzi not in zh:
            continue
        for v in variants:
            ko = ko.replace(v, canon)
    return ko


def clean_target(t: str) -> str:
    # [장면 설명] 태그 전부 제거(접두뿐 아니라 중간·복수도). 화면 자막이지 대사가 아니라,
    # 남겨두면 모델이 엉뚱한 대괄호를 출력하게 학습된다. 통째 태그면 빈 문장→쌍에서 탈락.
    t = re.sub(r"\[[^\]]*\]\s*", "", t).strip()
    t = JUNK.sub("", t)                         # 번역문에 샌 워터마크 제거
    # 발화자 표기(导演 등)가 호칭으로 오역된 접두어 제거
    t = re.sub(r"^(감독님?|연출|해설)\s*[,:]\s*", "", t)
    return re.sub(r"\s+", " ", t).strip()


def is_noisy(zh: str, ko: str) -> bool:
    """모델에 나쁜 걸 가르치는 쌍 판정."""
    if len(HANZI.findall(ko)) >= 2:            # 번역에 한자 유출
        return True
    n_hangul = len(HANGUL.findall(ko))
    n_digit = sum(c.isdigit() for c in ko)
    if n_hangul == 0 and n_digit < len(ko) * 0.5:   # 한글도 숫자도 아님
        return True
    if len(ko) >= 6 and n_hangul < len(ko) * 0.25:  # 한글 비율 너무 낮음
        return True
    zh_low = zh.lower()
    for w in LATIN_WORD.findall(ko):           # 원문에 없는 영단어 조각
        if w.lower() not in zh_low:
            return True
    return False


# OCR 품질 미달로 학습에서 제외하는 영상 (대탈출류 어두운 화면 — 줄밀림 오역 다수)
EXCLUDE = {"chinese_test23"}

# 홀드아웃 평가셋(eval_keys.json)은 학습에서 영구 제외 — 데이터 추가·재빌드에도 안 섞임
EVAL_KEYS_FILE = OUT_DIR / "eval_keys.json"
EVAL_KEYS = set()
if EVAL_KEYS_FILE.exists():
    EVAL_KEYS = {(s, t) for s, t in json.loads(EVAL_KEYS_FILE.read_text(encoding="utf-8"))}

pairs, seen = [], set()
n_drop = n_eval = 0
for jf in sorted(DATA_DIR.glob("*.jsonl")):
    if jf.stem in EXCLUDE:
        continue
    prev = None   # (src, tgt, end시각) — 같은 영상 안에서만 유지
    for line in jf.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        tr = (e.get("translation") or "").strip()
        if not tr or tr.startswith("[폐기]") or tr.startswith("[번역 오류"):
            continue
        src, tgt = clean_source(e["source"]), clean_target(tr)
        tgt = normalize_names(src, tgt)
        tgt = normalize_name_subfix(src, tgt)
        if len(src) < 1 or len(tgt) < 1:
            continue
        if is_noisy(src, tgt):
            n_drop += 1
            prev = None   # 노이즈 다음 줄은 문맥 없이 시작
            continue
        # 직전 자막이 시간상 붙어 있으면 문맥으로 포함
        ctx = None
        if prev is not None and e.get("start") is not None \
                and prev[2] is not None and e["start"] - prev[2] <= CTX_GAP_SEC:
            ctx = (prev[0], prev[1])
        prev = (src, tgt, e.get("end"))

        key = (src, tgt)
        if key in seen:
            continue
        seen.add(key)
        if key in EVAL_KEYS:      # 평가셋은 학습에서 제외
            n_eval += 1
            continue
        pairs.append((src, tgt, ctx, e.get("audio", ""), jf.stem))

with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
    for src, tgt, ctx, _, _ in pairs:
        if ctx:
            user = f"[이전] {ctx[0]} → {ctx[1]}\n[현재] {src}"
        else:
            user = f"[현재] {src}"
        f.write(json.dumps({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": tgt},
        ]}, ensure_ascii=False) + "\n")

with (OUT_DIR / "train_pairs.jsonl").open("w", encoding="utf-8") as f:
    for src, tgt, ctx, audio, video in pairs:
        f.write(json.dumps({"zh": src, "ko": tgt, "audio": audio,
                            "video": video}, ensure_ascii=False) + "\n")

n_ctx = sum(1 for p in pairs if p[2])
print(f"학습 쌍 {len(pairs)}개 (문맥 포함 {n_ctx}개, 노이즈 제거 {n_drop}개,"
      f" 평가셋 제외 {n_eval}개) -> dataset/train.jsonl")
