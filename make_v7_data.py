# -*- coding: utf-8 -*-
r"""v7 학습셋 선별 — 예산(48,000쌍) 안에서 '가장 가치 있는' 데이터를 남긴다.

배경: 12시간 세션에 48,000쌍(8000스텝 x 6)까지만 들어간다. 전체는 9만 6천여 쌍.
무작위로 절반을 뽑으면 희귀 어휘도 절반 확률로 탈락한다 (亲=키스 2건, 网吧 4건 등
정작 필요한 것들). 그래서 우선순위를 둔다:

  1순위: 드라마(test59~86) 전량 — 약한 도메인, 중복 2%로 거의 다 고유
  2순위: 예능 중 '희귀 표현 포함' 쌍 — 데이터에 드물게 나오는 어휘를 지킨다
  3순위: 나머지 예능 — 단, 같은 번역문 반복은 상한을 둬 중복을 깎는다
         (예능은 번역문 중복이 10%: '맞아' 118회, '좋아' 113회 …)

결과: dataset/train_v7.jsonl
"""
import collections
import json
import random
import sys

import jieba

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
jieba.setLogLevel(60)   # 초기화 로그 억제

BUDGET = 48000          # 12시간에 들어가는 양 (8000스텝 x 배치6)
DUP_CAP = 3             # 같은 번역문(예: '맞아')은 최대 이만큼만 — 중복 리액션 제거
SEED = 42
# 드라마 회차: test59~63, 65~88 (64는 결번). test82~88은 2026-07-25 추가된 드라마.
DRAMA = {f"chinese_test{n}" for n in list(range(59, 64)) + list(range(65, 89))}

sft = [l for l in open("dataset/train.jsonl", encoding="utf-8") if l.strip()]
meta = [json.loads(l) for l in open("dataset/train_pairs.jsonl", encoding="utf-8")]
assert len(sft) == len(meta), f"줄 수 불일치 {len(sft)} vs {len(meta)}"

# 어휘 빈도표 — jieba로 '실제 단어'를 뽑아 센다.
# 왜 정규식 2~3자 조각이 아니라 jieba인가: [一-鿿]{2,3}는 단어가 아니라 겹치지 않는
# 임의 글자 덩어리(我们今 / 天去公 …)라 거의 다 유일(빈도1)이 되어 희귀도가 무의미했다.
# jieba는 网吧·拖油瓶·奖学金 같은 실단어를 정확히 끊어 빈도가 제대로 나온다.
# 한 번만 분절해 두고 빈도·희귀도 양쪽에서 재사용한다.
words_of = [[w for w in jieba.cut(m["zh"]) if len(w) >= 2 and w[0] >= "一"]
            for m in meta]   # 2자 이상 한자어만 (조사·단일자 제외)
freq = collections.Counter()
for ws in words_of:
    freq.update(ws)

# 예능 문장의 '희귀도' = 그 문장에 든 가장 드문 실단어의 빈도. 낮을수록 희귀.
# 예산이 후보보다 작아 잘라내야 하므로, 임의 임계값 대신 희귀도 오름차순으로 채운다
# → 드문 어휘(网吧 4, 走读 2, 拖油瓶 5)가 든 문장이 반드시 먼저 들어간다.
def rarity(i):
    return min((freq[w] for w in words_of[i]), default=10**9)

# jieba가 단일자로 쪼개 희귀도 정렬이 못 지키는, 실제로 오역났던 표현들.
# 이런 문장은 예능이라도 전량 보호한다 (亲=키스, 挂了=전화끊다/죽다 등 흔한 글자 속 드문 뜻).
PROTECT = ("亲我", "亲你", "亲一", "亲亲", "挂了", "网吧", "走读")

drama_idx, protect_idx, variety_idx = [], [], []
for i, m in enumerate(meta):
    if m["video"] in DRAMA:
        drama_idx.append(i)
    elif any(p in m["zh"] for p in PROTECT):
        protect_idx.append(i)
    else:
        variety_idx.append(i)

# 셔플 먼저(동점 희귀도의 영상 쏠림 방지) → 그 다음 희귀도로 안정 정렬
rng = random.Random(SEED)
rng.shuffle(variety_idx)
variety_idx.sort(key=rarity)

# 드라마 전량 → 보호 표현 전량 → 예능을 희귀도 순으로. 예능엔 번역문 중복 상한을 둔다.
chosen, dup = [], collections.Counter()
for group, cap in ((drama_idx, None), (protect_idx, None), (variety_idx, DUP_CAP)):
    for i in group:
        if len(chosen) >= BUDGET:
            break
        ko = meta[i]["ko"]
        if cap is not None:
            if dup[ko] >= cap:
                continue
            dup[ko] += 1
        chosen.append(i)

rng.shuffle(chosen)
with open("dataset/train_v7.jsonl", "w", encoding="utf-8") as f:
    for i in chosen:
        f.write(sft[i] if sft[i].endswith("\n") else sft[i] + "\n")

chosen_set = set(chosen)
n_d = sum(1 for i in chosen if meta[i]["video"] in DRAMA)
n_p = sum(1 for i in protect_idx if i in chosen_set)
fill = [i for i in variety_idx if i in chosen_set]   # 순수 희귀도-충전분
cutoff = max((rarity(i) for i in fill), default=0)   # 경계 = 이 충전분의 최대 희귀도
print(f"선별 {len(chosen):,}쌍 -> dataset/train_v7.jsonl")
print(f"  드라마 {n_d:,} ({n_d/len(drama_idx)*100:.0f}% 포함)"
      f" / 보호표현 {n_p:,} / 예능 희귀도충전 {len(fill):,}")
print(f"  후보: 드라마 {len(drama_idx):,} + 보호 {len(protect_idx):,} + 예능 {len(variety_idx):,}")
print(f"  예능 채택 경계: 문장 최소빈도 {cutoff} 이하까지 들어감 (낮을수록 희귀)")

# 희귀 어휘가 실제로 살아남았는지 검증 (이게 이 선별의 목적)
print("\n희귀 어휘 커버리지 (전체 대비):")
sel = set(chosen)
for w in ["亲我", "网吧", "网管", "走读", "拖油瓶", "挂了", "产检", "奖学金"]:
    tot = sum(1 for i, m in enumerate(meta) if w in m["zh"])
    got = sum(1 for i in sel if w in meta[i]["zh"])
    if tot:
        print(f"  {w:<6} {got}/{tot}건 유지")
