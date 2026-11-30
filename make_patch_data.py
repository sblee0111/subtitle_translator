# -*- coding: utf-8 -*-
r"""v6.3 패치 학습 데이터 구축 — 희귀 드라마 어휘 오버샘플링.

v6.2 실패에서 배운 것:
  드라마를 1.2만 쌍 넣어도 개별 어휘(网吧·走读 등)는 2~8회뿐이라,
  LR 5e-5 1에폭으론 82k 예능으로 굳어진 습관을 못 뒤집는다.
  → 문제 어휘가 든 쌍을 OVERSAMPLE배 복제해 그래디언트를 실어준다.

구성:
  1) 드라마 전량 (기본 1배)
  2) 희귀 어휘 포함 쌍을 OVERSAMPLE배 추가 복제
  3) 예능 재생(replay) = 위 합계의 절반 — 기존 실력 유지용
결과: dataset/patch_train.jsonl
"""
import json
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 드라마 계열 전체 (test59~63, 65~81). test64는 예능이라 제외.
DRAMA = {f"chinese_test{n}" for n in list(range(59, 64)) + list(range(65, 82))}
SEED = 42
OVERSAMPLE = 40      # 희귀 어휘 쌍 복제 배수

# v6/v6.1/v6.2가 계속 틀린 어휘 + 드라마 특유 생활어휘 (예능엔 거의 없음)
RARE = ["网吧", "网管", "走读", "寄读", "拖油瓶", "没地儿", "净是",
        "转正", "警署", "小巴", "产检", "监控", "贷款", "奖学金",
        "班主任", "中介", "加班", "搬走", "实习", "房东"]

sft = [l for l in open("dataset/train.jsonl", encoding="utf-8") if l.strip()]
meta = [json.loads(l) for l in open("dataset/train_pairs.jsonl", encoding="utf-8")]
assert len(sft) == len(meta), f"줄 수 불일치 {len(sft)} vs {len(meta)}"

drama_idx = [i for i, m in enumerate(meta) if m["video"] in DRAMA]
variety_idx = [i for i, m in enumerate(meta) if m["video"] not in DRAMA]

# 희귀 어휘가 든 쌍(드라마·예능 불문 — 정답이 있는 쌍이면 모두 학습 가치)
rare_idx = [i for i, m in enumerate(meta) if any(w in m["zh"] for w in RARE)]

# v6.2가 이미 드라마 전량(1.2만)을 학습했으므로 여기서 또 넣는 건 낭비다.
# 이번에 새로 주입할 것은 '오버샘플링된 희귀 어휘'뿐 — 나머지는 안정화용 소량만.
DRAMA_SAMPLE = 2000     # 드라마 문맥 유지용 표본
rng = random.Random(SEED)
lines = [sft[i] for i in rng.sample(drama_idx, min(DRAMA_SAMPLE, len(drama_idx)))]
lines += [sft[i] for i in rare_idx for _ in range(OVERSAMPLE)]
replay_n = min(len(variety_idx), len(lines) // 2)
lines += [sft[i] for i in rng.sample(variety_idx, replay_n)]
rng.shuffle(lines)

with open("dataset/patch_train.jsonl", "w", encoding="utf-8") as f:
    f.writelines(l if l.endswith("\n") else l + "\n" for l in lines)

print(f"드라마 {len(drama_idx)} + 희귀어휘 {len(rare_idx)}쌍 x{OVERSAMPLE} "
      f"({len(rare_idx)*OVERSAMPLE}) + 예능재생 {replay_n} = {len(lines)}쌍")
print(f"예상 학습: {len(lines)//6}스텝 x 5.46s ≈ {len(lines)//6*5.46/3600:.1f}h")
print("-> dataset/patch_train.jsonl")

# 어휘별 최종 노출 횟수 확인 (이게 목표 지표)
import collections
cnt = collections.Counter()
for l in lines:
    zh = json.loads(l)["messages"][1]["content"]
    for w in RARE:
        if w in zh:
            cnt[w] += 1
print("\n증폭 후 어휘 노출 횟수:")
for w in RARE:
    if cnt[w]:
        print(f"  {w}: {cnt[w]}회")
