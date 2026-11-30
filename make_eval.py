# -*- coding: utf-8 -*-
r"""학습 전 홀드아웃 평가셋 분리 (한 번만 실행).

- dataset/train.jsonl(문맥 포함 SFT)에서 무작위 1000쌍을 고정 추출 → dataset/eval.jsonl
- 그 쌍의 (원문, 번역) 키를 dataset/eval_keys.json 에 동결
- build_dataset.py 가 이 키를 읽어 학습 데이터에서 영구 제외 (데이터 더 추가·재빌드해도 안 섞임)

목적: v5 vs v6 를 같은 평가셋으로 채점 → '몇 % 개선'을 숫자로 측정.
"""
import json
import random
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).parent
OUT = ROOT / "dataset"
N_EVAL = 1000
SEED = 42

lines = [l for l in (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rng = random.Random(SEED)
rng.shuffle(lines)
eval_lines = lines[:N_EVAL]


def src_of(user: str) -> str:
    """user 프롬프트에서 [현재] 뒤의 실제 번역 대상 원문만 추출."""
    m = re.search(r"\[현재\]\s*(.*)\Z", user, re.S)
    return (m.group(1) if m else user).strip()


keys = []
with (OUT / "eval.jsonl").open("w", encoding="utf-8") as f:
    for l in eval_lines:
        e = json.loads(l)
        f.write(l + "\n")
        msgs = {m["role"]: m["content"] for m in e["messages"]}
        keys.append([src_of(msgs["user"]), msgs["assistant"].strip()])

(OUT / "eval_keys.json").write_text(
    json.dumps(keys, ensure_ascii=False), encoding="utf-8")

print(f"평가셋 {len(eval_lines)}쌍 -> dataset/eval.jsonl")
print(f"제외 키 {len(keys)}개 -> dataset/eval_keys.json (build_dataset가 학습에서 영구 제외)")
print("다음: build_dataset.py 재실행 -> train.jsonl 에서 평가셋 제거됨")
