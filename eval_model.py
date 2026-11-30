# -*- coding: utf-8 -*-
r"""홀드아웃 평가셋(dataset/eval.jsonl)으로 로컬 GGUF 모델 채점.

사용:
  .venv\Scripts\python.exe eval_model.py <태그> [N]
  예) eval_model.py v5 300      # 현재 llama-server에 붙어 300쌍 채점, 결과 eval_out_v5.jsonl

- llama-server(포트 8090)가 떠 있어야 함 (main.py와 같은 방식)
- 학습 프롬프트와 동일한 system/user 형식으로 질의
- 지표: chrF (문자 3-gram F1, 한국어에 적합) + 한자유출률 + 평균 길이비
- 같은 N·같은 순서(파일 순)로 v5/v6를 돌려야 공정 비교
"""
import json
import re
import sys
import time
from collections import Counter

import requests

TAG = sys.argv[1] if len(sys.argv) > 1 else "model"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
PORT = 8090

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rows = []
for l in open("dataset/eval.jsonl", encoding="utf-8"):
    if l.strip():
        rows.append(json.loads(l))
rows = rows[:N]


def chrf(ref: str, hyp: str, n=3) -> float:
    """간이 chrF: 문자 n-gram 정밀도/재현율의 F1 (공백 제거)."""
    ref = re.sub(r"\s+", "", ref)
    hyp = re.sub(r"\s+", "", hyp)
    if not ref or not hyp:
        return 0.0
    f_sum = w = 0.0
    for k in range(1, n + 1):
        rg = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        hg = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        if not rg or not hg:
            continue
        overlap = sum((rg & hg).values())
        p = overlap / max(1, sum(hg.values()))
        r = overlap / max(1, sum(rg.values()))
        if p + r:
            f_sum += 2 * p * r / (p + r)
        w += 1
    return f_sum / max(1, w)


HANZI = re.compile(r"[一-鿿]")
sess = requests.Session()
out_f = open(f"eval_out_{TAG}.jsonl", "w", encoding="utf-8")

scores, hanzi_leak, len_ratio = [], 0, []
t0 = time.time()
for i, e in enumerate(rows, 1):
    msgs = e["messages"]
    ref = msgs[2]["content"].strip()
    try:
        r = sess.post(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            json={"messages": msgs[:2], "max_tokens": 128, "temperature": 0},
            timeout=60)
        r.raise_for_status()
        hyp = r.json()["choices"][0]["message"]["content"].strip()
    except Exception as ex:
        hyp = f"[오류: {ex}]"
    s = chrf(ref, hyp)
    scores.append(s)
    if len(HANZI.findall(hyp)) >= 2:
        hanzi_leak += 1
    if ref:
        len_ratio.append(len(hyp) / max(1, len(ref)))
    out_f.write(json.dumps(
        {"i": i, "ref": ref, "hyp": hyp, "chrf": round(s, 4)},
        ensure_ascii=False) + "\n")
    if i % 25 == 0:
        el = time.time() - t0
        print(f"  {i}/{len(rows)}  chrF평균 {sum(scores)/len(scores):.4f}"
              f"  ({el/i:.1f}s/쌍, ETA {(len(rows)-i)*el/i/60:.0f}분)", flush=True)

out_f.close()
n = len(scores)
print(f"\n===== [{TAG}] 평가 결과 ({n}쌍) =====")
print(f"chrF 평균      : {sum(scores)/n:.4f}")
print(f"한자유출(2자+) : {hanzi_leak}건 ({hanzi_leak/n*100:.1f}%)")
print(f"길이비 평균    : {sum(len_ratio)/max(1,len(len_ratio)):.2f}")
print(f"결과 파일      : eval_out_{TAG}.jsonl")
