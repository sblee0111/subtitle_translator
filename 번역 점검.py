# -*- coding: utf-8 -*-
r"""Gemini 단일 결과 파일을 병합 전에 점검.

두 단계:
  1) 번호 커버리지 검사 — 요청한 모든 번호가 결과에 있고 빈 번역이 없는지
  2) 무작위 20개 품질 점검 — 영상 전체에 고루 분포하도록 20개를 뽑아
     中(원문) / 韓(번역) 을 나란히 출력 → 사람(또는 Claude)이 오역 여부 확인

사용법:
    .venv\Scripts\python.exe "번역 점검.py" chinese_test7

전제:
  - data/번역요청_<stem>.txt (단일 요청 파일, '번역할것 준비.py'가 생성)
  - data/번역결과_<stem>_1.txt (Gemini 답변 전체를 한 파일로 저장)
  - data/<stem>.jsonl (원문 소스; 번호 = 1-based 줄 위치)
"""
import re
import sys
import glob
import json
import random
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path(__file__).parent / "data"
NUM = re.compile(r"^\s*\**\s*(\d+)[.)]\s*(.*)$")
N_SAMPLE = 20

if len(sys.argv) < 2:
    print("사용법: 번역 점검.py <영상stem>  예) 번역 점검.py chinese_test7")
    sys.exit(1)
stem = sys.argv[1]


def req_body_nums(path):
    """요청 파일에서 '번역할 자막'~'여기까지' 사이 본문 번호만."""
    lines = path.read_text(encoding="utf-8").splitlines()
    s = e = None
    for i, l in enumerate(lines):
        if "번역할 자막" in l:
            s = i + 1
        elif "여기까지" in l:
            e = i
            break
    if s is not None:
        lines = lines[s:e] if e is not None else lines[s:]
    return {int(m.group(1)) for l in lines if (m := NUM.match(l))}


def result_nums():
    """번역결과_<stem>_*.txt (여러 개여도 통합) -> {번호: 번역}."""
    out = {}
    for f in sorted(glob.glob(str(DATA / f"번역결과_{stem}_*.txt"))):
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            m = NUM.match(l)
            if m:
                out[int(m.group(1))] = m.group(2).strip()
    return out


# 소스(원문) 로드: 번호 = 1-based 줄 위치
jf = DATA / f"{stem}.jsonl"
entries = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
src_of = {i + 1: e.get("source", "") for i, e in enumerate(entries)}

reqf = DATA / f"번역요청_{stem}.txt"
if not reqf.exists():
    print(f"요청 파일 없음: {reqf.name} — 먼저 '번역할것 준비.py {stem}' 실행")
    sys.exit(1)

want = req_body_nums(reqf)
got = result_nums()
if not got:
    print(f"결과 파일 없음/비어있음: 번역결과_{stem}_1.txt 를 저장했는지 확인")
    sys.exit(1)

# 1) 커버리지
missing = sorted(want - set(got))
extra = sorted(set(got) - want)
empty = sorted(k for k in got if not got[k])

print(f"=== 번호 커버리지 ({stem}) ===")
print(f" 요청 {len(want)}개 (범위 {min(want)}~{max(want)}) / 결과 {len(got)}개")
ok = True
if missing:
    ok = False
    print(f" ✗ 빠진 번호 {len(missing)}개: {missing[:30]}{' ...' if len(missing) > 30 else ''}")
if extra:
    print(f" ⚠ 요청에 없는 번호 {len(extra)}개(무시됨): {extra[:15]}{' ...' if len(extra) > 15 else ''}")
if empty:
    ok = False
    print(f" ✗ 빈 번역 {len(empty)}개: {empty[:30]}")
if ok:
    print(" ✓ 커버리지 OK (빠짐/빈칸 없음)")

# 2) 무작위 20개 품질 점검 (고루 분포: 구간 20개로 나눠 각 구간에서 1개)
usable = sorted(k for k in got if got[k] and k in src_of)
print(f"\n=== 무작위 {N_SAMPLE}개 품질 점검 (고루 분포) ===")
if not usable:
    print(" 점검할 항목 없음")
    sys.exit(0)

k = min(N_SAMPLE, len(usable))
picks = []
if len(usable) <= k:
    picks = usable
else:
    # 20개 구간으로 나눠 각 구간에서 무작위 1개 → 여러 부분에 고루 분포
    for b in range(k):
        lo = b * len(usable) // k
        hi = (b + 1) * len(usable) // k
        picks.append(usable[random.randrange(lo, hi)])

for n in picks:
    print(f"  {n:>5}.  中 {src_of[n]}")
    print(f"          韓 {got[n]}")

print(f"\n위 {len(picks)}개의 中→韓 번역이 자연스럽고 뜻이 맞는지 확인하세요.")
print("문제 없으면 '번역 합치기2.py'로 병합.")
