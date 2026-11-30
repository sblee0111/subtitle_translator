# -*- coding: utf-8 -*-
r"""Gemini 번역결과 파일이 번역요청과 번호가 맞는지 병합 전에 검사.

Gemini가 줄을 빠뜨리거나 번호가 밀리는 사고를 병합 전에 잡아내는 용도.

사용법:
    .venv\Scripts\python.exe "번역 검증.py"            # data/의 모든 요청/결과 쌍 검사
    .venv\Scripts\python.exe "번역 검증.py" chinese_test4   # 특정 영상만

각 번역요청_<영상>_N.txt 의 번호 집합과
그에 대응하는 번역결과_<영상>_N.txt 의 번호 집합을 비교해
빠진 번호 / 잘못 추가된 번호 / 빈 번역을 보고한다.
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).parent / "data"
NUM_RE = re.compile(r"^\s*\**\s*(\d+)[.)]\s*(.*)$")

filt = sys.argv[1] if len(sys.argv) > 1 else None


def nums_from(path, is_request=False):
    """파일에서 '번호. 내용' 을 뽑아 {번호: 내용} 반환.

    요청 파일(is_request=True)은 헤더의 예시(1. 2. 3.)를 자막으로 오인하지 않도록
    '===== 번역할 자막 =====' 와 '===== 여기까지 =====' 사이 본문만 읽는다.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if is_request:
        start = end = None
        for i, l in enumerate(lines):
            if "번역할 자막" in l:
                start = i + 1
            elif "여기까지" in l:
                end = i
                break
        if start is not None:
            lines = lines[start:end] if end is not None else lines[start:]
    out = {}
    for line in lines:
        m = NUM_RE.match(line)
        if not m:
            continue
        out[int(m.group(1))] = m.group(2).strip()
    return out


req_files = sorted(DATA_DIR.glob("번역요청_*.txt"))
if not req_files:
    print("번역요청_*.txt 파일이 없어. 먼저 '번역할것 준비.py'를 돌려.")
    sys.exit(0)

all_ok = True
checked = 0
for req in req_files:
    stem = req.stem.replace("번역요청_", "")  # 예: chinese_test4_1
    if filt and filt not in stem:
        continue
    res = DATA_DIR / f"번역결과_{stem}.txt"
    checked += 1
    if not res.exists():
        print(f"[{stem}] ✗ 결과 파일 없음 (번역결과_{stem}.txt 아직 저장 안 됨)")
        all_ok = False
        continue

    want = nums_from(req, is_request=True)
    got = nums_from(res)

    missing = sorted(set(want) - set(got))          # 결과에서 빠진 번호
    extra = sorted(set(got) - set(want))            # 요청에 없는 번호 (밀림 신호)
    empty = sorted(k for k in got if not got[k])     # 번역문이 빈 번호

    if not missing and not extra and not empty:
        print(f"[{stem}] ✓ OK  ({len(want)}줄 모두 일치)")
        continue

    all_ok = False
    print(f"[{stem}] ✗ 문제 있음  (요청 {len(want)}줄 / 결과 {len(got)}줄)")
    if missing:
        preview = ", ".join(map(str, missing[:20])) + (" ..." if len(missing) > 20 else "")
        print(f"    - 빠진 번호 {len(missing)}개: {preview}")
    if extra:
        preview = ", ".join(map(str, extra[:20])) + (" ..." if len(extra) > 20 else "")
        print(f"    - 요청에 없는 번호 {len(extra)}개(밀림 의심): {preview}")
    if empty:
        preview = ", ".join(map(str, empty[:20])) + (" ..." if len(empty) > 20 else "")
        print(f"    - 번역문이 빈 번호 {len(empty)}개: {preview}")

print()
if checked == 0:
    print("검사할 쌍이 없어.")
elif all_ok:
    print("전부 통과 ✓ — '번역 합치기2.py'로 병합해도 돼.")
else:
    print("문제 있는 청크는 그 부분만 Gemini에 다시 번역시켜 결과 파일을 고친 뒤 다시 검증해.")
