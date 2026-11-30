# -*- coding: utf-8 -*-
r"""Gemini API로 번역요청 파일을 자동 번역 → 번역결과_<영상>_1.txt 생성.

사용법:
    .venv\Scripts\python.exe 자동번역.py chinese_test11

전제: data/번역요청_<영상>.txt 가 있어야 함 ('번역할것 준비.py'가 생성).
번역 후 '번역 점검.py'를 자동 실행해 커버리지 + 무작위 20개를 보여줌.
병합('번역 합치기2.py')은 점검 결과 확인 후 직접(또는 요청 시) 실행.

- 모델: gemini-2.5-flash (무료 티어, thinking 끔)
- 150줄씩 청크 → 청크별 번호 검증, 빠지면 최대 2회 재시도
- 429(속도 제한)는 대기 후 재시도
"""
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
DATA = ROOT / "data"
KEY = (ROOT / "gemini_key.txt").read_text(encoding="utf-8").strip()
MODEL = "gemini-flash-lite-latest"   # 무료 일일한도 큰 lite (3.5-flash는 20/일 뿐)
URL = (f"https://generativelanguage.googleapis.com/v1beta/models/"
       f"{MODEL}:generateContent?key={KEY}")
CHUNK = 150
NUM = re.compile(r"^\s*\**\s*(\d+)[.)]\s*(.*)$")

if len(sys.argv) < 2:
    sys.exit("사용법: 자동번역.py <영상stem> [출력파일명]\n"
             "  예) 자동번역.py chinese_test11\n"
             "      자동번역.py chinese_test11 flash_test11.txt  (비교용 별도 저장)")
stem = sys.argv[1]
out_name = sys.argv[2] if len(sys.argv) > 2 else f"번역결과_{stem}_1.txt"

req_file = DATA / f"번역요청_{stem}.txt"
if not req_file.exists():
    sys.exit(f"{req_file.name} 없음 — 먼저 '번역할것 준비.py {stem}' 실행")

# 요청 파일에서 헤더(규칙)와 본문(번호. 원문) 분리
lines = req_file.read_text(encoding="utf-8").splitlines()
h_end = next(i for i, l in enumerate(lines) if "번역할 자막" in l)
b_end = next((i for i, l in enumerate(lines) if "여기까지" in l), len(lines))
header = "\n".join(lines[:h_end + 1])
body = [(int(m.group(1)), m.group(2)) for l in lines[h_end + 1:b_end]
        if (m := NUM.match(l))]
print(f"[{stem}] {len(body)}줄을 {CHUNK}줄씩 번역 (모델: {MODEL})")


def call_gemini(prompt: str) -> str:
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        # thinkingConfig는 넣지 않는다 — gemini-flash-lite-latest가 가리키는 실제
        # 모델이 gemini-3.5-flash-lite로 바뀌면서 이 필드 자체를 거부해 매 호출이
        # 400으로 즉사했다 (2026-07-25 확인).
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 16384},
    }).encode()
    for attempt in range(12):
        try:
            r = urllib.request.Request(
                URL, data=payload, headers={"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=180))
            return "".join(p.get("text", "")
                           for p in d["candidates"][0]["content"]["parts"])
        except urllib.error.HTTPError as e:
            # 429=속도 제한, 5xx=서버 일시 장애 → 둘 다 대기 후 재시도
            if e.code == 429 or e.code >= 500:
                wait = 15 * (attempt + 1)
                print(f"    (HTTP {e.code}, {wait}초 대기 후 재시도)", flush=True)
                time.sleep(wait)
            else:
                print(f"    HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}",
                      flush=True)
                raise
        except (urllib.error.URLError, TimeoutError):
            print("    (네트워크 오류, 20초 대기 후 재시도)", flush=True)
            time.sleep(20)
    raise RuntimeError("재시도 초과 (서버 응답 없음)")


out = DATA / out_name
results: dict[int, str] = {}
if out.exists():   # 이어하기: 이전 실행이 저장해둔 번역 재사용
    for l in out.read_text(encoding="utf-8").splitlines():
        if (m := NUM.match(l)) and m.group(2).strip():
            results[int(m.group(1))] = m.group(2).strip()
    if results:
        print(f"이어하기: 기존 번역 {len(results)}줄 재사용")


def save_progress():
    out.write_text("\n".join(f"{n}. {results[n]}" for n in sorted(results))
                   + "\n", encoding="utf-8")


n_chunks = (len(body) + CHUNK - 1) // CHUNK
for ci in range(n_chunks):
    part = body[ci * CHUNK:(ci + 1) * CHUNK]
    part = [(n, s) for n, s in part if n not in results]  # 이미 된 건 건너뜀
    if not part:
        print(f"  청크 {ci+1}/{n_chunks} (완료됨, 건너뜀)", flush=True)
        continue
    want = {n for n, _ in part}
    first, last = part[0][0], part[-1][0]
    base_prompt = (header + "\n"
                   + "\n".join(f"{n}. {s}" for n, s in part)
                   + f"\n\n===== 여기까지 =====\n"
                   f"위는 {first}번부터 {last}번까지 총 {len(part)}줄이야. "
                   f"출력도 정확히 {len(part)}줄이어야 해.")
    prompt = base_prompt
    for retry in range(3):
        t0 = time.time()
        text = call_gemini(prompt)
        got = {int(m.group(1)): m.group(2).strip()
               for l in text.splitlines() if (m := NUM.match(l))}
        # 모델이 번호를 1부터 다시 매긴 경우: 개수가 정확히 맞고 1..N 연번이면
        # 위치 기준으로 원래 번호에 매핑 (큰 번호 목록에서 가끔 발생)
        if got and not (set(got) & want) \
                and sorted(got) == list(range(1, len(part) + 1)):
            got = {part[i - 1][0]: t for i, t in got.items()}
        got = {n: t for n, t in got.items() if n in want and t}
        missing = sorted(want - set(got))
        results.update(got)
        save_progress()   # 청크마다 저장 → 중단돼도 이어하기 가능
        if not missing:
            print(f"  청크 {ci+1}/{n_chunks} ({first}~{last}) ✓ "
                  f"{time.time()-t0:.0f}초", flush=True)
            break
        print(f"  청크 {ci+1}/{n_chunks} 재시도 {retry+1}: "
              f"{len(missing)}개 빠짐 {missing[:8]}", flush=True)
        # 빠진 번호만 다시 요청
        part_missing = [(n, s) for n, s in part if n in missing]
        prompt = (header + "\n"
                  + "\n".join(f"{n}. {s}" for n, s in part_missing)
                  + f"\n\n===== 여기까지 =====\n"
                  f"위 {len(part_missing)}줄을 같은 번호로 전부 출력해.")
    time.sleep(4)   # 무료 티어 RPM 여유

save_progress()
print(f"\n번역 완료: {len(results)}/{len(body)}줄 -> {out.name}")

if out_name.startswith("번역결과_"):   # 기본 파이프라인일 때만 점검 자동 실행
    print("\n===== 번역 점검 실행 =====")
    subprocess.run([sys.executable, str(ROOT / "번역 점검.py"), stem])
