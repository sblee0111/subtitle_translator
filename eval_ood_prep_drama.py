# -*- coding: utf-8 -*-
r"""드라마 평가셋 만들기: 추출한 중국어 자막(eval_ood/절월량_N화.jsonl)을
공식 한국어 자막(eval_ood/ko_epN.txt, 유튜브 스크립트 복사본)의 구간에 시간으로 맞춘다.

사용 (프로젝트 폴더에서, batch_extract_subs_bi.py 를 돌린 뒤):
    .venv\Scripts\python.exe eval_ood_prep_drama.py

결과: eval_ood/inputs_drama.jsonl (번역할 줄), eval_ood/drama_units.json (구간별 정답)
"""
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from subtitle_clean import clean_source  # noqa: E402

EPISODES = [("절월량_1화.jsonl", "ko_ep1.txt"), ("절월량_2화.jsonl", "ko_ep2.txt")]
D = ROOT / "eval_ood"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TS = re.compile(r"^(\d+(?::\d{2}){1,2})")
DUR = re.compile(r"^(\d+시간\s?)?(\d+분\s?)?(\d+초)?")
HANZI = re.compile(r"[一-鿿]")


def parse_transcript(path):
    segs = []
    for line in open(path, encoding="utf-8"):
        m = TS.match(line.rstrip("\n"))
        if not m:
            continue
        p = [int(x) for x in m.group(1).split(":")]
        t = p[-1] + 60 * p[-2] + (3600 * p[-3] if len(p) == 3 else 0)
        rest = line.rstrip("\n")[m.end():]
        d = DUR.match(rest)
        segs.append({"t": t, "text": (rest[d.end():] if d else rest).strip()})
    for i, s in enumerate(segs):
        s["end"] = segs[i + 1]["t"] if i + 1 < len(segs) else s["t"] + 10
    return segs


def same_sub(a, b):
    a, b = re.sub(r"\s+", "", a), re.sub(r"\s+", "", b)
    if not a or not b:
        return False
    return a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def load_zh(path):
    out = []
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        s = clean_source(r["source"]) or ""
        s = re.sub(r"@\S+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if len(HANZI.findall(s)) < 2:
            continue
        if out and same_sub(out[-1]["zh"], s) and r["start"] - out[-1]["end"] < 1.5:
            if len(s) >= len(out[-1]["zh"]):
                out[-1]["zh"] = s
            out[-1]["end"] = r["end"]
            continue
        out.append({"zh": s, "start": r["start"], "end": r["end"]})
    return out


def main():
    units, inputs = [], []
    for ep, (zf, kf) in enumerate(EPISODES, 1):
        if not (D / zf).exists():
            sys.exit(f"없음: eval_ood/{zf} — batch_extract_subs_bi.py 를 먼저 돌리세요")
        segs, zh = parse_transcript(D / kf), load_zh(D / zf)
        for s in segs:
            s["zh"] = [z for z in zh if s["t"] - 0.5 <= z["start"] < s["end"] - 0.5]
        n = 0
        for i, s in enumerate(segs):
            ko = re.sub(r"\s+", " ", re.sub(r"\[\*[^\]]*\]", " ", s["text"])).strip()
            if "♪" in s["text"] or not ko or not s["zh"]:
                continue
            uid = f"D{ep}_{i:03d}"
            lids = []
            for k, z in enumerate(s["zh"]):
                lids.append(f"{uid}_{k}")
                inputs.append({"lid": f"{uid}_{k}", "prog": f"ep{ep}", "zh": z["zh"]})
            units.append({"uid": uid, "t": s["t"], "ko": ko, "lids": lids, "zh": [z["zh"] for z in s["zh"]]})
            n += 1
        print(f"{ep}화: 한국어 구간 {len(segs)}개, 중국어 {len(zh)}줄 → 평가 구간 {n}개")
    json.dump(units, open(D / "drama_units.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(D / "inputs_drama.jsonl", "w", encoding="utf-8") as f:
        for r in inputs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"합계: 구간 {len(units)}개, 번역할 중국어 {len(inputs)}줄 → eval_ood/inputs_drama.jsonl")


if __name__ == "__main__":
    main()
