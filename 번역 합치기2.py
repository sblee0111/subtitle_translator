# -*- coding: utf-8 -*-
r"""data/번역결과_<영상>_N.txt 를 해당 영상 jsonl에 번호로 합침."""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).parent / "data"

# 번역결과_<stem>_<n>.txt 를 영상(stem)별로 묶음
by_stem: dict[str, list[Path]] = {}
for rf in DATA_DIR.glob("번역결과_*.txt"):
    m = re.match(r"번역결과_(.+)_\d+$", rf.stem)
    if m:
        by_stem.setdefault(m.group(1), []).append(rf)

if not by_stem:
    sys.exit(f"{DATA_DIR}에 번역결과_*.txt 파일이 없습니다.")

for stem, files in by_stem.items():
    jf = DATA_DIR / f"{stem}.jsonl"
    if not jf.exists():
        print(f"[{stem}] jsonl 없음, 건너뜀"); continue
    entries = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
    merged = 0
    for rf in sorted(files):
        for line in rf.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*\**\s*(\d+)[.)]\s*(.+)", line.strip())
            if not m:
                continue
            num, tr = int(m.group(1)), m.group(2).strip().strip("*").strip()
            if 1 <= num <= len(entries) and tr and not entries[num - 1].get("translation"):
                entries[num - 1]["translation"] = tr
                merged += 1
    with jf.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    remain = sum(1 for e in entries if not e.get("translation"))
    print(f"[{stem}] {merged}건 반영, 남은 미번역 {remain}건")
