# -*- coding: utf-8 -*-
r"""학습에 없던 영상(eval_ood/inputs.jsonl)으로 번역기 성능을 재는 실행 스크립트.

사용 (프로젝트 폴더에서):
    .venv\Scripts\python.exe eval_ood_run.py variety v6 v7 google
    .venv\Scripts\python.exe eval_ood_run.py drama v6 v7 google
    .venv\Scripts\python.exe eval_ood_run.py drama google fix   (구글 오류 줄만 다시)

- v6, v7: models/qwen7b-<태그>-백업.gguf 를 llama-server(포트 8091)로 띄워 번역한 뒤 서버를 끈다.
  앱(main.py)의 LocalTranslator와 같은 방식: 원문 정제 → 용어집 → 직전 2줄(원문, 모델 번역) 문맥
  → 출력 정화 → 한자 섞임·폭주 시 구글로 대체.
- google: 앱과 같은 구글 번역 gtx 엔드포인트.
- 입력: eval_ood/inputs_<세트>.jsonl   결과: eval_ood/out_<세트>_<태그>.jsonl  (채점은 Claude가 함)
"""
import collections
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from subtitle_clean import clean_source  # noqa: E402
import glossary  # noqa: E402  (import 시 용어집을 읽음 — 앱과 동일)

# 평가가 사용자의 용어집(glossary.json)을 바꾸지 않도록 저장만 막는다.
# (자동 음차 등록은 메모리 안에서는 앱과 똑같이 일어난다)
glossary.save = lambda: None

PORT = 8091
EXE = ROOT / "llama_cpp" / "llama-server.exe"
SYSTEM = ("당신은 중국 예능 자막을 자연스러운 한국어 구어체로 번역하는 "
          "전문 번역가입니다. 짧고 생동감 있는 입말로 번역하세요. "
          "[이전]은 흐름 참고용이고, [현재] 자막만 번역해 출력하세요.")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def is_err(h):
    return h.startswith("[오류") or h.startswith("[번역 오류")


class Google:
    """앱(main.py Translator)과 같은 구글 번역: gtx 엔드포인트 → 실패 시 deep-translator.
    평가에서는 429(요청 과다)로 오류 문자열이 결과에 섞이지 않도록
    요청 간격을 두고, 둘 다 막히면 기다렸다가 다시 시도한다."""
    URL = "https://translate.googleapis.com/translate_a/single"
    GAP = 0.4                      # 요청 간 최소 간격(초)
    WAITS = [30, 60, 120, 240, 300, 300]

    def __init__(self):
        from deep_translator import GoogleTranslator
        self.s = requests.Session()
        self.fb = GoogleTranslator(source="auto", target="ko")
        self.cache = {}
        self.last = 0.0

    def _once(self, text):
        time.sleep(max(0.0, self.GAP - (time.time() - self.last)))
        self.last = time.time()
        try:
            r = self.s.get(self.URL, params={"client": "gtx", "sl": "auto", "tl": "ko",
                                             "dt": "t", "q": text}, timeout=10)
            r.raise_for_status()
            return "".join(seg[0] for seg in r.json()[0] if seg and seg[0]).strip()
        except Exception:
            return (self.fb.translate(text) or "").strip()

    def translate(self, text):
        if text in self.cache:
            return self.cache[text]
        for w in self.WAITS + [None]:
            try:
                out = self._once(text)
                break
            except Exception as e:
                msg = f"{type(e).__name__} {e}"
                limited = any(k in msg for k in ("429", "Too Many", "TooMany", "Connection", "Timeout"))
                if w is None or not limited:      # 기다려도 소용없는 오류는 바로 기록
                    out = f"[오류: {msg[:200]}]"
                    break
                print(f"    구글이 막힘({str(e)[:60]}) → {w}초 기다렸다 재시도", flush=True)
                time.sleep(w)
        self.cache[text] = out
        return out


def server_alive():
    try:
        return requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200
    except Exception:
        return False


def run_local(tag, rows, google):
    model = ROOT / "models" / f"qwen7b-{tag}-백업.gguf"
    if not model.exists():
        sys.exit(f"모델 파일 없음: {model}")
    print(f"[{tag}] llama-server 시작: {model.name}", flush=True)
    proc = subprocess.Popen([str(EXE), "-m", str(model), "-ngl", "99", "-c", "2048",
                             "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _ in range(60):
            time.sleep(2)
            if server_alive():
                break
        else:
            sys.exit("llama-server가 뜨지 않았습니다 (VRAM 부족이면 앱을 끄고 다시 실행)")
        s = requests.Session()
        out, n_fb = [], 0
        ctx = collections.deque(maxlen=2)
        cache = {}
        prog = None
        for i, r in enumerate(rows, 1):
            if r["prog"] != prog:          # 영상이 바뀌면 문맥 초기화
                prog, ctx, cache = r["prog"], collections.deque(maxlen=2), {}
            raw = r["zh"]
            text = clean_source(raw) or raw
            pin = ""
            try:
                text, pin, _ = glossary.annotate(text)
            except Exception:
                pass
            prev = [p for p in ctx if p[0] != raw]
            if prev:
                user = "\n".join(f"[이전] {clean_source(z) or z} → {k}" for z, k in prev) + f"\n[현재] {text}"
            else:
                user = f"[현재] {text}"
            fb = False
            if text in cache:
                hyp = cache[text]
            else:
                try:
                    resp = s.post(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                  json={"messages": [{"role": "system", "content": SYSTEM + pin},
                                                     {"role": "user", "content": user}],
                                        "max_tokens": 128, "temperature": 0}, timeout=30)
                    resp.raise_for_status()
                    hyp = resp.json()["choices"][0]["message"]["content"].strip()
                    hyp = hyp.replace("[이전]", "").replace("[현재]", "").strip()
                    hyp = re.sub(r"(.{1,8}?)\1{3,}", r"\1", hyp)
                    if any("一" <= c <= "鿿" for c in hyp) or len(hyp) > max(20, len(text) * 4):
                        hyp, fb = google.translate(text), True
                except Exception:
                    hyp, fb = google.translate(text), True
                cache[text] = hyp
            n_fb += fb
            ctx.append((raw, hyp))
            out.append({"lid": r["lid"], "hyp": hyp, "fallback": fb})
            if i % 100 == 0:
                print(f"  [{tag}] {i}/{len(rows)}", flush=True)
        print(f"[{tag}] 완료 (구글 대체 {n_fb}건)", flush=True)
        return out
    finally:
        proc.terminate()
        time.sleep(3)


def load_prev(set_name, tag):
    """이전 결과 중 오류가 아닌 줄만 {lid: 결과}로."""
    f = ROOT / "eval_ood" / f"out_{set_name}_{tag}.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    return {o["lid"]: o for o in rows if not is_err(o["hyp"])}


def fix_fallbacks(set_name, rows, google):
    """v6/v7 결과 중 '구글 대체'가 429로 실패한 줄만 다시 구글로 채운다(앱과 같은 입력)."""
    zh = {r["lid"]: r["zh"] for r in rows}
    for f in sorted((ROOT / "eval_ood").glob(f"out_{set_name}_v*.jsonl")):
        outs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        n = 0
        for o in outs:
            if is_err(o["hyp"]):
                text = clean_source(zh[o["lid"]]) or zh[o["lid"]]
                try:
                    text, _, _ = glossary.annotate(text)
                except Exception:
                    pass
                o["hyp"], o["fallback"] = google.translate(text), True
                n += 1
        with open(f, "w", encoding="utf-8") as fo:
            for o in outs:
                fo.write(json.dumps(o, ensure_ascii=False) + "\n")
        left = sum(is_err(o["hyp"]) for o in outs)
        print(f"[fix] {f.name}: {n}줄 다시 채움, 남은 오류 {left}줄", flush=True)


def main():
    if len(sys.argv) < 2:
        sys.exit("사용법: eval_ood_run.py <variety|drama> [v6 v7 google]")
    set_name, tags = sys.argv[1], sys.argv[2:] or ["v6", "v7", "google"]
    rows = [json.loads(l) for l in open(ROOT / "eval_ood" / f"inputs_{set_name}.jsonl", encoding="utf-8") if l.strip()]
    print(f"{set_name}: {len(rows)}줄", flush=True)
    google = Google()
    for tag in tags:
        t0 = time.time()
        if tag == "fix":
            fix_fallbacks(set_name, rows, google)
            continue
        if tag == "google":
            prev = load_prev(set_name, "google")
            todo = sum(1 for r in rows if r["lid"] not in prev)
            print(f"[google] 새로 번역할 줄 {todo}/{len(rows)} (나머지는 이전 결과 재사용)", flush=True)
            out = []
            for i, r in enumerate(rows, 1):
                if r["lid"] in prev:
                    out.append(prev[r["lid"]])
                    continue
                text = clean_source(r["zh"]) or r["zh"]
                out.append({"lid": r["lid"], "hyp": google.translate(text), "fallback": False})
                if i % 100 == 0:
                    print(f"  [google] {i}/{len(rows)}", flush=True)
        else:
            out = run_local(tag, rows, google)
        n_err = sum(is_err(o["hyp"]) for o in out)
        if n_err:
            print(f"[{tag}] 주의: 오류로 남은 줄 {n_err}개 — 나중에 같은 명령을 다시 돌리면 그 줄만 다시 시도", flush=True)
        with open(ROOT / "eval_ood" / f"out_{set_name}_{tag}.jsonl", "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(f"[{tag}] 저장: eval_ood/out_{set_name}_{tag}.jsonl ({time.time()-t0:.0f}초)\n", flush=True)


if __name__ == "__main__":
    main()
