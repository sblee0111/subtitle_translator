# -*- coding: utf-8 -*-
r"""data/ 폴더의 영상별 jsonl에서 미번역 문장을 뽑아
data/번역요청_<영상>.txt 로 저장 (Gemini에 넣을 파일).

사용법:
    .venv\Scripts\python.exe "번역할것 준비.py"            # 모든 영상
    .venv\Scripts\python.exe "번역할것 준비.py" 영상이름     # 특정 영상만
"""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).parent / "data"
CHUNK = 150
JUNK = re.compile(
    r"芒果tv|会员抢先看|VIP看大结局|皮炎平|AQUAFINA|阿维塔|新浪娱乐|"
    r"每周日周一12点双更|SVIP|尊享|正片每周|快乐阳光|HappySunshine|"
    r"著作权归|腾讯计算机系统|未成年请勿饮酒|过量饮酒有害健康|请勿驾驶"
)
HEADER = (
    "아래는 중국 예능 영상에서 OCR로 뽑은 자막이야. 자연스러운 한국어 구어체로 번역해줘.\n\n"
    "★★ 가장 중요한 규칙 (반드시 지킬 것) ★★\n"
    "1. 입력의 각 줄에 번호가 붙어 있어. 출력도 반드시 '번호. 번역문' 형식으로,\n"
    "   입력과 똑같은 번호를 똑같은 순서로, 한 줄도 빠짐없이 출력해.\n"
    "2. 입력 줄 수와 출력 줄 수가 정확히 같아야 해. 번호를 건너뛰거나, 두 줄을 하나로 합치거나,\n"
    "   한 줄을 두 줄로 쪼개지 마. 번호가 밀리면 전체가 망가지니 절대 금지.\n"
    "3. 번역할 내용이 없어 보이는 줄도 번호는 그대로 두고 뒤에 [폐기]라고 써.\n"
    "   (빈 줄로 두거나 생략하면 안 됨)\n\n"
    "★ 번역 스타일 ★\n"
    "- 한국 예능 자막처럼 짧고 생동감 있는 입말로 (반말 위주, 존댓말은 상황에 맞게)\n"
    "- 문두에 발화자 이름(사람 이름)이 붙어 있으면 이름은 빼고 대사만 번역\n\n"
    "★ 노이즈 처리 (이 영상 OCR엔 광고·워터마크 글자가 대사에 섞여 있음) ★\n"
    "- 'RIO微醺, MAOXUEWO, gent, OOF, 微醺, 酒, New, 永远的 爱犬' 같은 브랜드·워터마크·\n"
    "  로고 OCR 조각이 대사 중간에 끼어 있으면 무시하고 진짜 대사만 번역해.\n"
    "- 한 줄이 그런 노이즈나 광고·편성표·스태프명단뿐이고 대사가 없으면 → [폐기]\n"
    "- 화면에 뜬 자막(장소 표시, 퀴즈 질문, 상황 설명 등 사람이 말한 게 아닌 글자)은\n"
    "  번역하되 대괄호로 감싸. 예: [세 자리 숫자 암호], [보물창고 1층]\n"
    "- 진짜 애매한 OCR 오타는 문맥으로 보정해서 번역\n\n"
    "★ 출력 형식 ★\n"
    "- 오직 '번호. 번역문'만. 설명·인사말·원문 반복·마크다운 표 금지.\n"
    "- 예시:\n"
    "  1. 이건 어떻게 먹는 거야\n"
    "  2. [폐기]\n"
    "  3. [장소: 공구방]\n\n"
    "===== 번역할 자막 =====\n"
)

filt = sys.argv[1] if len(sys.argv) > 1 else None
for jf in sorted(DATA_DIR.glob("*.jsonl")):
    if filt and filt not in jf.stem:
        continue
    entries = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = []
    changed = False
    for i, e in enumerate(entries):
        if e.get("translation"):
            continue
        clean = JUNK.sub("", e["source"]).strip()
        if len(clean) < 2:
            e["translation"] = "[폐기]"; changed = True
            continue
        todo.append((i + 1, clean))
    if changed:  # 폐기 표시 저장
        with jf.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    if not todo:
        print(f"[{jf.stem}] 번역할 것 없음 (완료)")
        continue
    # 영상 전체를 단일 파일 하나로 출력 (번호가 영상 전체 기준이라 한 파일이어도 병합됨)
    body = "\n".join(f"{num}. {src}" for num, src in todo)
    first, last = todo[0][0], todo[-1][0]
    footer = (
        f"\n\n===== 여기까지 =====\n"
        f"위는 {first}번부터 {last}번까지 총 {len(todo)}줄이야. "
        f"출력도 {first}번부터 {last}번까지 정확히 {len(todo)}줄이어야 해. "
        f"번호를 하나도 빠뜨리지 말고, 마지막에 몇 줄인지 세어 {len(todo)}줄이 맞는지 확인해."
    )
    out = DATA_DIR / f"번역요청_{jf.stem}.txt"
    out.write_text(HEADER + body + footer, encoding="utf-8")
    print(f"[{jf.stem}] 미번역 {len(todo)}문장 -> {out.name} (단일 파일)")
print("\n[다음 순서]")
print(" 1. 번역요청_<영상>.txt 를 Gemini에 넣기 (파일 하나)")
print(" 2. Gemini 답변 전체를 '번역결과_<영상>_1.txt' 한 파일로 저장")
print(" 3. '번역 점검.py <영상>' 로 번호확인 + 무작위 20개 품질 점검")
print(" 4. '번역 합치기2.py'로 반영")
