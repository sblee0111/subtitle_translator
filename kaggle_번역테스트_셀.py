# ============================================================
#  Kaggle에서 학습된 7B 어댑터 번역 품질 테스트 (T4 16GB)
#
#  준비:
#   1. New Notebook → Settings → Accelerator = GPU T4 x2
#   2. Add Input → "Your Work" → 학습 돌린 노트북 선택
#      (그 노트북의 Output(lora_out)이 /kaggle/input/... 에 마운트됨)
#   3. 아래 셀 2개를 순서대로 실행
# ============================================================

# %% [셀 1] 설치
!pip -q install -U "transformers>=4.44" peft bitsandbytes accelerate

# %% [셀 2] 로드 + 번역 테스트
import os, glob, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# 학습 노트북 Output에서 어댑터 자동 탐색
cands = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
assert cands, "Add Input → Your Work 로 학습 노트북을 붙이세요"
ADAPTER = os.path.dirname(sorted(cands, key=len)[0])   # 최상위 lora_out
print("어댑터:", ADAPTER)

BASE = "Qwen/Qwen2.5-7B-Instruct"
SYS = ("당신은 중국 예능 자막을 자연스러운 한국어 구어체로 번역하는 전문 번역가입니다. "
       "발화자 이름은 빼고 대사만, 한국 예능 자막처럼 짧고 생동감 있게 번역하세요.")
TESTS = [  # 학습에 안 쓴 새 문장 (1.5B 때와 동일 → 비교용)
    "我跟你说这个事你别生气",
    "咱们今天必须得把这个任务完成",
    "你也太夸张了吧",
    "我感觉这个地方有点不对劲",
    "哥你这波操作我真的服了",
    "别担心 有我在呢",
    "这也太好吃了吧 我能吃三碗",
    "你到底想说什么呀",
]

tok = AutoTokenizer.from_pretrained(BASE)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16,
                           bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=quant, torch_dtype=torch.float16,
    device_map={"": 0})
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
print("로딩 완료. 번역:\n")

for zh in TESTS:
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": zh}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    n = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    print(f"  中 {zh}")
    print(f"  韓 {tok.decode(out[0][n:], skip_special_tokens=True).strip()}\n")
