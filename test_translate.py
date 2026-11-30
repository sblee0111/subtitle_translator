# -*- coding: utf-8 -*-
r"""학습한 LoRA 어댑터로 중국어 자막 몇 개를 한국어 구어체로 번역해보는 테스트.

사용법:
    .venv\Scripts\python.exe test_translate.py
"""
import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 사용법: python test_translate.py [어댑터폴더]  (기본: lora_out_2 = Kaggle 7B)
ADAPTER = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "lora_out_2")
import json as _json
_base_cfg = _json.load(open(Path(ADAPTER) / "adapter_config.json", encoding="utf-8"))
BASE = _base_cfg["base_model_name_or_path"]  # 어댑터가 학습된 베이스 자동 사용
print(f"베이스: {BASE} / 어댑터: {ADAPTER}")
SYS = ("당신은 중국 예능 자막을 자연스러운 한국어 구어체로 번역하는 전문 번역가입니다. "
       "발화자 이름은 빼고 대사만, 한국 예능 자막처럼 짧고 생동감 있게 번역하세요.")

# 학습에 안 쓴 새로운 중국어 자막들로 테스트
TESTS = [
    "我跟你说这个事你别生气",
    "咱们今天必须得把这个任务完成",
    "你也太夸张了吧",
    "我感觉这个地方有点不对劲",
    "哥你这波操作我真的服了",
    "别担心 有我在呢",
    "这也太好吃了吧 我能吃三碗",
    "你到底想说什么呀",
]

print("모델 로딩 중...")
tok = AutoTokenizer.from_pretrained(BASE)
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    # 7B는 6GB에 다 안 들어가 일부 레이어를 CPU로 오프로드 (느리지만 동작)
    llm_int8_enable_fp32_cpu_offload=True)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=quant, torch_dtype=torch.bfloat16,
    device_map="auto", max_memory={0: "5GiB", "cpu": "24GiB"})
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
print("완료. 번역 테스트:\n")

for zh in TESTS:
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": zh}]
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True).to(model.device)
    n = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    ko = tok.decode(out[0][n:], skip_special_tokens=True).strip()
    print(f"  中  {zh}")
    print(f"  韓  {ko}\n")
