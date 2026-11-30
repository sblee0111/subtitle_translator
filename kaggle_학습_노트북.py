# ============================================================
#  Kaggle 노트북용 자막 번역기 QLoRA 학습 (T4/P100 16GB)
#  - 아래 각 셀을 Kaggle 노트북 셀에 순서대로 복붙해서 실행
#  - Settings > Accelerator = "GPU T4 x2" (또는 P100) 로 설정
#  - T4/P100은 bf16 미지원 → fp16 사용 (로컬 bf16과 다름)
#  - dataset/train.jsonl 을 Kaggle Dataset으로 업로드해 attach
# ============================================================


# %% [셀 1] 라이브러리 설치 --------------------------------------------------
!pip -q install -U "transformers>=4.44" peft trl datasets accelerate bitsandbytes


# %% [셀 2] 설정 & 데이터 로드 ----------------------------------------------
# ★ T4 x2는 GPU 2개 → 모델이 두 장에 쪼개져 device 충돌남.
#   GPU 1개만 쓰게 고정 (7B QLoRA는 T4 한 장 16GB로 충분).
#   이 두 줄은 torch import보다 먼저 실행돼야 함 → 커널 재시작 후 셀2부터 다시 실행!
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json, glob, torch
from datasets import Dataset

# --- 여기만 취향껏 바꾸면 됨 ---
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # 최고 품질(권장). 더 빠르게 원하면 3B로.
BATCH      = 6                             # 7B는 6, 3B면 16으로
GRAD_CKPT  = True                          # 7B는 True(메모리 절약), 3B면 False(빠름)
OUT_DIR    = "/kaggle/working/lora_out"
# -----------------------------

# train.jsonl 경로 자동 탐색 (Kaggle Dataset으로 attach 하면 /kaggle/input/... 에 들어옴)
cands = glob.glob("/kaggle/input/**/train.jsonl", recursive=True) + \
        glob.glob("/kaggle/working/train.jsonl")
assert cands, "train.jsonl 을 Kaggle Dataset으로 업로드해 attach 하세요"
TRAIN = cands[0]
print("데이터:", TRAIN)

rows = [json.loads(l) for l in open(TRAIN, encoding="utf-8") if l.strip()]
ds = Dataset.from_list(rows)
print("학습 샘플", len(ds), "개")


# %% [셀 3] 모델 로드 (4bit QLoRA, fp16) ------------------------------------
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # T4/P100 → fp16
    bnb_4bit_use_double_quant=True)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, quantization_config=quant,
    torch_dtype=torch.float16,
    device_map={"": 0})   # ★ 전부 GPU 0 한 장에만 (T4 x2에서 쪼개짐 방지)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=GRAD_CKPT)
if GRAD_CKPT:
    model.config.use_cache = False

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"])


# %% [셀 4] 학습 -------------------------------------------------------------
from trl import SFTTrainer, SFTConfig

cfg = SFTConfig(
    output_dir=OUT_DIR, num_train_epochs=3,
    per_device_train_batch_size=BATCH, gradient_accumulation_steps=1,
    learning_rate=2e-4, warmup_ratio=0.03, logging_steps=20,
    # T4는 bf16 미지원 + fp16 GradScaler가 bf16 grad와 충돌 → 혼합정밀도 끔.
    # QLoRA는 베이스가 4bit라 스케일러 없이도 안정적으로 학습됨.
    save_strategy="epoch", fp16=False, bf16=False,
    max_length=512, packing=False,
    gradient_checkpointing=GRAD_CKPT,
    gradient_checkpointing_kwargs={"use_reentrant": False} if GRAD_CKPT else None,
    optim="paged_adamw_8bit", report_to="none")

trainer = SFTTrainer(model=model, train_dataset=ds,
                     peft_config=lora, args=cfg, processing_class=tok)
trainer.train()
trainer.save_model(OUT_DIR)
print("완료 ->", OUT_DIR)


# %% [셀 5] 어댑터 압축 (다운로드용) -----------------------------------------
# 실행 후 오른쪽 Output 패널에서 lora_out.zip 다운로드 → 로컬 프로젝트 폴더에 풀기
# (OUT_DIR 변수에 의존하지 않게 경로를 직접 씀 — 세션 재연결로 변수 날아가도 동작)
import os, shutil
_OUT = "/kaggle/working/lora_out"
print("저장된 파일:", os.listdir(_OUT))   # adapter_model.safetensors 있으면 정상
shutil.make_archive(_OUT, "zip", _OUT)
print("lora_out.zip 생성됨 (Output에서 다운로드)")
