# ============================================================
#  Kaggle: LoRA 병합 → GGUF(Q4_K_M) 변환 노트북
#  결과물: qwen7b-subtitle-q4km.gguf (~4.7GB) → 로컬 6GB GPU에서 실행 가능
#
#  세팅:
#   1. New Notebook
#   2. Settings → Accelerator = None (CPU면 충분, GPU 할당량 아낌)
#   3. Settings → Internet = ON
#   4. Add Input → "Your Work" → 7B 학습 돌린 노트북 선택 (lora_out이 마운트됨)
#   5. 아래 셀들 붙여넣고 → Save Version → Save & Run All (Commit)
#   예상 소요: 40~60분 (전부 CPU 작업)
# ============================================================


# %% [셀 1] 설치 + llama.cpp 준비 -------------------------------------------
# (따옴표 없이 — Jupyter가 ! 줄의 따옴표를 문자열로 착각해 빨갛게 칠하는 것 방지.
#  -U가 최신을 설치하므로 버전 조건 불필요)
!pip -q install -U transformers peft accelerate sentencepiece
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/tmp_llamacpp
!pip -q install -r /kaggle/tmp_llamacpp/requirements/requirements-convert_hf_to_gguf.txt
# 양자화 도구만 CPU로 빌드 (~5분)
!cmake -S /kaggle/tmp_llamacpp -B /kaggle/tmp_llamacpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null
!cmake --build /kaggle/tmp_llamacpp/build --target llama-quantize -j4 > /dev/null
# ★ 중요: 위 requirements가 numpy·protobuf를 구버전으로 낮춰서 Kaggle 기본 라이브러리와
#   바이너리 충돌남 → 마지막에 다시 최신으로 올려야 셀 2가 돌아감
!pip -q install -U numpy
!pip -q install protobuf==5.29.5
# Kaggle의 구버전 torchao(0.10)를 peft가 거부함 → 필요 없는 패키지라 제거
!pip -q uninstall -y torchao
print("준비 완료")


# %% [셀 2] LoRA 병합 (CPU, ~15분) -------------------------------------------
import os, glob, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

cands = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
assert cands, "Add Input → Your Work 로 7B 학습 노트북을 붙이세요"
ADAPTER = os.path.dirname(sorted(cands, key=len)[0])
BASE = json.load(open(f"{ADAPTER}/adapter_config.json"))["base_model_name_or_path"]
print("어댑터:", ADAPTER, "/ 베이스:", BASE)

MERGED = "/kaggle/tmp_merged"   # 임시 (Output 20GB 한도 안 먹게 working 밖에)
# ⚠️ 이 셀은 커널당 딱 한 번만 실행할 것! 에러 후 재실행 전엔 반드시 커널 재시작
#    (모델 15GB가 메모리에 남은 채 또 로딩하면 30GB로 OOM → 세션 강제 재시작됨)
import gc
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, low_cpu_mem_usage=True)  # CPU에 fp16 로드
model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()   # LoRA를 본체 가중치에 흡수
model.save_pretrained(MERGED, max_shard_size="2GB")
tok.save_pretrained(MERGED)
del model; gc.collect()
print("병합 완료 ->", MERGED)


# %% [셀 3] GGUF 변환 + Q4_K_M 양자화 (~20분) ---------------------------------
# f16 GGUF(임시) → Q4_K_M(최종, /kaggle/working에 저장)
!python /kaggle/tmp_llamacpp/convert_hf_to_gguf.py /kaggle/tmp_merged \
    --outtype f16 --outfile /kaggle/tmp_f16.gguf
!rm -rf /kaggle/tmp_merged
!/kaggle/tmp_llamacpp/build/bin/llama-quantize \
    /kaggle/tmp_f16.gguf /kaggle/working/qwen7b-subtitle-q4km.gguf Q4_K_M
!rm -f /kaggle/tmp_f16.gguf
import os
sz = os.path.getsize("/kaggle/working/qwen7b-subtitle-q4km.gguf") / 1e9
print(f"완료: qwen7b-subtitle-q4km.gguf ({sz:.1f} GB) — Output에서 다운로드")
