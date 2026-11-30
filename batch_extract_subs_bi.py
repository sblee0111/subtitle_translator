# -*- coding: utf-8 -*-
# [평가 전용 복사본] batch_extract_subs.py와 같지만 (1) 결과를 eval_ood/에 저장하고
# (2) 중·영 이중자막에서 영어 줄을 버린다. 학습 데이터(data/)에는 손대지 않는다.
r"""영상 파일에 박힌 중국어 자막을 배치 추출 (시청 없이 파일 처리).

사용법:
    .venv\Scripts\python.exe batch_extract_subs.py "영상.mp4" ["영상2.mp4" ...]

하는 일:
    1. 0.3초 간격으로 프레임을 뽑아 하단 자막 영역을 PaddleOCR(GPU)로 인식
    2. 같은 자막이 떠 있던 시간 구간을 계산
    3. ffmpeg로 그 구간의 음성을 잘라 clips_batch/에 저장
    4. batch_data.jsonl에 (중국어 자막, 시각, 음성 파일) 저장

번역은 Claude에게 "batch_data.jsonl 번역해줘"라고 요청.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


def find_ffmpeg() -> str:
    """PATH에 없어도 winget 설치 경로까지 뒤져서 ffmpeg를 찾음."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    hits = glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*"
        r"\**\bin\ffmpeg.exe"), recursive=True)
    if hits:
        return hits[0]
    sys.exit("ffmpeg를 찾을 수 없습니다. 'winget install Gyan.FFmpeg'로 설치하세요.")


FFMPEG = find_ffmpeg()

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch  # noqa: F401 — paddle의 CUDA DLL보다 먼저 로드해야 함
from paddleocr import PaddleOCR
import paddle
import cv2

DATA_DIR = Path(__file__).parent / "eval_ood"  # 평가용: 학습 폴더(data/)와 분리


def safe_stem(video: Path) -> str:
    """파일명에서 폴더/특수문자를 지운 안전한 영상 식별자."""
    return re.sub(r"[^\w가-힣]+", "_", video.stem).strip("_") or "video"


def paths_for(video: Path):
    """영상별 (jsonl 파일, 음성 클립 폴더) 경로를 반환."""
    stem = safe_stem(video)
    DATA_DIR.mkdir(exist_ok=True)
    return DATA_DIR / f"{stem}.jsonl", DATA_DIR / f"{stem}_clips"


SAMPLE_SEC = 0.3        # 프레임 샘플 간격
SUB_TOP, SUB_BOTTOM = 0.70, 0.98  # 자막 영역: 화면 세로 70%~98% 구간
MIN_CONFIDENCE = 0.7    # OCR 신뢰도 (배치는 정확도 우선으로 높게)
MIN_DUR = 0.5           # 이보다 짧게 뜬 자막은 버림
MIN_HANZI_RATIO = 0.3   # 한자 비율이 낮으면 자막 아님 (로고·워터마크 차단)


def extract_audio(video: Path) -> np.ndarray:
    """ffmpeg로 16kHz 모노 float 오디오 추출."""
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "audio.wav"
        subprocess.run(
            [FFMPEG, "-y", "-i", str(video), "-vn",
             "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
            check=True, capture_output=True)
        with wave.open(str(wav_path)) as wf:
            data = np.frombuffer(wf.readframes(wf.getnframes()), np.int16)
    return data


def save_clip(audio: np.ndarray, start: float, end: float, name: str,
              clips_dir: Path) -> str | None:
    seg = audio[int(start * 16000):int(end * 16000)]
    if len(seg) < 16000 * 0.3 or np.abs(seg).max() < 200:
        return None  # 너무 짧거나 무음
    clips_dir.mkdir(exist_ok=True)
    with wave.open(str(clips_dir / name), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(seg.astype(np.int16).tobytes())
    return name


def hanzi_ratio(text: str) -> float:
    hanzi = sum("一" <= c <= "鿿" for c in text)
    return hanzi / max(len(text), 1)


def already_done_until(data_file: Path) -> float:
    """이 영상이 이미 어디까지 처리됐는지 (이어하기용)."""
    if not data_file.exists():
        return 0.0
    done = 0.0
    with data_file.open(encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            done = max(done, e.get("end", 0))
    return done


def process(video: Path, ocr) -> int:
    print(f"\n=== {video.name} ===")
    data_file, clips_dir = paths_for(video)
    print(f"결과 -> {data_file.name}")
    print("음성 추출 중...")
    audio = extract_audio(video)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * SAMPLE_SEC))
    duration_min = total_frames / fps / 60
    print(f"영상 {duration_min:.1f}분, {SAMPLE_SEC}초 간격으로 자막 인식 중...")

    resume_t = already_done_until(data_file)
    if resume_t > 0:
        print(f"이어하기: {resume_t/60:.0f}분 지점부터 재개")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(resume_t * fps))

    kept = 0
    frame_idx = int(resume_t * fps)  # 이어하기 시 시각 계산 기준도 이동
    last_norm = ""      # 현재 확정된 자막
    candidate = None    # 확정 대기 (두 샘플 연속 동일해야 확정)
    pending = None      # (자막, 시작 시각)
    # 이어하기 시 기존 클립 번호와 겹치지 않게 이어서 매김
    counter = sum(1 for _ in data_file.open(encoding="utf-8")) \
        if data_file.exists() else 0

    def flush(end_t: float):
        nonlocal kept, counter, pending
        if pending is None:
            return
        text, start_t = pending
        pending = None
        if end_t - start_t < MIN_DUR:
            return
        counter += 1
        clip = save_clip(audio, max(0, start_t - 0.3), end_t + 0.2,
                         f"s{counter:05d}.wav", clips_dir)
        if clip is None:
            return  # 무음 위에 뜬 글자는 자막이 아닐 가능성이 큼
        with data_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "source": text,
                "translation": "",
                "engine": "ocr-batch",
                "video": video.name,
                "start": round(start_t, 1),
                "end": round(end_t, 1),
                "audio": clip,
            }, ensure_ascii=False) + "\n")
        kept += 1

    while True:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        ok, frame = cap.retrieve()
        frame_idx += 1
        if not ok:
            continue
        t = frame_idx / fps

        h, w = frame.shape[:2]
        band = frame[int(h * SUB_TOP):int(h * SUB_BOTTOM)]
        page = ocr.predict(band)[0]
        # 대사 자막은 화면 중앙에 위치 — 가로 중앙 60% 안에 중심이 있는
        # 조각만 취해서 구석의 워터마크(芒果tv 등)·이름표를 걸러냄
        pieces = []
        for tx, conf, poly in zip(page["rec_texts"], page["rec_scores"],
                                  page["rec_polys"]):
            if conf < MIN_CONFIDENCE:
                continue
            cx = float(np.mean([p[0] for p in poly]))
            if not (w * 0.2 <= cx <= w * 0.8):
                continue
            # 중·영 이중자막 영상: 영어 줄 조각은 버리고 중국어 조각만 취함
            if hanzi_ratio(re.sub(r"\s+", "", tx)) < MIN_HANZI_RATIO:
                continue
            pieces.append(tx.strip())
        text = " ".join(p for p in pieces if p).strip()
        norm = re.sub(r"\s+", "", text)
        is_sub = len(norm) >= 2 and hanzi_ratio(norm) >= MIN_HANZI_RATIO

        if not is_sub:
            if last_norm:  # 자막이 사라짐 → 직전 자막 구간 종료
                flush(t)
                last_norm = ""
            candidate = None
        elif norm == last_norm:
            candidate = None
        elif candidate == norm:  # 두 샘플 연속 동일 → 새 자막 확정
            candidate = None
            flush(t)
            last_norm = norm
            pending = (text, t)
        else:
            candidate = norm

        if frame_idx % (step * 600) < step:  # 약 3분 간격 진행 표시
            print(f"  진행 {t/60:.0f}분 / {duration_min:.0f}분 "
                  f"(수집 {kept}건)", flush=True)

    flush(total_frames / fps)
    cap.release()
    print(f"완료: {kept}문장 저장")
    return kept


def main():
    videos = [Path(a) for a in sys.argv[1:] if not a.startswith("-")]
    if not videos:
        sys.exit("사용법: python batch_extract_subs.py <영상파일> [...]")
    for v in videos:
        if not v.exists():
            sys.exit(f"파일 없음: {v}")

    # --cpu 플래그나 OCR_DEVICE=cpu 면 CPU로 강제 (예: GPU에서 학습 중일 때 동시 추출용)
    force_cpu = "--cpu" in sys.argv or os.environ.get("OCR_DEVICE", "").lower() == "cpu"
    device = "cpu" if force_cpu else ("gpu" if paddle.device.is_compiled_with_cuda() else "cpu")
    print(f"PaddleOCR 로딩 ({device}){' [CPU 강제]' if force_cpu else ''}...")
    ocr = PaddleOCR(lang="ch", device=device,
                    use_textline_orientation=False,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False, enable_mkldnn=False)

    total = sum(process(v, ocr) for v in videos)
    print(f"\n총 {total}문장 (영상 {len(videos)}개, data/*.jsonl 개별 저장)")
    print("다음 단계: Claude에게 'batch_data.jsonl 구어체로 번역해줘'라고 요청")


if __name__ == "__main__":
    main()
