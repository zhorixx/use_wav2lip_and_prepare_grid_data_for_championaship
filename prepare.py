# prepare_dataset.py
import os
import cv2
import subprocess
import json
from pathlib import Path

VIDEO_DIR = "/home/student/Downloads/s1/s1"  # путь к папке с видео
OUT_DIR = "wav2lip_finetune_data"

os.makedirs(f"{OUT_DIR}/faces", exist_ok=True)
os.makedirs(f"{OUT_DIR}/audio", exist_ok=True)

# Ищем ТОЛЬКО .mpg файлы (игнорируем Thumbs.db и другие)
videos = [f for f in Path(VIDEO_DIR).glob("*.mpg") if f.name != "Thumbs.db"]
print(f"Найдено видео: {len(videos)}")

metadata = []
for idx, vid in enumerate(videos):
    try:
        vid_id = f"{idx:04d}"

        # 1. Извлекаем первый кадр
        cap = cv2.VideoCapture(str(vid))
        ret, frame = cap.read()
        cap.release()

        if not ret:
            continue

        face_path = f"{OUT_DIR}/faces/{vid_id}.jpg"
        cv2.imwrite(face_path, frame)

        # 2. Извлекаем аудио
        audio_path = f"{OUT_DIR}/audio/{vid_id}.wav"
        subprocess.run([
            "ffmpeg", "-y", "-i", str(vid), "-vn",
            "-acodec", "pcm_s16le", "-ar", "16000", audio_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        metadata.append({
            "id": vid_id,
            "face": face_path,
            "audio": audio_path
        })

        if (idx + 1) % 100 == 0:
            print(f"Обработано {idx + 1}/{len(videos)}")

    except Exception as e:
        print(f"Ошибка {vid.name}: {e}")

with open(f"{OUT_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Готово: {len(metadata)} видео")