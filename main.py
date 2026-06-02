import gradio as gr
import asyncio
import edge_tts
import subprocess
import os
import uuid
from pathlib import Path
from PIL import Image

# 📍 Все пути делаем АБСОЛЮТНЫМИ (критично для Gradio)
TEMP_DIR = Path("temp").absolute()
TEMP_DIR.mkdir(exist_ok=True)

WAV2LIP_DIR = Path("/home/student/Desktop/test/Wav2Lip").absolute()
CHECKPOINT_PATH = WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"

def resize_image_for_wav2lip(image_path: str, max_size: int = 256) -> str:
    """Уменьшает фото до безопасного размера для GPU"""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if w > h:
        new_w, new_h = max_size, int(h * max_size / w)
    else:
        new_w, new_h = int(w * max_size / h), max_size
    img_resized = img.resize((new_w, new_h), Image.LANCZOS)
    out_path = TEMP_DIR / f"resized_{uuid.uuid4()}.jpg"
    img_resized.save(out_path, quality=85)
    return str(out_path)

async def generate_tts(text: str) -> str:
    """Синтез речи (всегда Дмитрий)"""
    audio_path = TEMP_DIR / f"{uuid.uuid4()}.wav"
    comm = edge_tts.Communicate(text, "ru-RU-DmitryNeural")
    await comm.save(str(audio_path))
    return str(audio_path)

def run_wav2lip(image_path: str, audio_path: str) -> str:
    """Генерация видео через Wav2Lip"""
    prepared_face = resize_image_for_wav2lip(image_path)
    video_path = TEMP_DIR / f"{uuid.uuid4()}.mp4"

    cmd = [
        "python", str(WAV2LIP_DIR / "inference.py"),
        "--checkpoint_path", str(CHECKPOINT_PATH),
        "--face", str(Path(prepared_face).absolute()),
        "--audio", str(Path(audio_path).absolute()),
        "--outfile", str(video_path),
        "--fps", "24", "--resize_factor", "4",
        "--face_det_batch_size", "1", "--wav2lip_batch_size", "1", "--nosmooth"
    ]

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(WAV2LIP_DIR), env=env)
    if Path(prepared_face).exists(): Path(prepared_face).unlink()
    if result.returncode != 0 or not video_path.exists():
        raise RuntimeError(f"Wav2Lip error: {result.stderr[:300]}")
    return str(video_path)

def create_avatar_video(image, text):
    """Основной пайплайн"""
    if not image or not text.strip():
        return None
    try:
        audio = asyncio.run(generate_tts(text))
        video = run_wav2lip(image, audio)
        if Path(audio).exists(): Path(audio).unlink()
        # Gradio требует абсолютный путь в виде строки
        return str(Path(video).absolute())
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return None

# 🖥 Интерфейс
with gr.Blocks(title="Нейро-Аватар | Чемпионат 2026") as demo:
    gr.Markdown("# 🎬 Генератор видео с цифровым аватаром")
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="filepath", label="📷 Фото лица (анфас)")
            text_input = gr.Textbox(label="📝 Текст для озвучки", lines=3, placeholder="Введите текст...")
            btn = gr.Button("🚀 Сгенерировать", variant="primary")
        with gr.Column():
            # gr.File надёжнее отдаёт файлы, чем gr.Video (браузерные ограничения)
            output = gr.File(label="🎥 Результат (нажмите для воспроизведения)")

    btn.click(
        fn=create_avatar_video,
        inputs=[img_input, text_input],
        outputs=[output],
        api_name="generate_avatar"  # ✅ API endpoint: /gradio_api/call/generate_avatar
    )

if __name__ == "__main__":
    # server_name="127.0.0.1" решает проблемы с CORS
    # allowed_paths разрешает отдачу файлов из temp/
    demo.launch(server_name="127.0.0.1", server_port=7860, allowed_paths=[str(TEMP_DIR)])