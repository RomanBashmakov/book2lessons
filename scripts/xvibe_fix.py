#!/usr/bin/env python3
"""Пилот пересинтеза с исправленными ударениями (по отчёту gigaam-check).

Берёт начало текста чанка (partNNNN.txt), втыкает явные метки U+0301
в слова из STRESS_OVERRIDES (xVibe такие слова защищает от перезаписи
встроенным RUAccent) и рендерит тем же голосом/seed, что xvibe_render.py.
Сравнивается с оригиналом на слух + через ASR round-trip.

Env: SRC (путь к partNNNN.txt), TEXT_LIMIT (знаков), OUT_DIR, VOICE, SEED.
"""
import os
import re
import subprocess
from pathlib import Path

import soundfile as sf
from xvibe_pocket_tts import RussianTTS

SRC = Path(os.environ["SRC"])
TEXT_LIMIT = int(os.environ.get("TEXT_LIMIT", "1000"))
OUT_DIR = Path(os.environ.get("OUT_DIR", Path(__file__).parent / "xvibe-fixed-test"))
VOICE = os.environ.get("VOICE", "male_deep")
SEED = int(os.environ.get("SEED", "42"))
EQ = "highpass=f=70,equalizer=f=3000:t=q:w=1:g=3,equalizer=f=6000:t=q:w=1.5:g=4,equalizer=f=9000:t=q:w=2:g=5,loudnorm=I=-16:TP=-1.5"

VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"

# слово -> индекс ударной гласной (0-based, по порядку гласных).
# Источник: ручной контроль на слух (пенящиеся) + silero-stress (струи),
# расхождения из отчёта gigaam-check.
STRESS_OVERRIDES = {
    "пенящиеся": 1,  # пенЯщиеся - баг xVibe, round-trip не ловит
    "струи": 0,      # стрУи - ruaccent ошибается, xVibe наследует
}


def trim_to_sentence(text: str, limit: int) -> str:
    """Обрезать до limit знаков, но по границе предложения.

    Обрыв посреди предложения -> модель не видит точки -> генерация
    до лимита без EOS -> мусор в хвосте аудио.
    """
    t = text[:limit]
    m = list(re.finditer(r"[.!?…][»”']?\s", t))
    return t[:m[-1].end()].rstrip() if m else t


def mark_word(word: str, idx: int) -> str:
    """Вставить U+0301 после гласной №idx."""
    seen = -1
    for i, ch in enumerate(word):
        if ch in VOWELS:
            seen += 1
            if seen == idx:
                return word[:i + 1] + "\u0301" + word[i + 1:]
    return word


def apply_overrides(text: str) -> str:
    for w, idx in STRESS_OVERRIDES.items():
        text = re.sub(rf"(?<![а-яёА-ЯЁ]){re.escape(w)}(?![а-яёА-ЯЁ])",
                      lambda m: mark_word(m.group(0), idx), text)
    return text


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = trim_to_sentence(SRC.read_text(encoding="utf-8"), TEXT_LIMIT)
    marked = apply_overrides(raw)
    (OUT_DIR / "text_marked.txt").write_text(marked, encoding="utf-8")

    print("[xvibe-fix] load model...", flush=True)
    tts = RussianTTS(temperature=0.5)
    audio = tts.generate(marked, voice=VOICE, seed=SEED)
    wav = OUT_DIR / f"{SRC.stem}_fixed.wav"
    sf.write(wav, audio.numpy(), tts.sample_rate)
    mp3 = OUT_DIR / f"{SRC.stem}_fixed.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                    "-af", EQ, "-codec:a", "libmp3lame", "-q:a", "4",
                    str(mp3)], check=True)
    wav.unlink()
    dur = len(audio) / tts.sample_rate
    print(f"[done] {mp3} ({dur:.0f}s аудио)", flush=True)


if __name__ == "__main__":
    main()
