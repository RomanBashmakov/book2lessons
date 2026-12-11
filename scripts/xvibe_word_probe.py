#!/usr/bin/env python3
"""Проба ударения в изолированном слове: варианты написания -> wav.

Варианты "пенящиеся": без метки, U+0301 (пеня́щиеся), дефис на границе
слогов (пен-Я-щиеся - текстовый трюк), слитно с заглавной (пенЯщиеся).
Выход: OUT_DIR/wordNN.wav + manifest.txt.
"""
import os
import time
from pathlib import Path

import soundfile as sf
from xvibe_pocket_tts import RussianTTS

OUT_DIR = Path(os.environ.get("OUT_DIR", Path(__file__).parent / "xvibe-word-probe"))
VOICE = os.environ.get("VOICE", "male_deep")
SEED = int(os.environ.get("SEED", "42"))

VARIANTS = [
    "пенящиеся",          # сырое - что выдаёт встроенный акцентуатор
    "пеня́щиеся",          # явная метка U+0301
    "пенящиеся",          # дубль сырого (контроль детерминизма)
    "пенные",             # синоним - эталон правильного ударения на "е"
    "струи",              # сырое
    "стру́и",              # метка (уши подтвердили - работает)
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[probe] load model...", flush=True)
    tts = RussianTTS(temperature=0.5)
    rows = []
    for i, w in enumerate(VARIANTS):
        t0 = time.time()
        audio = tts.generate(w, voice=VOICE, seed=SEED)
        wav = OUT_DIR / f"word{i:02d}.wav"
        sf.write(wav, audio.numpy(), tts.sample_rate)
        dur = len(audio) / tts.sample_rate
        rows.append(f"word{i:02d}.wav\t{dur:.2f}s\t{w}")
        print(f"word{i:02d}: {repr(w)} -> {dur:.2f}s "
              f"({time.time()-t0:.0f}s synth)", flush=True)
    (OUT_DIR / "manifest.txt").write_text(
        "\n".join(rows), encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
