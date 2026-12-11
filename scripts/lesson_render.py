"""Рендер аудиоуроков (lessons/lessonNN.txt) через xVibePocketTTS.

Маркеры разметки:
    [ПАУЗА N]  - N секунд тишины;
    [ВОПРОС]    - следующий текст озвучивается голосом QUESTION_VOICE;
    [ОТВЕТ]     - возврат к основному голосу VOICE.
    LESSON=1 SEED=42 python lesson_render.py
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf
from xvibe_pocket_tts import RussianTTS

BASE = Path(os.environ.get("BASE_DIR", "/work/build"))
SRC_DIR = Path(os.environ.get("SRC_DIR", BASE / "lessons"))
OUT_DIR = Path(os.environ.get("OUT_DIR", BASE / "lessons-out"))
VOICE = os.environ.get("VOICE", "male_deep")
# второй голос для вопросов самоопросника; если не задан - вопрос читается основным
QUESTION_VOICE = os.environ.get("QUESTION_VOICE")
EQ = os.environ.get("EQ", "highpass=f=70,equalizer=f=3000:t=q:w=1:g=3,equalizer=f=6000:t=q:w=1.5:g=4,equalizer=f=9000:t=q:w=2:g=5,loudnorm=I=-16:TP=-1.5")
CHUNK = int(os.environ.get("CHUNK", "2500"))
SEED = int(os.environ.get("SEED", "42"))
LESSON = os.environ.get("LESSON", "1")
PAUSE_RE = re.compile(r"^\[ПАУЗА\s+(\d+)\]\s*$")


def make_chunks(paras):
    chunks, cur, size = [], [], 0
    for p in paras:
        cur.append(p)
        size += len(p)
        if size >= CHUNK:
            chunks.append("\n\n".join(cur))
            cur, size = [], 0
    if cur:
        chunks.append("\n\n".join(cur))
    out = []
    for c in chunks:
        if len(c) <= 3000:
            out.append(c)
            continue
        sents = re.split(r"(?<=[.!?…])\s+", c)
        cur, sz = [], 0
        for s in sents:
            if sz and sz + len(s) > 3000:
                out.append(" ".join(cur))
                cur, sz = [], 0
            cur.append(s)
            sz += len(s)
        if cur:
            out.append(" ".join(cur))
    return out


def make_silence(path, seconds):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "anullsrc=r=24000:cl=mono", "-t", str(seconds),
                    "-codec:a", "libmp3lame", "-q:a", "4", str(path)], check=True)


def main():
    src = SRC_DIR / f"lesson{int(LESSON):02d}.txt"
    if not src.exists():
        sys.exit(f"нет урока {src}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chdir = OUT_DIR / f"lesson{int(LESSON):02d}"
    chdir.mkdir(exist_ok=True)

    # разбор: сегменты текста, паузы и переключения голоса в исходном порядке
    items = []  # ("text", [абзацы], голос) или ("pause", секунды)
    paras = []
    voice = VOICE
    if QUESTION_VOICE is None:
        print("[lesson] QUESTION_VOICE не задан: вопросы будут озвучены основным голосом", flush=True)
    for line in src.read_text().splitlines():
        s = line.strip()
        if s == "[ВОПРОС]":
            if paras:
                items.append(("text", paras, voice))
                paras = []
            voice = QUESTION_VOICE or VOICE
        elif s == "[ОТВЕТ]":
            if paras:
                items.append(("text", paras, voice))
                paras = []
            voice = VOICE
        elif PAUSE_RE.match(s):
            if paras:
                items.append(("text", paras, voice))
                paras = []
            items.append(("pause", int(PAUSE_RE.match(s).group(1))))
        elif s:
            paras.append(s)
    if paras:
        items.append(("text", paras, voice))

    print("[lesson] load model...", flush=True)
    t0 = time.time()
    tts = RussianTTS(temperature=0.5)
    print(f"[lesson] model loaded in {time.time()-t0:.0f}s", flush=True)

    n = 0
    for kind, payload, *rest in items:
        if kind == "pause":
            n += 1
            mp3 = chdir / f"part{n:04d}.mp3"
            if not mp3.exists():
                make_silence(mp3, payload)
                print(f"part{n:04d} pause {payload}s", flush=True)
            continue
        seg_voice = rest[0]
        for ch in make_chunks(payload):
            n += 1
            mp3 = chdir / f"part{n:04d}.mp3"
            if mp3.exists():
                continue
            (chdir / f"part{n:04d}.txt").write_text(ch)
            t1 = time.time()
            audio = tts.generate(ch, voice=seg_voice, seed=SEED)
            wav = chdir / f"part{n:04d}.wav"
            sf.write(wav, audio.numpy(), tts.sample_rate)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                            "-codec:a", "libmp3lame", "-q:a", "4", str(mp3)], check=True)
            wav.unlink()
            print(f"part{n:04d} ok ({time.time()-t1:.0f}s synth, {len(audio)/tts.sample_rate:.0f}s audio)", flush=True)

    # склейка: части в порядке, паузы по маркерам, 0.6 c между чанками
    lst = chdir / "list.txt"
    with open(lst, "w") as f:
        n = 0
        for kind, payload, *rest in items:
            if kind == "pause":
                n += 1
                p = chdir / f"part{n:04d}.mp3"
                if p.exists():
                    f.write(f"file \x27{p.resolve()}\x27\n")
                continue
            for i, _ in enumerate(make_chunks(payload)):
                n += 1
                p = chdir / f"part{n:04d}.mp3"
                f.write(f"file \x27{p.resolve()}\x27\n")
    final = OUT_DIR / f"BB_Lesson{int(LESSON):02d}.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(lst), "-af", EQ,
                    "-codec:a", "libmp3lame", "-b:a", "192k", str(final)], check=True)
    print(f"готово: {final}", flush=True)


if __name__ == "__main__":
    main()
