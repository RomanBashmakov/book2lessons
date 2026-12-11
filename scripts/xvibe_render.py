"""Рендер книги ГКР-6 «Аньгора» через xVibePocketTTS (CPU, RUAccent встроен).

Использование (в контейнере, mount /work = ~/podcast-render):
    python xvibe_render.py                # главы из CHAPTERS (default 1)
    CHAPTERS=1-12 SEED=42 python xvibe_render.py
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
SRC_DIR = BASE / "angora"
OUT_DIR = Path(os.environ.get("OUT_DIR", BASE / "xvibe-out"))
VOICE = os.environ.get("VOICE", "male_deep")
EQ = os.environ.get("EQ", "highpass=f=70,equalizer=f=3000:t=q:w=1:g=3,equalizer=f=6000:t=q:w=1.5:g=4,equalizer=f=9000:t=q:w=2:g=5,loudnorm=I=-16:TP=-1.5")
CHUNK = int(os.environ.get("CHUNK", "2500"))
SEED = int(os.environ.get("SEED", "42"))
CHAPTERS = os.environ.get("CHAPTERS", "1")


def parse_chapters(spec):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def chapter_files():
    return sorted(SRC_DIR.glob("ch*.txt"))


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
    for c in chunks:  # жёсткий лимит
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


def main():
    files = chapter_files()
    if not files:
        sys.exit(f"нет глав в {SRC_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[xvibe] load model...", flush=True)
    t0 = time.time()
    tts = RussianTTS(temperature=0.5)
    print(f"[xvibe] model loaded in {time.time()-t0:.0f}s", flush=True)

    for num in parse_chapters(CHAPTERS):
        src = files[num - 1]
        chdir = OUT_DIR / f"ch{num:02d}"
        chdir.mkdir(exist_ok=True)
        chunks = make_chunks([p for p in src.read_text().split("\n") if p.strip()])
        print(f"=== глава {num} ({src.stem}): {len(chunks)} чанков ===", flush=True)
        for i, raw in enumerate(chunks):
            mp3 = chdir / f"part{i:04d}.mp3"
            if mp3.exists():
                continue
            (chdir / f"part{i:04d}.txt").write_text(raw)
            t1 = time.time()
            audio = tts.generate(raw, voice=VOICE, seed=SEED)
            wav = chdir / f"part{i:04d}.wav"
            sf.write(wav, audio.numpy(), tts.sample_rate)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                            "-codec:a", "libmp3lame", "-q:a", "4", str(mp3)], check=True)
            wav.unlink()
            dur = len(audio) / tts.sample_rate
            print(f"part{i:04d} ok ({time.time()-t1:.0f}s synth, {dur:.0f}s audio)", flush=True)

        parts = sorted(chdir.glob("part*.mp3"))
        final = OUT_DIR / f"GKR6_Angora_{src.stem}.mp3"
        lst = chdir / "list.txt"
        pause = chdir / "pause.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", "anullsrc=r=24000:cl=mono", "-t", "0.6", "-codec:a",
                        "libmp3lame", "-q:a", "4", str(pause)], check=True)
        with open(lst, "w") as f:
            for k, p in enumerate(parts):
                f.write(f"file '{p.resolve()}'\n")
                if k < len(parts) - 1:
                    f.write(f"file '{pause.resolve()}'\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat",
                        "-safe", "0", "-i", str(lst), "-af", EQ,
                        "-codec:a", "libmp3lame", "-b:a", "192k", str(final)],
                       check=True)
        pause.unlink()
        print(f"готово: {final}", flush=True)


if __name__ == "__main__":
    main()
