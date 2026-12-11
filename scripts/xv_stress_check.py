#!/usr/bin/env python3
"""Акустический детектор ударного слога для готовых wav (без CV3).

Слоговая сегментация + оценка слога F0*RMS*длительность (подход из
stress_detect.py), сравнение с эталонным индексом гласной из manifest.
Запуск в контейнере с librosa и pyworld (podcast-cosyvoice).
Вход: PROBE_DIR с wordNN.wav + manifest.txt (имя\tдлительность\tслово).
"""
import csv
import os
import re
from pathlib import Path

import numpy as np

PROBE_DIR = Path(os.environ["PROBE_DIR"])
VOWELS = "аеёиоуыэюя"
ACUTE = "\u0301"


def vowel_positions(word):
    w = word.lower()
    return [i for i, c in enumerate(w) if c in VOWELS]


def expected_stress(marked):
    w = marked.lower()
    vp = vowel_positions(marked)
    for i, c in enumerate(w):
        if c == ACUTE and i > 0 and w[i - 1] in VOWELS:
            if (i - 1) in vp:
                return vp.index(i - 1)
    return None


def forced_segments(sm, thr, n):
    peaks = []
    for i in range(1, len(sm) - 1):
        if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thr:
            if not peaks or i - peaks[-1] > 8:
                peaks.append(i)
    if len(peaks) > n:
        peaks = sorted(sorted(peaks, key=lambda i: -sm[i])[:n])
    if len(peaks) < n:
        bounds = [round(i * len(sm) / n) for i in range(n + 1)]
        return [(bounds[i], bounds[i + 1]) for i in range(n)]
    bounds = [0]
    for p, q in zip(peaks[:-1], peaks[1:]):
        bounds.append(p + int(np.argmin(sm[p:q + 1])))
    bounds.append(len(sm))
    return [(bounds[i], bounds[i + 1]) for i in range(n)]


def detect_stress(wav, sr, n_syll):
    import librosa
    import pyworld as pw
    x = wav.astype(np.float64)
    hop = int(sr * 0.01)
    rms = librosa.feature.rms(y=wav, frame_length=int(sr * 0.02),
                              hop_length=hop)[0]
    if len(rms) == 0 or rms.max() < 1e-4:
        return None, []
    thr = rms.max() * 0.06
    pos = np.where(rms > thr)[0]
    x = x[pos[0] * hop: (pos[-1] + 1) * hop]
    rms2 = librosa.feature.rms(y=x, frame_length=int(sr * 0.02),
                               hop_length=hop)[0]
    f0, t = pw.harvest(x, sr, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, sr)
    k = 5
    sm = np.convolve(rms2, np.ones(k) / k, mode="same")
    if len(sm) < n_syll * 3:
        return None, []
    segs = forced_segments(sm, thr, n_syll)
    scores = []
    for (s, e) in segs:
        v = f0[s:e]
        v = v[v > 0]
        mf0 = float(v.mean()) if len(v) else 0.0
        scores.append(mf0 * float(sm[s:e].mean()) * (e - s) * 0.01)
    if not scores:
        return None, []
    mx = max(scores) or 1.0
    return int(np.argmax(scores)), [round(s / mx, 2) for s in scores]


def main():
    rows = []
    for line in (PROBE_DIR / "manifest.txt").read_text(
            encoding="utf-8").splitlines():
        name, dur, word = line.split("\t")
        wav, sr = __import__("soundfile").read(PROBE_DIR / name)
        n_s = len(vowel_positions(word))
        if n_s < 2:
            continue
        got, scores = detect_stress(wav, sr, n_s)
        exp = expected_stress(word)
        ok = "?" if got is None or exp is None else str(got == exp).lower()
        rows.append({"file": name, "word": word, "syllables": n_s,
                     "detected": got, "expected": exp, "match": ok,
                     "scores": scores})
        print(f"{word!r}: detected={got} expected={exp} "
              f"scores={scores} match={ok}", flush=True)
    with (PROBE_DIR / "stress_results.csv").open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
