#!/usr/bin/env python3
"""Единый проверочный цикл качества TTS-озвучки через ASR round-trip.

Пайплайн по главе (xvibe-out/chNN/partNNNN.mp3 + partNNNN.txt):
  1. Распознавание GigaAM v3 (onnx-asr, e2e-ctc с пунктуацией), аудио
     режется на сегменты до 30 с - по тишинам, чтобы не жрать слова
     на границах (граница ищется около кратного 30 с +/- 5 с).
  2. Сравнение с expected: нормализация (lowercase, ё->е, склейка
     дефисов, числа словами через num2words, пунктуация вон), WER
     через jiwer + словесный диф по чанкам.
  3. Кросс-чек ударений: ruaccent vs silero-stress на expected-тексте,
     расхождения на словах с 2+ слогами -> список рискованных слов.

Отчёт: markdown в $OUT_DIR (по умолчанию gigaam-check/ рядом со скриптом),
рядом сырые транскрипции по чанкам.

Env: CHAPTERS (номера через запятую, напр. "1,2"), SEG_S, GIGAAM_MODEL,
OUT_DIR.
"""
import difflib
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import jiwer
import num2words
import onnx_asr

HERE = Path(__file__).parent
MODEL = os.environ.get("GIGAAM_MODEL", "gigaam-v3-e2e-ctc")
CHAPTERS = [int(c) for c in os.environ.get("CHAPTERS", "1").split(",")]
SEG_S = int(os.environ.get("SEG_S", "30"))
OUT_DIR = Path(os.environ.get("OUT_DIR", HERE / "gigaam-check"))
SRC_ROOT = HERE / "xvibe-out"

RU_VOWELS = set("аеёиоуыэюя")


# ---------- нормализация ----------

_NUM_RE = re.compile(r"\d+")
_CLEAN_RE = re.compile(r"[^а-я\s]")


def normalize(text: str) -> list:
    """Текст -> список токенов для WER.

    Порядок: числа словами (пока не выкинули не-буквы), потом
    пунктуация вон, дефисы склеиваются (word-word -> wordword).
    """
    t = text.lower().replace("ё", "е")
    t = _NUM_RE.sub(lambda m: num2words.num2words(int(m.group()), lang="ru"), t)
    t = t.replace("-", "").replace("—", " ")
    t = _CLEAN_RE.sub(" ", t)
    return t.split()


# ---------- аудио -> сегменты ----------

def detect_silences(mp3: Path) -> list:
    """Тишины из ffmpeg silencedetect -> [(start, end), ...]."""
    p = subprocess.run(
        ["ffmpeg", "-i", str(mp3), "-af",
         "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True)
    sil, start = [], None
    for line in p.stderr.splitlines():
        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            start = float(m.group(1))
        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m and start is not None:
            sil.append((start, float(m.group(1))))
            start = None
    return sil


def split_points(mp3: Path, duration: float) -> list:
    """Границы сегментов: около кратных SEG_S, по возможности в тишине."""
    sil = detect_silences(mp3)
    points = []
    t = SEG_S
    while t < duration - 2.0:
        # ближайшая середина тишины в окне +/- 5 с от t
        best, bestd = t, 5.1
        for s, e in sil:
            mid = (s + e) / 2
            if abs(mid - t) < bestd:
                best, bestd = mid, abs(mid - t)
        points.append(best)
        t += SEG_S
    return points


def to_segments16k(mp3: Path, seg_dir: Path) -> tuple:
    """mp3 -> wav 16 кГц mono, нарезка по точкам из split_points."""
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(mp3)],
        capture_output=True, text=True, check=True).stdout.strip())
    seg_dir.mkdir(parents=True, exist_ok=True)
    points = split_points(mp3, dur)
    segs = []
    prev = 0.0
    for i, pt in enumerate(points + [dur]):
        out = seg_dir / f"seg{i:03d}.wav"
        cmd = ["ffmpeg", "-y", "-i", str(mp3), "-ss", f"{prev:.3f}",
               "-to", f"{pt:.3f}", "-ar", "16000", "-ac", "1", str(out)]
        subprocess.run(cmd, check=True, capture_output=True)
        segs.append(out)
        prev = pt
    return segs, dur


# ---------- диф слов ----------

def word_diff(ref_tokens: list, hyp_tokens: list) -> list:
    """Человеческий диф: ref->hyp, -удалённое, +вставленное."""
    ops = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, ref_tokens, hyp_tokens).get_opcodes():
        if tag == "equal":
            continue
        for k in range(max(i2 - i1, j2 - j1)):
            r = ref_tokens[i1 + k] if i1 + k < i2 else ""
            h = hyp_tokens[j1 + k] if j1 + k < j2 else ""
            ops.append(f"{r}>{h}" if r and h else
                       f"-{r}" if r else f"+{h}")
    return ops


# ---------- ударения ----------

def stress_positions(tokens: list) -> list:
    """Токены с '+' -> индекс ударной гласной (None, если метки нет)."""
    out = []
    for w in tokens:
        idx = w.find("+")
        if idx < 0:
            out.append(None)
            continue
        # метка стоит перед ударной гласной: считаем гласные до неё
        out.append(sum(1 for ch in w[:idx] if ch in RU_VOWELS))
    return out


def check_stresses(text: str, ra, sil) -> list:
    """Кросс-чек по предложениям: слова 2+ слогов с разным ударением."""
    risky = []
    for sent in re.split(r"[.!?…\n]+", text):
        sent = sent.strip()
        if not sent:
            continue
        ra_out = ra.process_all(sent)
        sil_out = sil(sent)

        def clean(s):
            s = s.lower().replace("ё", "е")
            return re.sub(r"[^а-я+\s]", " ", s).split()

        rt, st = clean(ra_out), clean(sil_out)
        if len(rt) != len(st):
            continue  # токенизация разошлась - предложение пропускаем
        rp, sp = stress_positions(rt), stress_positions(st)
        for a, pa, pb in zip(rt, rp, sp):
            syll = sum(1 for ch in a if ch in RU_VOWELS)
            if syll < 2:
                continue  # односложные - шум Silero
            if pa is not None and pb is not None and pa != pb:
                risky.append((a, pa, pb))
    return risky


# ---------- основной цикл ----------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = onnx_asr.load_model(MODEL)
    print(f"[info] модель {MODEL} загружена за {time.time()-t0:.1f} с",
          flush=True)

    ra = sil = None  # акцентуаторы грузим лениво при первом тексте
    rows = []        # (чанк, wer, ops, rtf)
    risky_total = Counter()
    n_ref_words = n_err_words = 0

    for ch in CHAPTERS:
        src = SRC_ROOT / f"ch{ch:02d}"
        parts = sorted(src.glob("part*.mp3"))
        if not parts:
            print(f"[warn] глава {ch}: нет чанков в {src}", flush=True)
            continue
        print(f"[info] глава {ch}: {len(parts)} чанков", flush=True)

        if ra is None:
            from ruaccent import RUAccent
            from silero_stress import load_accentor
            print("[info] грузим ruaccent...", flush=True)
            ra = RUAccent()
            ra.load(omograph_model_size="turbo3.1")
            print("[info] грузим silero-stress...", flush=True)
            sil = load_accentor()
            print("[info] акцентуаторы готовы", flush=True)

        transcripts = []
        for mp3 in parts:
            expected = mp3.with_suffix(".txt").read_text(encoding="utf-8")
            seg_dir = Path(tempfile.mkdtemp())
            segs, dur = to_segments16k(mp3, seg_dir)
            t1 = time.time()
            texts = []
            for s in segs:
                texts.append(model.recognize(str(s)))
                s.unlink()
            hyp = " ".join(texts)
            rtf = (time.time() - t1) / dur

            ref_t, hyp_t = normalize(expected), normalize(hyp)
            wer = jiwer.wer(" ".join(ref_t), " ".join(hyp_t)) if ref_t else 1.0
            ops = word_diff(ref_t, hyp_t)
            rows.append((f"ch{ch:02d}/{mp3.stem}", wer, ops, rtf))
            n_ref_words += len(ref_t)
            n_err_words += round(wer * len(ref_t))
            transcripts.append(f"=== {mp3.stem} (RTF {rtf:.3f}) ===\n"
                               f"--- ожидание ---\n{expected}\n"
                               f"--- распознано ---\n{hyp}\n")
            print(f"[info] {mp3.stem}: WER {wer:.3f} "
                  f"({len(ops)} слов-диффов, RTF {rtf:.3f})", flush=True)

        expected_all = "\n".join(
            p.with_suffix(".txt").read_text(encoding="utf-8")
            for p in parts)
        for w, pa, pb in check_stresses(expected_all, ra, sil):
            risky_total[(w, pa, pb)] += 1

        (OUT_DIR / f"ch{ch:02d}_transcripts.txt").write_text(
            "\n".join(transcripts), encoding="utf-8")

    # ---------- отчёт ----------
    total_wer = n_err_words / n_ref_words if n_ref_words else 0.0
    lines = [
        f"# gigaam-check отчёт (главы: {CHAPTERS}, модель {MODEL})",
        "",
        f"Общий WER: **{total_wer:.3f}** "
        f"({n_err_words} ошибочных из {n_ref_words} слов)",
        "",
        "| чанк | WER | расхождения (ref>hyp, -удалённое, +вставленное) |",
        "|---|---|---|",
    ]
    for name, wer, ops, _ in rows:
        ops_s = ", ".join(ops[:15]) + (" ..." if len(ops) > 15 else "")
        lines.append(f"| {name} | {wer:.3f} | {ops_s} |")
    lines += ["", "## Рискованные слова (ruaccent vs silero-stress)", ""]
    if risky_total:
        lines.append("| слово | ruaccent удар. | silero удар. | раз |")
        lines.append("|---|---|---|---|")
        for (w, pa, pb), n in risky_total.most_common():
            lines.append(f"| {w} | гласная №{pa+1} | гласная №{pb+1} | {n} |")
    else:
        lines.append("_(нет расхождений)_")
    lines.append("")
    report = OUT_DIR / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[done] отчёт: {report}\n\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
