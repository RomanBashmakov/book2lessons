#!/usr/bin/env python3
"""Разбор gkr-6-angora.fb2 на главы -> build/angora/chNN_<title>.txt.

Один файл = одна глава (section с <title>), абзацы через пустую строку.
Текст чистится: без тегов, пустых абзацев и служебных <empty-line>.
Выходной каталог передаётся аргументом (по умолчанию build/angora).
"""
import re
import sys
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET

FB2 = Path(sys.argv[1] if len(sys.argv) > 1 else
           Path(__file__).parent.parent / "gkr-6-angora.fb2")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "angora")

NS = {"fb": "http://www.gribuser.ru/xml/fictionbook/2.0"}


def text_of(p):
    return "".join(p.itertext()).strip()


def safe_name(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^\w\- ]", "", s, flags=re.UNICODE).strip()
    return re.sub(r"\s+", "_", s)[:40] or "untitled"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = ET.parse(FB2).getroot()
    body = root.find("fb:body", NS)
    sections = body.findall("fb:section", NS)
    if not sections:  # главы лежат прямо в body без обёртки
        sections = [body]

    n = 0
    total = 0
    for sec in sections:
        title_el = sec.find("fb:title", NS)
        title = text_of(title_el.find("fb:p", NS)) if title_el is not None else ""
        if not title:  # вырожденная секция (тело книги без заголовка)
            title = "Текст"
        n += 1
        paras = []
        for p in sec.findall("fb:p", NS):
            t = text_of(p)
            if t:
                paras.append(t)
        text = "\n\n".join(paras)
        total += len(text)
        fn = OUT / f"ch{n:02d}_{safe_name(title)}.txt"
        fn.write_text(title + "\n\n" + text, encoding="utf-8")
        print(f"{fn.name}\t{len(paras)} абз.\t{len(text)} зн.")

    print(f"Итого: {n} глав, {total} знаков текста")


if __name__ == "__main__":
    main()
