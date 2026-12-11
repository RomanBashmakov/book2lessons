import glob, os, subprocess
base = "/home/rbashmakov/podcast-render/build"
out = os.path.join(base, "xvibe-out")
total_d = total_c = 0
for f in sorted(glob.glob(out + "/GKR6*.mp3")):
    d = subprocess.run(["docker", "run", "--rm", "-v", "/home/rbashmakov/podcast-render:/work",
                        "-w", "/work/build/xvibe-out", "xvibe-tts", "ffprobe", "-v", "error",
                        "-show_entries", "format=duration", "-of", "csv=p=0",
                        os.path.basename(f)], capture_output=True, text=True).stdout.strip()
    name = os.path.basename(f).replace("GKR6_Angora_", "").replace(".mp3", "")
    src = os.path.join(base, "angora", name + ".txt")
    c = len(open(src, encoding="utf-8").read()) if os.path.exists(src) else 0
    d = float(d)
    ratio = c / d if d else 0
    total_d += d; total_c += c
    flag = " <-- ПРОВЕРИТЬ (мало аудио)" if ratio > 20 else ""
    print(f"{os.path.basename(f)} {int(d)}s chars={c} c/s={ratio:.1f}{flag}")
print(f"ИТОГО: {total_d/3600:.1f} ч аудио, {total_c} знаков")
