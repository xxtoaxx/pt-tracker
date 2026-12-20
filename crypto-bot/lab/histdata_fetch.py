"""histdata.com の公開ダウンロードフォームで ASCII 1分足を取得（年単位、当年は月単位）。
時刻は EST 固定（UTC-5, 夏時間なし）。python -m lab.histdata_fetch USDJPY 2012 2026"""
import re, sys, time, zipfile, io
from pathlib import Path
import requests
OUT = Path(__file__).resolve().parent.parent / "data" / "histdata"
OUT.mkdir(parents=True, exist_ok=True)
pair, y0, y1 = sys.argv[1].upper(), int(sys.argv[2]), int(sys.argv[3])
s = requests.Session()
def get(path_part, date, datemonth):
    f = OUT / f"{pair}_{datemonth}.csv"
    if f.exists():
        return
    url = f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair.lower()}/{path_part}"
    page = s.get(url, timeout=60).text
    tk = re.search(r'name="tk" id="tk" value="([0-9a-f]+)"', page)
    if not tk:
        print(pair, datemonth, "no form"); return
    r = s.post("https://www.histdata.com/get.php", data={"tk": tk.group(1), "date": date, "datemonth": datemonth,
               "platform": "ASCII", "timeframe": "M1", "fxpair": pair}, headers={"Referer": url}, timeout=120)
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        print(pair, datemonth, "not zip", r.status_code, r.content[:80]); return
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    f.write_bytes(z.read(name))
    print(pair, datemonth, "ok", f.stat().st_size, flush=True)
    time.sleep(3)
for y in range(y0, y1 + 1):
    if y < 2026:
        get(str(y), str(y), str(y))
    else:
        for m in range(1, 13):
            get(f"{y}/{m}", str(y), f"{y}{m:02d}")
