import requests, time, re
from pathlib import Path
O=Path(__file__).resolve().parents[1]/"data/jpx/inv"
L=open(O/"links.txt").read().split()
# 2026年の新形式 (stock_1_w_*.xlsx) も追加
for u in ["index.html","00-00-archives-00.html"]:
    h=requests.get(f"https://www.jpx.co.jp/markets/statistics-equities/investor-type/{u}",timeout=60).text
    L+=re.findall(r'href="([^"]*stock_1_w_\d+_\d+\.xlsx)"',h)
for l in sorted(set(L)):
    f=O/l.split("/")[-1]
    if f.exists(): continue
    r=requests.get("https://www.jpx.co.jp"+l,timeout=60)
    if r.ok: f.write_bytes(r.content)
    time.sleep(1)
print("done",len(list(O.glob("stock*"))))
