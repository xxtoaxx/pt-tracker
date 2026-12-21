"""空売り残高報告(JPX公開, 直近約1か月分のみ掲載)を日次で蓄積。将来の銘柄別需給検証用。"""
import requests, re, time
from pathlib import Path
O=Path(__file__).resolve().parents[1]/"data/jpx/short"; O.mkdir(parents=True,exist_ok=True)
h=requests.get("https://www.jpx.co.jp/markets/public/short-selling/index.html",timeout=60).text
for l in re.findall(r'href="([^"]*_Short_Positions\.xls[x]?)"',h):
    f=O/l.split("/")[-1]
    if f.exists(): continue
    f.write_bytes(requests.get("https://www.jpx.co.jp"+l,timeout=60).content); time.sleep(1)
print(len(list(O.glob("*"))),"files")
