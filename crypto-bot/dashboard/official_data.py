"""公式データ（運用会社の公表値）から、業種ETFの分配金込み日次指数を作る。

日本: 野村アセット（NEXT FUNDS）の基準価額履歴 CSV
      「1口当たり基準価額（分配金再投資）」列をそのまま使う。
米国: State Street（SPDR）の NAV 履歴 xlsx ＋ 分配金履歴 xlsx
      NAV は分配落ち・分割未調整なので、ここで分配金再投資と株式分割を調整する。

キャッシュ: data/official/（1日以内なら再取得しない）
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).resolve().parent.parent / "data" / "official"
NOMURA = "https://www.nomura-am.co.jp/fund/etf/history/ETF_{code}.csv"
NOMURA_REF = "https://nextfunds.jp/lineup/{code}/"
SSGA_NAV = "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-{t}.xlsx"
SSGA_DIST = "https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx"


def _get(url: str, name: str, max_age: float = 86400, referer: str | None = None) -> bytes:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if path.exists() and time.time() - path.stat().st_mtime < max_age:
        return path.read_bytes()
    headers = {"Referer": referer} if referer else {}
    for wait in (0, 10, 30):  # サイト側のエラーページが返ることがあるので、間隔をあけて最大3回
        time.sleep(wait)
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        if not r.content[:15].lower().startswith(b"<!doctype html"):
            path.write_bytes(r.content)
            time.sleep(2)
            return r.content
    raise RuntimeError(f"{url}: データではなくHTMLが返りました")


# ---------------------------------------------------------------- 日本
def nomura_tr(code: str) -> pd.Series:
    """NEXT FUNDS の分配金再投資基準価額（日次）。code は '1617' など。"""
    raw = _get(NOMURA.format(code=code), f"ETF_{code}.csv", referer=NOMURA_REF.format(code=code))
    text = raw.decode("cp932", errors="replace")
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith('"基準日"'))
    # 日本語の見出し行の次に英語の見出し行がある
    df = pd.read_csv(io.StringIO("\n".join([lines[hdr]] + lines[hdr + 2:])))
    col = "1口当たり基準価額（分配金再投資）"
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").values,
                  index=pd.to_datetime(df["基準日"].astype(str), format="%Y%m%d", errors="coerce"), name=code)
    return s[s.index.notna()].dropna().sort_index()


# ---------------------------------------------------------------- 米国
def _ssga_nav(t: str) -> pd.Series:
    raw = _get(SSGA_NAV.format(t=t.lower()), f"navhist-{t.lower()}.xlsx")
    x = pd.read_excel(io.BytesIO(raw), header=None)
    hdr = x.index[x[0].astype(str).str.strip() == "Date"][0]
    x = x.iloc[hdr + 1:, :2]
    d = pd.to_datetime(x[0], format="%d-%b-%Y", errors="coerce")
    v = pd.to_numeric(x[1], errors="coerce")
    s = pd.Series(v.values, index=d).dropna()
    return s[s.index.notna()].sort_index()


_dist_cache: pd.DataFrame | None = None


def _ssga_dist() -> pd.DataFrame:
    global _dist_cache
    if _dist_cache is None:
        raw = _get(SSGA_DIST, "spdr-distributions.xlsx")
        d = pd.read_excel(io.BytesIO(raw))
        d.columns = [str(c).strip().upper() for c in d.columns]
        amt = sum(pd.to_numeric(d[c], errors="coerce").fillna(0)
                  for c in d.columns if "($)" in c)
        _dist_cache = pd.DataFrame({
            "ticker": d["TICKER"].astype(str).str.strip(),
            "ex": pd.to_datetime(d["EX-DATE"], format="%m/%d/%Y", errors="coerce"),
            "amt": amt,
        }).dropna(subset=["ex"])
    return _dist_cache


def total_return(nav: pd.Series, div: pd.Series) -> pd.Series:
    """分配落ちNAV＋分配金（権利落ち日）→ 分配金再投資の指数。株式分割も補正。

    日次の比率 r_t = (NAV_t + D_t) / NAV_{t-1}。1日で約1/n（n=2,3,4..）になった日は分割とみなす。
    """
    nav = nav.astype(float)
    d = div.groupby(level=0).sum().reindex(nav.index, fill_value=0.0)
    r = (nav + d) / nav.shift(1)
    for t in r.index[(r < 0.6) | (r > 1.8)]:
        x = r.loc[t]
        n = round(1 / x) if x < 1 else 1 / round(x)
        if n and abs(x * n - 1) < 0.15:
            r.loc[t] = x * n
    return r.fillna(1.0).cumprod() * nav.iloc[0]


def ssga_tr(t: str) -> pd.Series:
    nav = _ssga_nav(t)
    dist = _ssga_dist()
    dv = dist[dist["ticker"] == t.upper()].set_index("ex")["amt"]
    dv = dv[dv.index.isin(nav.index) | (dv.index > nav.index[0])]
    # 権利落ち日が休場日でNAVがない場合は次の営業日に寄せる
    pos = nav.index.searchsorted(dv.index)
    ok = pos < len(nav)
    dv = pd.Series(dv.values[ok], index=nav.index[pos[ok]])
    s = total_return(nav, dv)
    s.name = t.upper()
    return s


def load(region: str, tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """(日次の分配金込み指数, 取得できなかったティッカー)。1本の失敗で全体を止めない。"""
    cols, failed = {}, []
    for t in tickers:
        try:
            cols[t] = nomura_tr(t.split(".")[0]) if region == "jp" else ssga_tr(t)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {t}: {e}")
            failed.append(t)
    return pd.DataFrame(cols).sort_index(), failed
