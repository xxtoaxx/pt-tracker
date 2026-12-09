"""「市場の温度ダッシュボード」用：過去1年で強い業種ランキングのカード（日本・米国）。

ルール（業種モメンタム 12-1）:
  確定した月末の終値で「12か月前 → 1か月前」の上昇率を出し、上位3業種を「強い業種」とする。
  直近1か月を除くのは、短期の行き過ぎ（反転しやすい）を避けるため。

使い方:
  pip install pandas requests openpyxl
  python -m dashboard.sector_card --index path/to/index.html          # 2枚を挿入（何度実行しても1枚ずつ）
  python -m dashboard.sector_card --index index.html --out new.html  # 別ファイルに出力
  python -m dashboard.sector_card --print                             # ランキングだけ表示

挿入位置: 既存の「💸 …どの業種に向かってる？」カード（data-card='1' 日本 / '2' 米国）の直後。
カードは <!--secmom-jp--> … <!--/secmom-jp--> で囲むので、次回は置き換えになる。
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import re
from dataclasses import dataclass

import pandas as pd

# 名前とグループ記号（g1 攻め / g2 守り / g3 金利 / g4 ハイテク）は既存の業種カードに合わせる
JP = {
    "1617.T": ("食品", "g2"), "1618.T": ("エネ資源", "g1"), "1619.T": ("建設資材", "g1"),
    "1620.T": ("素材化学", "g1"), "1621.T": ("医薬品", "g2"), "1622.T": ("自動車", "g1"),
    "1623.T": ("鉄鋼非鉄", "g1"), "1624.T": ("機械", "g1"), "1625.T": ("電機精密", "g4"),
    "1626.T": ("情報通信", "g4"), "1627.T": ("電力ガス", "g2"), "1628.T": ("運輸", "g1"),
    "1629.T": ("商社", "g1"), "1630.T": ("小売", "g2"), "1631.T": ("銀行", "g3"),
    "1632.T": ("金融他", "g3"), "1633.T": ("不動産", "g3"),
}
US = {
    "XLK": ("情報技術", "g4"), "XLC": ("通信", "g4"), "XLY": ("消費財", "g1"),
    "XLI": ("資本財", "g1"), "XLE": ("エネルギー", "g1"), "XLB": ("素材", "g1"),
    "XLP": ("必需品", "g2"), "XLV": ("ヘルスケア", "g2"), "XLU": ("公益", "g2"),
    "XLF": ("金融", "g3"), "XLRE": ("不動産", "g3"),
}
GM = {"g1": "▲", "g2": "■", "g3": "◆", "g4": "●"}


@dataclass
class Region:
    key: str          # "jp" / "us"
    sectors: dict
    bench: str
    bench_name: str
    card_no: str      # 直後に挿入する既存カードの data-card
    title: str
    source: str
    bt: str = ""


REGIONS = {
    "jp": Region("jp", JP, "1306.T", "TOPIX", "1",
                 "日本株、過去1年で強い業種は？",
                 "NEXT FUNDS TOPIX-17業種ETF（1617〜1633）と TOPIX ETF（1306）の「分配金再投資 基準価額」の月末値。出典: 野村アセットマネジメント（公式）。",
                 "<b>日本での過去の成績</b> 同じルールを NEXT FUNDS 17業種で試算（2009/4〜2026/11、売買コスト込み、公式データ）: "
                 "上位3業種 年率+7.8%（最大下落 −36%）、TOPIX 年率+11.9%（−24%）。"
                 "<b>日本ではこのルールは指数に負けてきました</b>（日本株は勢いが続きにくいことが知られています）。"
                 "ランキングは「いま強い業種を知る」目安として見てください。"),
    "us": Region("us", US, "SPY", "S&amp;P500", "2",
                 "米国株、過去1年で強い業種は？",
                 "Select Sector SPDR 11業種ETF と SPY の基準価額（NAV）に分配金を再投資して計算した月末値。出典: State Street Global Advisors（公式）。",
                 "<b>米国での過去の成績</b> SPDR業種ETFで試算（2005〜2026/11、売買コスト込み、公式データ）: "
                 "上位3業種 年率+10.5%（最大下落 −43%）、S&amp;P500 年率+10.5%（−51%）。2015年以降は +12.6% 対 +13.1%。"
                 "ETFの範囲では指数とほぼ互角で、下げはやや浅め。もっと細かい米国49業種・1928年〜の研究データでは"
                 "年率約15.6%（市場全体 約9.6%、Ken French Data Library）。"),
}


# ---------------------------------------------------------------- 計算
def month_end(px: pd.DataFrame, today: dt.date | None = None) -> pd.DataFrame:
    """日足 → 確定した月末だけ。実行日の月（途中経過）は除く。"""
    today = pd.Timestamp(today or dt.date.today())
    pm = px.resample("ME").last()
    return pm[pm.index.to_period("M") < today.to_period("M")]


def rank(pm: pd.DataFrame, reg: Region, top: int = 3) -> tuple[pd.Timestamp, pd.DataFrame, float]:
    if len(pm) < 13:
        raise ValueError("月末データが13か月分ありません")
    last = pm.iloc[-1]
    m121 = pm.iloc[-2] / pm.iloc[-13] - 1
    r12 = last / pm.iloc[-13] - 1
    r1 = last / pm.iloc[-2] - 1
    syms = [s for s in reg.sectors if s in pm.columns and pd.notna(m121.get(s))]
    df = pd.DataFrame({"m121": m121[syms], "r12": r12[syms], "r1": r1[syms]})
    df = df.sort_values("m121", ascending=False)
    df["name"] = [reg.sectors[s][0] for s in df.index]
    df["g"] = [reg.sectors[s][1] for s in df.index]
    df["rank"] = range(1, len(df) + 1)
    df["top"] = df["rank"] <= top
    return pm.index[-1], df, float(m121[reg.bench])


# ---------------------------------------------------------------- HTML
def pct(x: float) -> str:
    v = round(x * 100, 1)
    return f"{v + 0.0:+.1f}%" if v else "±0.0%"


def gm(g: str) -> str:
    return f"<span class='gm {g}' aria-hidden='true'>{GM[g]}</span>"


def render(reg: Region, asof: pd.Timestamp, df: pd.DataFrame, bench_m: float,
           today: dt.date | None = None, missing: list[str] | None = None) -> str:
    today = today or dt.date.today()
    top = df[df["top"]]
    medals = ["🥇", "🥈", "🥉"]
    names = "、".join(top["name"])
    beat = int((df["m121"] > bench_m).sum())
    nxt = (asof + pd.offsets.MonthEnd(1)).month
    spread = float(top["m121"].mean() - bench_m)
    if spread >= 0.10:
        badge = f"<span class='badge up'>{reg.bench_name}より {spread * 100:+.0f}pt</span>"
    elif spread >= 0:
        badge = f"<span class='badge mid'>{reg.bench_name}より {spread * 100:+.0f}pt</span>"
    else:
        badge = f"<span class='badge low'>{reg.bench_name}より {spread * 100:+.0f}pt</span>"

    say = (f"{asof.year}年{asof.month}月末で、1年前から1か月前までの上がり方が大きい業種は "
           f"<b>{names}</b>。<br>{reg.bench_name}（{pct(bench_m)}）より強いのは "
           f"{len(df)}業種中 <b>{beat}業種</b>。次の入れ替えは {nxt}月末。")
    if missing:
        say += "<br>※ 公式データを取得できず除外: " + "、".join(reg.sectors[t][0] for t in missing if t in reg.sectors)
    if (top["r1"] < -0.05).any():
        weak = "、".join(top[top["r1"] < -0.05]["name"])
        say += f"<br>⚠️ {weak} は直近1か月で大きく下げています（勢いの衰えに注意）。"

    rows = ["<tr><td class='sub'>順位・業種</td><td class='sub num'>1年前→<br>1か月前</td>"
            "<td class='sub num'>直近<br>1年</td><td class='sub num'>直近<br>1か月</td></tr>"]
    for _, r in df.iterrows():
        tag = (f"<br><span class='badge up'>{medals[r['rank'] - 1]} 上位</span>" if r["top"]
               else "<br><span class='badge low'>下位</span>" if r["rank"] > len(df) - 3 else "")
        nm = f"{r['rank']}. {gm(r['g'])}{html.escape(r['name'])}{tag}"
        rows.append(f"<tr><td class='nm'>{nm}</td><td class='num'><b>{pct(r['m121'])}</b></td>"
                    f"<td class='num'>{pct(r['r12'])}</td><td class='num'>{pct(r['r1'])}</td></tr>")
    rows.append(f"<tr><td class='nm'>（くらべる: {reg.bench_name}）</td>"
                f"<td class='num'>{pct(bench_m)}</td><td class='num'></td><td class='num'></td></tr>")

    how = ("<p class='say'>📘 <b>どうやって選ぶ？</b> 毎月末に、各業種の"
           "「<b>1年前から1か月前まで</b>」の上がり方をくらべて、大きい順に3つ。"
           "上がっている業種は、その後もしばらく上がりやすい（＝勢いが続く）という性質を使います。"
           "直近1か月は、短期では逆に動きやすいので外します。</p>")

    more = ("<b>手法のしくみ（業種モメンタム）</b><br>"
            "① 毎月末、各業種の『12か月前の終値 → 1か月前の終値』の上昇率を出す（配当込み）<br>"
            "② 大きい順に並べ、上位3業種を「強い業種」とする<br>"
            "③ 使い方の例: 上位3業種に同じ金額ずつ投資し、翌月末にもう一度並べ直して、"
            "上位から外れた業種を入れ替える<br><br>"
            "<b>なぜ効くと言われる？</b> 業績の良い知らせが株価に少しずつ織り込まれる、"
            "投資家が流行りに遅れて乗る、などで「勢い」が数か月続きやすいため"
            "（Moskowitz &amp; Grinblatt 1999 ほか）。<br><br>"
            + reg.bt + "<br><br>"
            "<b>弱点</b> ・暴落時は一緒に大きく下がる"
            "・相場の流れが急に変わると、強かった業種が一気に崩れる（2009年など）"
            "・入れ替えのたびに売買手数料と税金がかかる"
            "・ニュースを見て1回だけ買うつまみ食いでは、同じ成績は期待できない。"
            "過去の成績は将来を保証しません。<br><br>" + reg.source)

    body = (f"<section class='card wide' id='secmom-{reg.key}'><h3><span class='emo'>🏆</span>{reg.title}</h3>"
            f"<div class='big'><b class='mid'>{'・'.join(top['name'])}</b>{badge}</div>"
            f"<p class='say'>{say}</p>{how}"
            f"<div class='legend'><span>{gm('g1')}攻め</span><span>{gm('g2')}守り</span>"
            f"<span>{gm('g3')}金利</span><span>{gm('g4')}ハイテク</span></div>"
            f"<div class='tw'><table class='fl'>{''.join(rows)}</table></div>"
            f"<details><summary>くわしく</summary><div class='more'>{more}</div></details>"
            f"<div class='asof'>{asof.year}/{asof.month}/{asof.day} 月末のデータ（{today.year}/{today.month}/{today.day} 更新）</div></section>")
    return f"<!--secmom-{reg.key}-->{body}<!--/secmom-{reg.key}-->"


def inject(page: str, reg: Region, card: str) -> str:
    """既存の差し込みがあれば置き換え、なければ業種カードの直後に入れる。"""
    pat = re.compile(rf"<!--secmom-{reg.key}-->.*?<!--/secmom-{reg.key}-->", re.S)
    if pat.search(page):
        return pat.sub(lambda _: card, page, count=1)
    start = page.find(f"data-card='{reg.card_no}'")
    if start < 0:
        raise ValueError(f"data-card='{reg.card_no}' が見つかりません")
    end = page.find("</section>", start)
    if end < 0:
        raise ValueError("カードの終わりが見つかりません")
    end += len("</section>")
    return page[:end] + card + page[end:]


def build(daily: pd.DataFrame, reg: Region, today: dt.date | None = None, top: int = 3) -> str:
    pm = month_end(daily, today)
    asof, df, bm = rank(pm, reg, top)
    return render(reg, asof, df, bm, today)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index")
    ap.add_argument("--out")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    from . import official_data as od
    cards = {}
    for reg in REGIONS.values():
        daily, failed = od.load(reg.key, list(reg.sectors) + [reg.bench])
        if reg.bench in failed:
            raise RuntimeError(f"比較対象 {reg.bench} を取得できませんでした")
        pm = month_end(daily)
        asof, df, bm = rank(pm, reg, a.top)
        if a.print or not a.index:
            print(f"== {reg.key.upper()} {asof.date()}  ({reg.bench_name} {pct(bm)})")
            print(df[["rank", "name", "m121", "r12", "r1"]].to_string())
        cards[reg.key] = render(reg, asof, df, bm, missing=failed)
    if a.index:
        page = open(a.index, encoding="utf-8").read()
        for k, c in cards.items():
            page = inject(page, REGIONS[k], c)
        open(a.out or a.index, "w", encoding="utf-8").write(page)
        print(f"wrote {a.out or a.index}")


if __name__ == "__main__":
    main()
