"""lab.html を生成: python -m lab.site.build_lab <出力パス>"""
import csv, json, sys, html, datetime
from pathlib import Path
import pandas as pd
from lab.site.registry import ADOPTED, FAILED, LESSONS

LAB = Path(__file__).resolve().parent.parent
JQ = LAB.parent / "data" / "jq"


def trials():
    n = 0
    for i, r in enumerate(csv.reader(open(LAB / "extra_trials.csv"))):
        if i and r and r[0] == "claude":
            n += int(r[1])
    n += sum(1 for r in csv.DictReader(open(LAB / "trials.csv")))
    return n


def chart():
    x = pd.read_csv(JQ / "13060.csv", parse_dates=["Date"]).set_index("Date")
    o, c = x.AdjO, x.AdjC
    on = (o / c.shift(1) - 1).fillna(0)
    idr = c / o - 1
    s = pd.DataFrame({"n": (1 + on).cumprod(), "d": (1 + idr).cumprod(), "b": c / c.iloc[0] * (o.iloc[0] / c.iloc[0]) ** 0})
    s["b"] = c / o.iloc[0]
    s = s / s.iloc[0] * 100
    w = s.resample("W-FRI").last().dropna()
    return [[d.strftime("%Y-%m-%d"), round(r.n, 1), round(r.d, 1), round(r.b, 1)] for d, r in w.iterrows()]


E = html.escape
N = trials()
CH = chart()
today = datetime.date.today().isoformat()
cats = sorted({f[0] for f in FAILED}, key=[f[0] for f in FAILED].index)


def adopted_card(a):
    badge = {"adopt": ("採用", "b-adopt"), "insurance": ("保険として採用", "b-ins")}[a["status"]]
    st = "".join(f'<div class="kpi"><span class="kl">{E(k)}</span><b>{E(v)}</b><span class="kc">{E(c)}</span></div>' for k, v, c in a["stats"])
    return f'''<article class="card ad {a["status"]}">
<div class="badge {badge[1]}">{badge[0]}</div>
<h3>{E(a["title"])}</h3>
<p class="rule">{E(a["rule"])}</p>
<div class="kpis">{st}</div>
<p class="why">{E(a["why"])}</p>
<p class="cav">⚠ {E(a["caveat"])}</p>
</article>'''


fails = "".join(f'<li data-cat="{E(c)}"><span class="chip">{E(c)}</span><div class="ft"><b>{E(t)}</b><span class="fk">{E(k)}</span><span class="fw">{E(w)}</span></div></li>' for c, t, k, w in FAILED)
filt = '<button class="on" data-f="all">すべて</button>' + "".join(f'<button data-f="{E(c)}">{E(c)}</button>' for c in cats)
lessons = "".join(f'<li><b>{E(t)}</b><span>{E(d)}</span></li>' for t, d in LESSONS)
rows = "".join(f"<tr><td>{d}</td><td>{n}</td><td>{i}</td><td>{b}</td></tr>" for d, n, i, b in CH[::4] + [CH[-1]])

page = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="robots" content="noindex,nofollow,noarchive">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>検証ラボ — 売買手法の検証記録</title>
<style>
:root{{--bg:#0b0f19;--bg2:#0f1420;--card:#131a29;--line:#232c40;--ink:#eef2fa;--mute:#93a0b8;--dim:#5f6b82;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#2fd49a;--warn:#f2b441;--bad:#ff6b6b;color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:radial-gradient(1200px 600px at 80% -10%,#1b2a4a 0%,transparent 60%),radial-gradient(900px 500px at -10% 10%,#14302b 0%,transparent 55%),var(--bg);color:var(--ink);
font:15px/1.65 "Hiragino Sans","Noto Sans JP",system-ui,sans-serif;padding:max(16px,env(safe-area-inset-top)) max(16px,env(safe-area-inset-right)) 48px max(16px,env(safe-area-inset-left))}}
.wrap{{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:22px}}
.eyebrow{{font:600 .72rem/1 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.18em;color:var(--s3);text-transform:uppercase}}
h1{{font-size:2rem;line-height:1.15;margin:.35em 0 .2em;letter-spacing:-.01em}}
h1 span{{background:linear-gradient(90deg,#7cc4ff,#2fd49a);-webkit-background-clip:text;background-clip:text;color:transparent}}
.lead{{color:var(--mute);margin:0}}
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.tile{{background:linear-gradient(180deg,#151d2e,#111827);border:1px solid var(--line);border-radius:16px;padding:12px 10px}}
.tile b{{display:block;font:700 1.7rem/1.1 ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}}
.tile span{{font-size:.72rem;color:var(--mute)}}
.tile.g b{{color:var(--good)}} .tile.r b{{color:var(--bad)}}
h2{{font-size:1.15rem;margin:8px 0 0;display:flex;align-items:center;gap:10px}}
h2::before{{content:"";width:4px;height:1.1em;border-radius:2px;background:linear-gradient(180deg,var(--s1),var(--s3))}}
.sec-sub{{color:var(--mute);font-size:.85rem;margin:-14px 0 0}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:18px}}
.ad{{position:relative;overflow:hidden}}
.ad::after{{content:"";position:absolute;inset:0 0 auto 0;height:3px;background:linear-gradient(90deg,var(--good),transparent)}}
.ad.insurance::after{{background:linear-gradient(90deg,var(--warn),transparent)}}
.badge{{display:inline-block;font-size:.72rem;font-weight:700;border-radius:999px;padding:2px 10px}}
.b-adopt{{background:rgba(47,212,154,.14);color:var(--good)}} .b-ins{{background:rgba(242,180,65,.14);color:var(--warn)}}
.ad h3{{margin:8px 0 4px;font-size:1.2rem}}
.rule{{margin:0 0 12px;color:var(--ink)}}
.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}
.kpi{{background:var(--bg2);border:1px solid var(--line);border-radius:12px;padding:8px 10px;display:flex;flex-direction:column}}
.kl,.kc{{font-size:.7rem;color:var(--mute)}} .kpi b{{font:700 1.25rem/1.25 ui-monospace,SFMono-Regular,Menlo,monospace}}
.why{{margin:12px 0 4px;font-size:.9rem}} .cav{{margin:0;font-size:.82rem;color:var(--mute)}}
.chart-card .legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem;color:var(--mute);margin-bottom:6px}}
.legend i{{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}}
svg text{{fill:var(--mute);font:11px ui-monospace,SFMono-Regular,Menlo,monospace}}
.tip{{position:absolute;pointer-events:none;background:#0b0f19ee;border:1px solid var(--line);border-radius:10px;padding:6px 10px;font-size:.78rem;white-space:nowrap;opacity:0;transition:opacity .12s}}
.tip b{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}}
details{{margin-top:10px;font-size:.8rem;color:var(--mute)}} summary{{cursor:pointer}}
table{{width:100%;border-collapse:collapse;margin-top:6px;font-variant-numeric:tabular-nums}} td,th{{padding:3px 6px;border-bottom:1px solid var(--line);text-align:right}} td:first-child,th:first-child{{text-align:left}}
.filters{{display:flex;gap:6px;flex-wrap:wrap}}
.filters button{{background:var(--bg2);color:var(--mute);border:1px solid var(--line);border-radius:999px;padding:5px 12px;font:inherit;font-size:.8rem;cursor:pointer}}
.filters button.on{{background:var(--ink);color:var(--bg);border-color:var(--ink)}}
.fails{{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:8px}}
.fails li{{display:flex;gap:10px;align-items:flex-start;background:var(--card);border:1px solid var(--line);border-left:3px solid var(--bad);border-radius:12px;padding:10px 12px}}
.chip{{flex:none;font-size:.68rem;font-weight:700;color:var(--mute);border:1px solid var(--line);border-radius:6px;padding:1px 6px;margin-top:2px}}
.ft{{display:flex;flex-direction:column}} .ft b{{font-size:.92rem}} .fk{{font:600 .8rem ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--bad)}} .fw{{font-size:.8rem;color:var(--mute)}}
.lessons{{list-style:none;padding:0;margin:0;display:grid;gap:10px;counter-reset:l}}
.lessons li{{counter-increment:l;display:grid;grid-template-columns:auto 1fr;gap:2px 12px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px}}
.lessons li::before{{content:counter(l,decimal-leading-zero);grid-row:span 2;font:700 1.3rem ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--s1)}}
.lessons span{{font-size:.85rem;color:var(--mute)}}
.method{{font-size:.82rem;color:var(--mute)}} .method b{{color:var(--ink)}}
footer{{font-size:.75rem;color:var(--dim);text-align:center}}
@media (max-width:520px){{.tiles{{grid-template-columns:repeat(2,1fr)}} .kpis{{grid-template-columns:1fr}} h1{{font-size:1.6rem}}}}
</style></head><body><div class="wrap">
<header>
<div class="eyebrow">Strategy Lab · 検証記録</div>
<h1>勝てる手法は<span>どれだけ残ったか</span></h1>
<p class="lead">実データ・現実的なコスト・未使用データでの1回限りの最終検証。全部記録する。</p>
</header>
<section class="tiles">
<div class="tile"><b>{N}</b><span>試行した手法</span></div>
<div class="tile g"><b>{len(ADOPTED)}</b><span>採用（うち保険{sum(a["status"]=="insurance" for a in ADOPTED)}）</span></div>
<div class="tile r"><b>{len(FAILED)}</b><span>不合格の系統</span></div>
<div class="tile"><b>3.4</b><span>合格に必要な t 値</span></div>
</section>

<h2>採用</h2>
{"".join(adopted_card(a) for a in ADOPTED)}

<h2>なぜ夜なのか</h2>
<p class="sec-sub">TOPIX ETF 1306 を「夜だけ」「日中だけ」「ずっと」持った場合（開始=100、J-Quants 公式データ）</p>
<div class="card chart-card" style="position:relative">
<div class="legend"><span><i style="background:var(--s1)"></i>夜だけ（引け→翌寄り）</span><span><i style="background:var(--s3)"></i>ずっと持つ</span><span><i style="background:var(--s2)"></i>日中だけ（寄り→引け）</span></div>
<svg id="ch" width="100%" role="img" aria-label="TOPIX 夜間・日中・保有の累積リターン"></svg>
<div class="tip" id="tip"></div>
<details><summary>数値の表を見る</summary><table><tr><th>週</th><th>夜だけ</th><th>日中だけ</th><th>ずっと</th></tr>{rows}</table></details>
</div>

<h2>不合格</h2>
<div class="filters" id="flt">{filt}</div>
<ul class="fails" id="fails">{fails}</ul>

<h2>わかったこと</h2>
<ol class="lessons">{lessons}</ol>

<h2>関連ページ</h2>
<div class="card method"><p><a style="color:#7cc4ff" href="kairi_bt.html"><b>乖離リバウンドの過去の成績 →</b></a> 2年で +49%（TOPIX +55%）、勝率73%。暴落の後に稼ぐ型。</p></div>

<h2>検証ルール</h2>
<div class="card method">
<p><b>開発期間</b> 〜2025年12月。<b>最終検証</b> 2026年データで1回だけ（結果を見てからのやり直し禁止）。</p>
<p><b>コスト</b> 手数料・スプレッドを実勢で控除。指値・ストップ高など<b>約定できない価格は使わない</b>。</p>
<p><b>多重検定</b> 試すほど偶然の当たりが増えるので、試行数に応じて合格ラインを引き上げ（Bonferroni）。</p>
<p><b>データ</b> J-Quants（JPX公式）、Tiingo、Kenneth French Data Library、histdata.com、bitbank。</p>
</div>
<footer>更新 {today} · 生成: pt-tracker/crypto-bot/lab/site · 投資判断は自己責任で</footer>
</div>
<script>
const D={json.dumps(CH)};
const svg=document.getElementById("ch"),tip=document.getElementById("tip"),W=Math.max(300,svg.clientWidth||700),H=W<520?240:300,L=38,R=W<520?78:90,T=12,B=26;svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("height",H);
const ys=D.flatMap(r=>r.slice(1)),y0=Math.floor(Math.min(...ys)/10)*10,y1=Math.ceil(Math.max(...ys)/10)*10;
const X=i=>L+i*(W-L-R)/(D.length-1),Y=v=>T+(y1-v)*(H-T-B)/(y1-y0);
const NS="http://www.w3.org/2000/svg",el=(t,a)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e}};
for(let v=y0;v<=y1;v+=(y1-y0>80?20:10)){{svg.append(el("line",{{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:"#232c40","stroke-width":1}}));const t=el("text",{{x:L-6,y:Y(v)+4,"text-anchor":"end"}});t.textContent=v;svg.append(t)}}
[0,Math.floor(D.length/2),D.length-1].forEach(i=>{{const t=el("text",{{x:X(i),y:H-6,"text-anchor":i?(i==D.length-1?"end":"middle"):"start"}});t.textContent=D[i][0].slice(0,7);svg.append(t)}});
const S=[[1,"var(--s1)","夜だけ"],[3,"var(--s3)","ずっと"],[2,"var(--s2)","日中だけ"]];
S.forEach(([k,c,n])=>{{svg.append(el("path",{{d:D.map((r,i)=>(i?"L":"M")+X(i).toFixed(1)+" "+Y(r[k]).toFixed(1)).join(""),fill:"none",stroke:c,"stroke-width":2,"stroke-linejoin":"round"}}));
const last=D[D.length-1][k],t=el("text",{{x:W-R+8,y:Y(last)+4}});t.textContent=n+" "+Math.round(last);t.style.fill=c;t.style.fontWeight=700;svg.append(t)}});
const vl=el("line",{{y1:T,y2:H-B,stroke:"#93a0b8","stroke-width":1,opacity:0}});svg.append(vl);
const dots=S.map(([k,c])=>{{const d=el("circle",{{r:4.5,fill:c,stroke:"#131a29","stroke-width":2,opacity:0}});svg.append(d);return d}});
const ov=el("rect",{{x:L,y:T,width:W-L-R,height:H-T-B,fill:"transparent"}});svg.append(ov);
function mv(e){{const b=svg.getBoundingClientRect(),px=(e.touches?e.touches[0].clientX:e.clientX)-b.left,sx=px*W/b.width;
const i=Math.max(0,Math.min(D.length-1,Math.round((sx-L)/((W-L-R)/(D.length-1))))),r=D[i];vl.setAttribute("x1",X(i));vl.setAttribute("x2",X(i));vl.setAttribute("opacity",.5);
S.forEach(([k],j)=>{{dots[j].setAttribute("cx",X(i));dots[j].setAttribute("cy",Y(r[k]));dots[j].setAttribute("opacity",1)}});
tip.innerHTML=r[0]+"<br>"+S.map(([k,c,n])=>`<span style="color:${{c}}">●</span> ${{n}} <b>${{r[k]}}</b>`).join("<br>");tip.style.opacity=1;
const tx=X(i)*b.width/W;tip.style.left=(tx>b.width/2?tx-tip.offsetWidth-10:tx+12)+"px";tip.style.top="64px"}}
function out(){{tip.style.opacity=0;vl.setAttribute("opacity",0);dots.forEach(d=>d.setAttribute("opacity",0))}}
ov.addEventListener("mousemove",mv);ov.addEventListener("touchmove",mv,{{passive:true}});ov.addEventListener("touchstart",mv,{{passive:true}});ov.addEventListener("mouseleave",out);ov.addEventListener("touchend",out);
document.getElementById("flt").addEventListener("click",e=>{{const f=e.target.dataset.f;if(!f)return;
document.querySelectorAll("#flt button").forEach(b=>b.classList.toggle("on",b===e.target));
document.querySelectorAll("#fails li").forEach(li=>li.style.display=(f==="all"||li.dataset.cat===f)?"":"none")}});
</script></body></html>'''
out = Path(sys.argv[1] if len(sys.argv) > 1 else LAB / "site" / "lab.html")
out.write_text(page, encoding="utf-8")
print(out, len(page), "bytes; trials", N)
