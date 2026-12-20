"""kairi_bt.html（乖離リバウンドの過去検証）を生成: python -m lab.site.build_kairi_bt <出力>"""
import json, sys, html, datetime
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parent.parent.parent / "data" / "jq"
E = html.escape
st = json.load(open(D / "kairi_stats.json"))
eq = pd.read_csv(D / "kairi_equity.csv", parse_dates=["date"]).set_index("date")
tr = pd.read_csv(D / "kairi_trades.csv", parse_dates=["entry", "date"], dtype={"code": str})
names = pd.read_csv(D / "master.csv", dtype={"Code": str}).drop_duplicates("Code", keep="last").set_index("Code").CoName
w = eq.resample("W-FRI").last().dropna()
CH = [[d.strftime("%Y-%m-%d"), round(r.equity / 1e4), round(r.topix / 1e4)] for d, r in w.iterrows()]
yr = eq.resample("YE").last()
prev_s, prev_t, yrows = 1e7, 1e7, ""
for d, r in yr.iterrows():
    a, b = (r.equity / prev_s - 1) * 100, (r.topix / prev_t - 1) * 100
    lab = f"{d.year}" + ("（9月〜）" if d.year == 2024 else "（〜9月）" if d.year == 2026 else "")
    yrows += f'<tr><td>{lab}</td><td class="{"up" if a>=0 else "down"}">{a:+.1f}%</td><td>{b:+.1f}%</td></tr>'
    prev_s, prev_t = r.equity, r.topix
tr["m"] = tr.entry.dt.to_period("M").astype(str)
mon = tr.groupby("m").ret.agg(["size", "mean"]).reset_index()
MB = [[m, int(n), round(v * 100, 1)] for m, n, v in mon.itertuples(index=False)]
why = tr.why.value_counts()
SHORT = {"半分後 建値割れ": "建値割れ", "半分から5日": "半分後5日", "25日線超え": "25日線超え", "20日目": "20日目", "乖離−50%": "−50%"}
recent = tr.sort_values("date", ascending=False).head(25)
trows = "".join(f'<tr><td>{r.entry:%y/%m/%d}</td><td>{E(str(names.get(r.code, r.code)).replace("　","")[:8])}<small>{r.code[:4]}</small></td><td>{int(r.days)}日</td><td class="{"up" if r.ret>=0 else "down"}">{r.ret*100:+.1f}%</td><td><small>{E(SHORT.get(str(r.why), str(r.why)))}</small></td></tr>' for r in recent.itertuples())
wrows = "".join(f'<div class="kv"><span>{E(k)}</span><b>{v}回</b></div>' for k, v in why.items())
today = datetime.date.today().isoformat()
page = f'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="robots" content="noindex,nofollow,noarchive">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>乖離リバウンド 過去の成績</title>
<style>
:root{{--bg:#fff4ee;--card:#fff;--ink:#4a2f2a;--mute:#8a6a62;--line:#f1d6cc;--pink:#e2456f;--pinkpale:#ffe1ea;--mint:#12866b;--mintpale:#dcf5ee;--butter:#ffd166;--up:#c2334f;--down:#2a6fb0;--grid:#f4e3dc;--s1:#e2456f;--s2:#257de0;color-scheme:light}}
@media (prefers-color-scheme:dark){{:root{{--bg:#241817;--card:#2f201e;--ink:#ffeae3;--mute:#cfa99f;--line:#4a3330;--pink:#ff7aa0;--pinkpale:#4a2630;--mint:#4fd6b2;--mintpale:#1d3a33;--up:#ff7a95;--down:#7ab8e0;--grid:#3a2a27;--s1:#e24d8b;--s2:#338ced;color-scheme:dark}}}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Hiragino Maru Gothic ProN","Hiragino Sans",system-ui,sans-serif;padding:max(14px,env(safe-area-inset-top)) max(14px,env(safe-area-inset-right)) 40px max(14px,env(safe-area-inset-left))}}
.wrap{{max-width:680px;margin:0 auto;display:flex;flex-direction:column;gap:14px}}
header h1{{font-size:1.45rem;margin:0;line-height:1.25}} header .sub{{font-size:.8rem;color:var(--mute)}} header a{{color:var(--mute);font-size:.85rem;text-decoration:none}}
.note{{background:var(--butter);color:#4a2f2a;border-radius:14px;padding:8px 12px;font-size:.85rem;font-weight:700}}
.tiles{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}}
.tile{{background:var(--card);border:2px solid var(--line);border-radius:16px;padding:8px 4px;text-align:center}}
.tile b{{display:block;font-size:1.4rem;line-height:1.15}} .tile span{{font-size:.7rem;color:var(--mute)}} .tile small{{display:block;font-size:.66rem;color:var(--mute)}}
.tile.hot{{border-color:var(--pink)}} .tile.hot b{{color:var(--pink)}}
h2{{font-size:1.1rem;margin:10px 0 0}}
.card{{background:var(--card);border:2px solid var(--line);border-radius:20px;padding:14px;position:relative}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:.8rem;color:var(--mute)}} .legend i{{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}}
svg text{{fill:var(--mute);font-size:11px}}
.tip{{position:absolute;pointer-events:none;background:var(--card);border:2px solid var(--line);border-radius:12px;padding:6px 10px;font-size:.78rem;white-space:nowrap;opacity:0;transition:opacity .12s;box-shadow:0 4px 14px #0002}}
.kv{{display:flex;justify-content:space-between;border-top:1.5px dashed var(--line);padding:4px 0;font-size:.9rem}} .kv span{{color:var(--mute)}}
table{{width:100%;border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}} td,th{{padding:5px 4px;border-bottom:1.5px dashed var(--line);text-align:right}} th{{color:var(--mute);font-weight:600;font-size:.75rem}} td:first-child,th:first-child,td:nth-child(2){{text-align:left}} td{{white-space:nowrap}} td:nth-child(2){{white-space:normal}} td small{{color:var(--mute);margin-left:6px;font-size:.72rem}}
.up{{color:var(--up);font-weight:700}} .down{{color:var(--down);font-weight:700}}
.verdict{{background:var(--mintpale);border-radius:18px;padding:14px}} .verdict b{{color:var(--mint)}}
ul.c{{margin:0;padding-left:1.2em;font-size:.88rem}} ul.c li{{margin:3px 0}}
details summary{{cursor:pointer;color:var(--mute);font-size:.85rem}}
footer{{font-size:.72rem;color:var(--mute);text-align:center}}
@media (max-width:480px){{.tiles{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
</style></head><body><div class="wrap">
<header><a href="kairi.html">← 監視ボード</a><h1>🐰 乖離リバウンド 過去の成績</h1>
<div class="sub">今のルールのまま {st["start"]}〜{st["end"]} に動かしていたら（資金1,000万円、手数料0）</div></header>
<div class="note">結論：2年間で <b>+{st["ret"]}%</b>（TOPIX は +{st["topix"]}%）。勝率は高いが、資金の約4分の3が待機中で TOPIX には届かず。</div>
<section class="tiles">
<div class="tile hot"><b>+{st["ret"]}%</b><span>2年の成績</span><small>TOPIX +{st["topix"]}%</small></div>
<div class="tile"><b>{st["win"]:.0f}%</b><span>勝率</span><small>{st["n"]}回の取引</small></div>
<div class="tile"><b>{st["avg"]:+.1f}%</b><span>1回の平均</span><small>平均 {st["days"]:.0f}日保有</small></div>
<div class="tile"><b>{st["mdd"]:.0f}%</b><span>最大の下落</span><small>TOPIX {st["topix_mdd"]:.0f}%</small></div>
</section>
<h2>資産の推移</h2>
<div class="card">
<div class="legend"><span><i style="background:var(--s1)"></i>乖離リバウンド</span><span><i style="background:var(--s2)"></i>TOPIX をずっと持つ</span></div>
<svg id="ch" width="100%" role="img" aria-label="資産推移"></svg><div class="tip" id="tip"></div>
<table><tr><th>年</th><th>リバウンド</th><th>TOPIX</th></tr>{yrows}</table>
</div>
<h2>買った月ごとの成績</h2>
<div class="card"><svg id="mb" width="100%" role="img" aria-label="買った月ごとの平均リターン"></svg><div class="tip" id="tip2"></div>
<div class="sub" style="font-size:.75rem;color:var(--mute)">棒＝その月に買った取引の平均リターン、数字＝取引回数。2025年4月（関税ショック）の28回が平均 +19.6% で、成績の大部分を稼いだ。</div></div>
<h2>最後に売った理由（半分売りの後を含む）</h2>
<div class="card">{wrows}<div class="kv"><span>いちばん勝った取引</span><b class="up">+{st["best"]}%</b></div><div class="kv"><span>いちばん負けた取引</span><b class="down">{st["worst"]}%</b></div><div class="kv"><span>平均の使用資金</span><b>{st["exposure"]}%</b></div></div>
<h2>最近の取引 25件</h2>
<div class="card"><table><tr><th>買った日</th><th>銘柄</th><th>保有</th><th>損益</th><th>売り理由</th></tr>{trows}</table></div>
<h2>この結果の読み方</h2>
<div class="verdict"><b>強み</b>：急落の後に買う手法なので、暴落のあとほど稼ぐ（2025年4月、2026年3月）。勝率 {st["win"]:.0f}%。<br>
<b>弱み</b>：急落がない月は資金が遊ぶ。平均で資金の {st["exposure"]:.0f}% しか使っていない。</div>
<ul class="c">
<li>期間は2年だけ（無料データの範囲）。上昇相場の中の結果で、長い下落相場は含まない。</li>
<li>TOPIX500 は時点の構成銘柄（2024年9月・2025年10月時点）で判定。上場廃止銘柄も含む。</li>
<li>寄成で約定できる前提。手数料0、税金は未控除。TOB などの除外ルールは未反映。</li>
<li>米国株での似た手法（25日線乖離の逆張り）は 2008年まで強く、2009年以降は効果が3分の1以下だった（<a href="lab.html">検証ラボ</a>）。</li>
</ul>
<footer>データ：J-Quants（JPX公式）。更新 {today}。過去の検証で、将来の成績を約束しません。投資助言ではありません。</footer>
</div>
<script>
const NS="http://www.w3.org/2000/svg",el=(t,a)=>{{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e}};
const D={json.dumps(CH)},M={json.dumps(MB)};
(function(){{const svg=document.getElementById("ch"),tip=document.getElementById("tip"),W=Math.max(300,svg.clientWidth||640),H=W<520?230:280,L=42,R=W<520?46:60,T=10,B=24;
svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("height",H);
const ys=D.flatMap(r=>[r[1],r[2]]),y0=Math.floor(Math.min(...ys)/100)*100,y1=Math.ceil(Math.max(...ys)/100)*100;
const X=i=>L+i*(W-L-R)/(D.length-1),Y=v=>T+(y1-v)*(H-T-B)/(y1-y0);
for(let v=y0;v<=y1;v+=(y1-y0>800?200:100)){{svg.append(el("line",{{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:"var(--grid)"}}));const t=el("text",{{x:L-6,y:Y(v)+4,"text-anchor":"end"}});t.textContent=v;svg.append(t)}}
[0,Math.floor(D.length/2),D.length-1].forEach(i=>{{const t=el("text",{{x:X(i),y:H-5,"text-anchor":i?(i==D.length-1?"end":"middle"):"start"}});t.textContent=D[i][0].slice(0,7);svg.append(t)}});
const S=[[2,"var(--s2)","TOPIX"],[1,"var(--s1)","リバウンド"]];
S.forEach(([k,c,n])=>{{svg.append(el("path",{{d:D.map((r,i)=>(i?"L":"M")+X(i).toFixed(1)+" "+Y(r[k]).toFixed(1)).join(""),fill:"none",stroke:c,"stroke-width":2,"stroke-linejoin":"round"}}));
const t=el("text",{{x:W-R+6,y:Y(D[D.length-1][k])+(k==1?14:-4)}});t.textContent=D[D.length-1][k].toLocaleString();t.style.fill=c;t.style.fontWeight=700;svg.append(t)}});
const vl=el("line",{{y1:T,y2:H-B,stroke:"var(--mute)",opacity:0}});svg.append(vl);
const dots=S.map(([k,c])=>{{const d=el("circle",{{r:4.5,fill:c,stroke:"var(--card)","stroke-width":2,opacity:0}});svg.append(d);return d}});
const ov=el("rect",{{x:L,y:T,width:W-L-R,height:H-T-B,fill:"transparent"}});svg.append(ov);
function mv(e){{const b=svg.getBoundingClientRect(),sx=((e.touches?e.touches[0].clientX:e.clientX)-b.left)*W/b.width,i=Math.max(0,Math.min(D.length-1,Math.round((sx-L)/((W-L-R)/(D.length-1))))),r=D[i];
vl.setAttribute("x1",X(i));vl.setAttribute("x2",X(i));vl.setAttribute("opacity",.5);S.forEach(([k],j)=>{{dots[j].setAttribute("cx",X(i));dots[j].setAttribute("cy",Y(r[k]));dots[j].setAttribute("opacity",1)}});
tip.innerHTML=r[0]+"<br>"+S.slice().reverse().map(([k,c,n])=>`<span style="color:${{c}}">●</span> ${{n}} <b>${{r[k].toLocaleString()}}万円</b>`).join("<br>");tip.style.opacity=1;
const tx=X(i)*b.width/W;tip.style.left=(tx>b.width/2?tx-tip.offsetWidth:tx+28)+"px";tip.style.top="56px"}}
function out(){{tip.style.opacity=0;vl.setAttribute("opacity",0);dots.forEach(d=>d.setAttribute("opacity",0))}}
["mousemove","touchmove","touchstart"].forEach(ev=>ov.addEventListener(ev,mv,{{passive:true}}));["mouseleave","touchend"].forEach(ev=>ov.addEventListener(ev,out));}})();
(function(){{const svg=document.getElementById("mb"),tip=document.getElementById("tip2"),W=Math.max(300,svg.clientWidth||640),H=200,L=34,R=8,T=14,B=22;
svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("height",H);
const vs=M.map(r=>r[2]),y1=Math.max(20,Math.ceil(Math.max(...vs)/5)*5),y0=Math.min(-10,Math.floor(Math.min(...vs)/5)*5),Y=v=>T+(y1-v)*(H-T-B)/(y1-y0),bw=(W-L-R)/M.length;
[y0,0,y1].forEach(v=>{{svg.append(el("line",{{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:v?"var(--grid)":"var(--mute)"}}));const t=el("text",{{x:L-5,y:Y(v)+4,"text-anchor":"end"}});t.textContent=(v>0?"+":"")+v+"%";svg.append(t)}});
M.forEach((r,i)=>{{const x=L+i*bw+bw*0.18,w=bw*0.64,v=r[2],y=Math.min(Y(v),Y(0)),h=Math.max(1,Math.abs(Y(v)-Y(0)));
const b=el("rect",{{x,y,width:w,height:h,rx:Math.min(4,w/2),fill:v>=0?"var(--pink)":"var(--down)"}});svg.append(b);
if(r[1]>=10){{const t=el("text",{{x:x+w/2,y:v>=0?y-3:y+h+10,"text-anchor":"middle"}});t.textContent=r[1];svg.append(t)}}
const hit=el("rect",{{x:L+i*bw,y:T,width:bw,height:H-T-B,fill:"transparent"}});svg.append(hit);
const show=e=>{{const bb=svg.getBoundingClientRect();tip.innerHTML=`${{r[0]}}<br>${{r[1]}}回 平均 <b>${{v>0?"+":""}}${{v}}%</b>`;tip.style.opacity=1;const tx=(L+i*bw)*bb.width/W;tip.style.left=(tx>bb.width/2?tx-tip.offsetWidth:tx+bw)+"px";tip.style.top="10px"}};
hit.addEventListener("mouseenter",show);hit.addEventListener("touchstart",show,{{passive:true}});hit.addEventListener("mouseleave",()=>tip.style.opacity=0)}});
[0,M.length-1].forEach(i=>{{const t=el("text",{{x:L+i*bw+bw/2,y:H-5,"text-anchor":i?"end":"start"}});t.textContent=M[i][0];svg.append(t)}});}})();
</script></body></html>'''
out = Path(sys.argv[1] if len(sys.argv) > 1 else "kairi_bt.html")
out.write_text(page, encoding="utf-8"); print(out, len(page))
