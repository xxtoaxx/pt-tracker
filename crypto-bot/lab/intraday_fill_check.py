import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'/tmp/claude-0/s/758722443548/scratchpad')
import lab.intraday_filters as F
orig=F.day_pnl
exec(open('lab/intraday_late_fill.py').read().split("F.day_pnl=day_pnl_late")[0])
out=[]
syms="SPY QQQ NVDA TSLA AMD PLTR MSTR COIN".split()
for fn,lab in ((orig,"水準で約定"),(day_pnl_late,"次の足の始値")):
    F.day_pnl=fn
    for s in syms:
        t=F.run(s,0.0002,"path")
        for v in ("V0 終日","V1 寄り1時間(〜10:30)","V5 出来高急増日","V6 出来高急増日×〜10:30"):
            x=t[t.v==v].pnl
            a=t[(t.v==v)&t.active].pnl
            out.append((lab,v,s,round(a.mean()*1e4,1),round(x.mean()/x.std()*np.sqrt(len(x)),2)))
r=pd.DataFrame(out,columns=["約定","v","sym","bp/取引日","t"])
print(r.pivot_table(index=["v","sym"],columns="約定",values=["bp/取引日","t"]).round(2).to_string())
r.to_csv("lab/intraday_fill_check.csv",index=False)
