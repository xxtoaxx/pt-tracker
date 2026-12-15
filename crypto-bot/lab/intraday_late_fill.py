import sys, numpy as np, pandas as pd
sys.path.insert(0,'.')
import lab.intraday_filters as F
src=open('lab/intraday_filters.py').read()
# variant: break detected at bar i, but filled at the open of bar i+1 (realistic delay)
def day_pnl_late(o,h,l,c,active,long_ok,short_ok,cost,mode="path"):
    eq,pos,px,fills=1.0,0,o[0],0
    pend=None
    for i in range(1,len(o)):
        eq*=1+pos*(o[i]/px-1); px=o[i]
        if pend is not None and active[i]:
            new=pend
            if new!=pos:
                eq*=1-cost*abs(new-pos); fills+=abs(new-pos); pos=new
        pend=None
        if not active[i]:
            if pos!=0: eq*=1-cost; fills+=1; pos=0
            px=c[i]; continue
        up,dn=h[i]>h[i-1],l[i]<l[i-1]
        if up and not dn: pend=1 if long_ok[i] else 0
        elif dn and not up: pend=-1 if short_ok[i] else 0
        elif up and dn: pend=(1 if long_ok[i] else 0) if c[i]>=o[i] else (-1 if short_ok[i] else 0)
        eq*=1+pos*(c[i]/px-1); px=c[i]
    if pos!=0: eq*=1-cost; fills+=1
    return eq-1,fills
F.day_pnl=day_pnl_late
rows=[]
for s in sys.argv[1:]:
    t=F.run(s,0.0002,"path"); t["sym"]=s; rows.append(t)
t=pd.concat(rows)
print(t.columns.tolist()[:10])
import copy
late=t.copy()
F.day_pnl=_orig if False else None
