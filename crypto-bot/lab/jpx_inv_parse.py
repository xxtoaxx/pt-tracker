import pandas as pd, glob, re, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data/jpx"
CAT={"個":"indiv","海外投資家":"foreign","信託銀行":"trust","投資信託":"itrust","事業法人":"bizco"}
def num(x):
    try: return float(str(x).replace(",",""))
    except: return np.nan
rows=[]
for f in sorted(glob.glob(str(D/"inv/stock_val_1_*.xls"))):
    xf=pd.ExcelFile(f); sh=[s for s in xf.sheet_names if ("Nagoya" in s or "二市場" in s)]
    sh=sh[0] if sh else xf.sheet_names[0]
    s=pd.read_excel(f,header=None,sheet_name=sh)
    title=" ".join(str(v) for v in s.iloc[:5].values.ravel() if str(v)!="nan")
    m=re.search(r"(\d{4})年\s*(\d+)月",title)
    if not m: continue
    yr,mo=int(m.group(1)),int(m.group(2))
    lab=[str(v) for v in s.iloc[:15,:].values.ravel() if "～" in str(v)]
    if len(lab)<2: continue
    end=lab[-1].split("～")[-1].strip(); em,ed=map(int,end.split("/"))
    y=yr-1 if (mo==1 and em==12) else yr
    d={"week_end":pd.Timestamp(y,em,ed),"sheet":sh,"file":Path(f).name}
    c0=s.iloc[:,0].fillna("").astype(str).str.replace("\u3000","").str.replace(" ","")
    for i,v in c0.items():
        for k,nm in CAT.items():
            if v.startswith(k.replace("\u3000","")) and nm+"_s" not in d:
                # 当週列 = 行内で最後の大きな数値(売り行) / 次行
                srow=[num(x) for x in s.iloc[i].values]; brow=[num(x) for x in s.iloc[i+1].values]
                big=lambda r:[x for x in r if not np.isnan(x) and abs(x)>1e5]
                # 売り行: [prev, (prev_bal), cur] ; 買い行: [prev,(prev_bal),cur,(cur_bal)] → 列8固定を優先
                d[nm+"_s"]=num(s.iloc[i,8]) if s.shape[1]>8 else np.nan
                d[nm+"_b"]=num(s.iloc[i+1,8]) if s.shape[1]>8 else np.nan
    rows.append(d)
W=pd.DataFrame(rows).sort_values("week_end").drop_duplicates("week_end")
W.to_csv(D/"inv_weekly.csv",index=False)
print(len(W), W.week_end.min(), W.week_end.max()); print(W.sheet.value_counts()); print(W.tail(3).T)
