exec(open('bill15.py').read().split("out={}")[0])
def monthly15(c=None,d=None):
    ch=np.zeros(len(idx)) if c is None else np.asarray(c); dh=np.zeros(len(idx)) if d is None else np.asarray(d)
    pg=n15+np.repeat(ch,4)-np.repeat(dh,4); imp=np.clip(pg,0,None); exp=np.clip(-pg,0,None)
    df=pd.DataFrame(dict(imp=imp,exp=exp,pr=pr15,on=on15),index=g); df['m']=per.astype(str)
    en=(df.imp*df.pr*0.25-CFG['FIT_RATIO']*df.exp*df.pr*0.25).groupby(df.m).sum()
    pmax=df.imp.groupby(df.m).max(); pon=df.imp.where(df.on,0).groupby(df.m).max()
    degm=pd.Series(CFG['C_DEG']*(ch+dh),index=idx).groupby(idx.to_period('M').astype(str)).sum()
    out={}
    for m in full:
        sm=int(m[-2:]) in (6,7,8,9,10)
        out[m]=en[m]+CFG['DEMAND_NONCOINC']*pmax[m]+(CFG['DEMAND_ONPEAK_S'] if sm else CFG['DEMAND_ONPEAK_W'])*pon[m]+degm[m]
    return pd.Series(out)
T=pd.DataFrame({'S0':monthly15(),**{s[:2]:monthly15(v[2],v[3]) for s,v in B['series'].items() if not s.startswith('S0')}})
print(((1-T[['S1','S2','S3','S4']].div(T.S0,axis=0))*100).round(2).T)
rng=np.random.default_rng(2026); res={}
for blk in [1,2]:
    st=np.arange(8-blk+1); m=[]
    for _ in range(2000):
        ix=np.concatenate([np.arange(s,s+blk) for s in rng.choice(st,int(np.ceil(8/blk)))])[:8]; t=T.iloc[ix].sum()
        m.append((100*(1-t.S3/t.S0), 100*(t.S2-t.S3)/t.S0))
    m=np.array(m); res[blk]=dict(sav=np.percentile(m[:,0],[2.5,97.5]).tolist(),margin=np.percentile(m[:,1],[2.5,97.5]).tolist(),P=float((m[:,1]>0).mean()))
    print(blk,res[blk])
t=T.sum(); print('point May-Dec sav',100*(1-t.S3/t.S0),'margin',100*(t.S2-t.S3)/t.S0)
import json; json.dump(dict(res=res,monthly=((1-T[['S1','S2','S3','S4']].div(T.S0,axis=0))*100).round(2).to_dict()),open('out/boot15.json','w'))
