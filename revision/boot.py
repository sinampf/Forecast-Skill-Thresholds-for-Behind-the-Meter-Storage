from ext import *
import json,glob
truth,naive=blend_mats(p_net); H=24; nrow=len(p_net)-H; imp=lambda a:np.clip(a,0,None)
mon=idx.to_period('M').astype(str).values
months=[f'2019-{m:02d}' for m in range(5,13)]
def mtot(pg,c=None,d=None): return monthly_table(pg,idx,c,d)['total']
def msse(f):
    f=f[:nrow,:H-1]; ei=((imp(f)-imp(truth[:nrow]))**2).sum(1); en=((f-truth[:nrow])**2).sum(1)
    s=pd.DataFrame(dict(i=ei,n=en,m=mon[:nrow])).groupby('m').sum(); return s
naive_s=msse(np.c_[naive,naive[:,-1:]])
T={}; SSE={}
for s,v in B['series'].items(): T[s[:2]]=mtot(v[0],v[2],v[3])
names=[]
for tgt in ['import','net']:
    for nm in ['RF','ET','Ridge','MLP']:
        z=np.load(f'out/A_crossfit_{nm}_{tgt}.npz'); k=f'{nm}-{tgt}'; names.append(k)
        T[k]=mtot(z['pg'],z['c'],z['d']); SSE[k]=msse(z['f'])
alphas=[]
for p in sorted(glob.glob('out/B_scaled_*.npz')):
    a=float(p.split('_')[-1][:-4]); z=np.load(p); k=f'a{a:.3f}'; alphas.append(k)
    T[k]=mtot(z['pg'],z['c'],z['d']); f=a*truth+(1-a)*naive; SSE[k]=msse(np.c_[f,f[:,-1:]])
TT=pd.DataFrame(T).loc[months]; SS_i=pd.DataFrame({k:v['i'] for k,v in SSE.items()}).loc[months]; SS_n=pd.DataFrame({k:v['n'] for k,v in SSE.items()}).loc[months]
NI=naive_s['i'].loc[months]; NN=naive_s['n'].loc[months]
def cross(S,V,t=0.0):
    o=np.argsort(S);S,V=np.asarray(S)[o],np.asarray(V)[o]; j=np.where((V[:-1]<t)&(V[1:]>=t))[0]
    if not len(j): return np.nan
    j=j[-1]; return S[j]+(t-V[j])/(V[j+1]-V[j])*(S[j+1]-S[j])
def stats_for(ix):
    t=TT.iloc[ix].sum(); si=SS_i.iloc[ix].sum(); sn=SS_n.iloc[ix].sum(); ni=NI.iloc[ix].sum(); nn=NN.iloc[ix].sum()
    sav=lambda k:100*(1-t[k]/t['S0'])
    skI=lambda k:100*(1-np.sqrt(si[k]/ni)); skN=lambda k:100*(1-np.sqrt(sn[k]/nn))
    aS=np.array([skI(a) for a in alphas]); aN=np.array([skN(a) for a in alphas]); aV=np.array([sav(a) for a in alphas])
    fS=np.array([skI(k) for k in names]); fN=np.array([skN(k) for k in names]); fV=np.array([sav(k) for k in names])
    o=np.argsort(aS); pi=np.interp(fS,aS[o],aV[o]); o2=np.argsort(aN); pn=np.interp(fN,aN[o2],aV[o2])
    keep=np.array([k!='Ridge-net' for k in names])
    r=np.corrcoef(fS,fV)[0,1]; r7=np.corrcoef(fS[keep],fV[keep])[0,1]
    return dict(save_S3=sav('S3'),margin=sav('S3')-sav('S2'),Sstar_imp=cross(aS,aV),Sstar_net=cross(aN,aV),
                S2_imp=cross(aS,aV,sav('S2')),r=r,r7=r7,mae_gap=np.mean(np.abs(fV-pn))-np.mean(np.abs(fV-pi)),
                mae_gap7=np.mean(np.abs(fV-pn)[keep])-np.mean(np.abs(fV-pi)[keep]))
point=stats_for(np.arange(8)); print('point',{k:round(v,3) for k,v in point.items()})
rng=np.random.default_rng(2026); res={}
for blk in [1,2]:
    starts=np.arange(8-blk+1); draws=[]
    for _ in range(2000):
        ix=np.concatenate([np.arange(s,s+blk) for s in rng.choice(starts,int(np.ceil(8/blk)))])[:8]
        draws.append(stats_for(ix))
    D=pd.DataFrame(draws); res[blk]={c:list(np.nanpercentile(D[c],[2.5,97.5])) for c in D}
    res[blk]['P_margin_pos']=float((D.margin>0).mean()); res[blk]['P_gap_pos']=float((D.mae_gap>0).mean()); res[blk]['P_gap7_pos']=float((D.mae_gap7>0).mean())
    print('block',blk,{k:(np.round(v,2) if isinstance(v,list) else round(v,3)) for k,v in res[blk].items()})
# monthly savings S3 and S2
print(((1-TT[['S1','S2','S3','S4']].div(TT['S0'],axis=0))*100).round(2).T)
json.dump(dict(point=point,res=res),open('out/boot.json','w'),default=float)
