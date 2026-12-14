from ext import *
import glob,json
net15=pd.read_pickle('out/net15.pkl')
ref=pd.Series(B['net'].loc[idx,'P_net'].values,index=idx)
adj=(net15.resample('1h').mean()-ref).reindex(net15.index,method='ffill')
n15=(net15-adj).values; g=net15.index
pr15=tariff(g); on15=onpeak_mask(g); per=g.to_period('M')
full=[str(p) for p in pd.period_range('2019-05','2019-12',freq='M')]
def bill15(c=None,d=None,ratchet='window'):
    ch=np.zeros(len(idx)) if c is None else np.asarray(c); dh=np.zeros(len(idx)) if d is None else np.asarray(d)
    pg=n15+np.repeat(ch,4)-np.repeat(dh,4); imp=np.clip(pg,0,None); exp=np.clip(-pg,0,None)
    df=pd.DataFrame(dict(imp=imp,exp=exp,pr=pr15,on=on15),index=g); df['m']=per.astype(str)
    en=(df.imp*df.pr*0.25).groupby(df.m).sum(); cr=(CFG['FIT_RATIO']*df.exp*df.pr*0.25).groupby(df.m).sum()
    pmax=df.imp.groupby(df.m).max(); pon=df.imp.where(df.on,0).groupby(df.m).max()
    win=pmax.loc[full].max(); dem=0; hist=[]; binds=0; mon={}
    for m in pmax.index:
        R=win if ratchet=='window' else (max(hist[-11:]) if hist else 0)
        pnc=max(pmax[m],0.5*R)
        if m in full:
            sm=int(m[-2:]) in (6,7,8,9,10)
            dm=CFG['DEMAND_NONCOINC']*pnc+(CFG['DEMAND_ONPEAK_S'] if sm else CFG['DEMAND_ONPEAK_W'])*pon[m]; dem+=dm
            binds+=int(0.5*R>pmax[m])
        hist.append(pmax[m])
    deg=CFG['C_DEG']*(ch+dh).sum()
    return dict(total=en.sum()-cr.sum()+dem+deg,bill=en.sum()-cr.sum()+dem,deg=deg,demand=dem,energy=en.sum()-cr.sum(),binds=binds,
                bd=(pmax.loc[full].sum()+pon.loc[full].sum()),peak=imp.max())
out={}
b0=bill15(); out['S0']=b0
print('S0 15min total',round(b0['total'],2),'demand',round(b0['demand'],2),'(hourly 30957.91 / 22119)')
for s,v in B['series'].items():
    if s.startswith('S0'): continue
    out[s[:2]]=bill15(v[2],v[3])
for tag in ['S3_terminal','S3_split']:
    z=np.load(f'out/B_{tag}.npz'); out[tag]=bill15(z['c'],z['d'])
sav=lambda r:100*(1-r['total']/b0['total']); br=lambda r:100*(1-r['bill']/b0['bill']); bd=lambda r:100*(1-r['bd']/b0['bd'])
for k,r in out.items(): print(k,'total',round(r['total']),'sav',round(sav(r),2),'billred',round(br(r),2),'bd',round(bd(r),2),'peak',round(r['peak'],1),'binds',r['binds'])
# causal ratchet check
print('causal ratchet binds:',{k:bill15(v[2],v[3],'causal')['binds'] for k,v in B['series'].items() if not k.startswith('S0')})
# alpha sweep at 15-min
truth,naive=blend_mats(p_net); rows=[]
for p in sorted(glob.glob('out/B_scaled_*.npz')):
    a=float(p.split('_')[-1][:-4]); z=np.load(p); r=bill15(z['c'],z['d']); rows.append((a,sav(r)))
sc=json.load(open('out/summary.json'))['fams']['scaled']; Simp=dict(zip(sc['alpha'],sc['S_imp'])); Snet=dict(zip(sc['alpha'],sc['S_net']))
A=np.array([r[0] for r in rows]); V=np.array([r[1] for r in rows]); SI=np.array([Simp[a] for a in A]); SN=np.array([Snet[a] for a in A])
def cross(S,V,t=0.0):
    o=np.argsort(S);S,V=S[o],V[o]; j=np.where((V[:-1]<t)&(V[1:]>=t))[0]; j=j[-1]; return S[j]+(t-V[j])/(V[j+1]-V[j])*(S[j+1]-S[j])
s1,s2=sav(out['S1']),sav(out['S2'])
res=dict(Sstar_imp=cross(SI,V),Sstar_net=cross(SN,V),S1_imp=cross(SI,V,s1),S2_imp=cross(SI,V,s2))
print('15-min S*',{k:round(v,2) for k,v in res.items()}); print('alpha rows',[(a,round(v,2)) for a,v in rows])
# panel at 15-min
pn=[]
for tgt in ['import','net']:
    for nm in ['RF','ET','Ridge','MLP']:
        z=np.load(f'out/A_crossfit_{nm}_{tgt}.npz'); pn.append((nm,tgt,sav(bill15(z['c'],z['d']))))
print('panel 15',[(a,b,round(c,2)) for a,b,c in pn])
json.dump(dict(out={k:{kk:float(vv) for kk,vv in v.items()} for k,v in out.items()},sav={k:sav(v) for k,v in out.items()},billred={k:br(v) for k,v in out.items()},bd={k:bd(v) for k,v in out.items()},
     thr=res,alpha=rows,panel=pn),open('out/bill15.json','w'),default=float)
