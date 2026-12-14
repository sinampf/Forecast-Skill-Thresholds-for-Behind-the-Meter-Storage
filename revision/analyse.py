from ext import *
import glob,json
from scipy import stats
truth,naive=blend_mats(p_net); H=24; m=slice(0,len(p_net)-H); imp=lambda a:np.clip(a,0,None)
def sk(f):
    f=f[:, :H-1]
    en=np.sqrt(np.mean((f[m]-truth[m])**2)); bn=np.sqrt(np.mean((naive[m]-truth[m])**2))
    ei=np.sqrt(np.mean((imp(f[m])-imp(truth[m]))**2)); bi=np.sqrt(np.mean((imp(naive[m])-imp(truth[m]))**2))
    return 100*(1-en/bn),100*(1-ei/bi)
S0=30957.91; S0bill=S0
mt0=monthly_table(B['series']['S0: No storage'][0],idx)
def kp(z):
    pg,so,c,d=z['pg'],z['so'],z['c'],z['d']; k=evaluate(pg,idx,so,c,d)
    bill=k['total_cost']-k['degradation_cost']
    bd=100*(1-k['billed_demand_kW']/evaluate(p_net,idx)['billed_demand_kW'])
    return dict(sav=100*(1-k['total_cost']/S0),billred=100*(1-bill/S0),bd=bd,cyc=k['cycles'],peak=k['peak_kW'])
R={}
# ---- sweeps
Z=np.load('out/Z_ar1.npy'); meta=np.load('out/alt_meta.npy'); E0=naive-truth; Ed=np.roll(E0,int(meta[1]),axis=0)
fams={}
for fam in ['scaled','clip','dayshift','ar1']:
    rows=[]
    for p in sorted(glob.glob(f'out/B_{fam}_*.npz')):
        a=float(p.split('_')[-1][:-4]); z=np.load(p)
        if fam in('scaled','clip'): f=a*truth+(1-a)*naive
        elif fam=='dayshift': f=truth+(1-a)*Ed
        else: f=truth+(1-a)*Z
        sn,si=sk(np.c_[f,f[:,-1:]])
        rows.append(dict(alpha=a,S_net=sn,S_imp=si,**kp(z)))
    d=pd.DataFrame(rows).sort_values('alpha')
    if fam!='scaled':   # alpha=1 identical to perfect
        d=pd.concat([d,pd.DataFrame([dict(alpha=1.0,S_net=100,S_imp=100,sav=26.84)])])
    fams[fam]=d.reset_index(drop=True)
def cross(S,V,target=0.0):
    S=np.asarray(S);V=np.asarray(V);o=np.argsort(S);S,V=S[o],V[o]
    j=np.where((V[:-1]<target)&(V[1:]>=target))[0]
    if not len(j): return np.nan
    j=j[-1]; return S[j]+(target-V[j])/(V[j+1]-V[j])*(S[j+1]-S[j])
t13=pd.DataFrame(dict(si=[74.31,74.89,63.21,71.93,70.87,72.19,26.81,63.58],sn=[36.99,36.96,35.05,36.50,73.28,73.48,62.60,69.46],
    v=[17.38,16.99,15.77,17.64,14.10,14.02,-11.30,11.24]),index=['RF-imp','ET-imp','Ridge-imp','MLP-imp','RF-net','ET-net','Ridge-net','MLP-net'])
fam_sum={}
for fam,d in fams.items():
    o=d.sort_values('S_imp'); pi=np.interp(t13.si,o.S_imp,o.sav)
    on=d.sort_values('S_net'); pn=np.interp(t13.sn,on.S_net,on.sav)
    fam_sum[fam]=dict(Sstar_imp=cross(d.S_imp,d.sav),Sstar_net=cross(d.S_net,d.sav),sav05=float(d.loc[d.alpha==0.5,'sav'].iloc[0]),
        S1_imp=cross(d.S_imp,d.sav,13.63),S2_imp=cross(d.S_imp,d.sav,16.85),S1_net=cross(d.S_net,d.sav,13.63),S2_net=cross(d.S_net,d.sav,16.85),
        mae_imp=float(np.mean(np.abs(t13.v-pi))),mae_net=float(np.mean(np.abs(t13.v-pn))),
        mae_imp_importtarget=float(np.mean(np.abs(t13.v[:4]-pi[:4]))))
print(pd.DataFrame(fam_sum).T.round(2))
print(fams['scaled'].round(3).to_string())
for f in ['clip','dayshift','ar1']: print(f); print(fams[f][['alpha','S_net','S_imp','sav']].round(2).to_string())
# ---- causal panel
pan=[]
for mode in ['crossfit','causal']:
    for tgt in ['import','net']:
        for nm in ['RF','ET','Ridge','MLP']:
            z=np.load(f'out/A_{mode}_{nm}_{tgt}.npz'); sn,si=sk(z['f']); k=kp(z)
            mt=monthly_table(z['pg'],idx,z['c'],z['d'])
            late=[x for x in mt.index if x>='2019-07']
            savlate=100*(1-mt.loc[late,'total'].sum()/mt0.loc[late,'total'].sum())
            pan.append(dict(mode=mode,model=nm,target=tgt,S_net=sn,S_imp=si,sav=k['sav'],billred=k['billred'],sav_JulDec=savlate))
pan=pd.DataFrame(pan); print(pan.round(2).to_string())
for mode in ['crossfit','causal']:
    q=pan[pan['mode']==mode]; r=stats.pearsonr(q.S_imp,q.sav); r7=stats.pearsonr(q.S_imp[~((q.model=='Ridge')&(q.target=='net'))],q.sav[~((q.model=='Ridge')&(q.target=='net'))])
    o=fams['scaled'].sort_values('S_imp'); pi=np.interp(q.S_imp,o.S_imp,o.sav); on=fams['scaled'].sort_values('S_net'); pn=np.interp(q.S_net,on.S_net,on.sav)
    print(mode,'r',round(r[0],3),round(r[1],4),'r7',round(r7[0],3),round(r7[1],3),'MAE imp',round(np.mean(np.abs(q.sav-pi)),2),'net',round(np.mean(np.abs(q.sav-pn)),2))
# ---- controller variants
var={}
for tag in ['v2_check','S3_terminal','S3_split','S3_terminal_split','S3net_terminal']:
    var[tag]=kp(np.load(f'out/B_{tag}.npz'))
print(pd.DataFrame(var).T.round(2))
json.dump(dict(fam_sum=fam_sum,fams={k:v.to_dict('list') for k,v in fams.items()},pan=pan.to_dict('list'),var=var),open('out/summary.json','w'),default=float)
