"""Extensions for the revision: terminal SoC, month-split peaks, causal-ratchet billing."""
from harness import *
from scipy.optimize import linprog
from scipy import sparse
from mg_fast_lp import _solve_highs_direct

def solve_window_v2(pnet_fc, price, dt, soc0, peak_ref, onpeak, nc_floor, summer_vec, seg, terminal=None):
    """seg[t]=0 for current billing month, 1 for next month (separate peak variables)."""
    T=len(pnet_fc); C=CFG; E=C['E_RATED']; P=C['P_RATED']
    nseg=int(seg.max())+1
    n=5*T+2*nseg; iCH,iDS,iIM,iEX,iSO=0,T,2*T,3*T,4*T
    iNC=lambda s:5*T+2*s; iON=lambda s:5*T+2*s+1
    c=np.zeros(n); c[iIM:iIM+T]=price*dt; c[iEX:iEX+T]=-price*C['FIT_RATIO']*dt
    c[iCH:iCH+T]=C['C_DEG']*dt; c[iDS:iDS+T]=C['C_DEG']*dt
    for s in range(nseg):
        sm=bool(summer_vec[np.argmax(seg==s)])
        c[iNC(s)]=C['DEMAND_NONCOINC']; c[iON(s)]=C['DEMAND_ONPEAK_S'] if sm else C['DEMAND_ONPEAK_W']
    r,cc,vv=[],[],[]
    for t in range(T):
        r+= [t]*4; cc+=[iIM+t,iEX+t,iCH+t,iDS+t]; vv+=[1,-1,-1,1]
        rr=T+t; r+=[rr,rr,rr]; cc+=[iSO+t,iCH+t,iDS+t]; vv+=[1,-C['ETA_CH']*dt,dt/C['ETA_DIS']]
        if t>0: r.append(rr); cc.append(iSO+t-1); vv.append(-1)
    A_eq=sparse.csr_matrix((vv,(r,cc)),shape=(2*T,n)); b_eq=np.zeros(2*T); b_eq[:T]=pnet_fc; b_eq[T]=soc0
    ri,ci,vd=[],[],[]; row=0
    for t in range(T):
        ri+=[row,row]; ci+=[iIM+t,iNC(seg[t])]; vd+=[1,-1]; row+=1
        if onpeak[t]: ri+=[row,row]; ci+=[iIM+t,iON(seg[t])]; vd+=[1,-1]; row+=1
    A_ub=sparse.csr_matrix((vd,(ri,ci)),shape=(row,n)); b_ub=np.zeros(row)
    lo_soc=C['SOC_MIN']*E; hi_soc=C['SOC_MAX']*E
    bounds=[(0,P)]*T+[(0,P)]*T+[(0,C['P_GRID_MAX'])]*2*T+[(lo_soc,hi_soc)]*T
    for s in range(nseg):
        lb=max(peak_ref,nc_floor) if s==0 else nc_floor
        bounds+=[(lb,C['P_GRID_MAX']),(peak_on_ref if s==0 else 0.0, C['P_GRID_MAX'])] if False else [(lb,C['P_GRID_MAX']),(0.0,C['P_GRID_MAX'])]
    if terminal is not None:
        bounds[iSO+T-1]=(max(lo_soc,min(terminal,hi_soc)),hi_soc)
    x,ok=_solve_highs_direct(c,A_ub,b_ub,A_eq,b_eq,bounds)
    if not ok:
        res=linprog(c,A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=b_eq,bounds=bounds,method='highs')
        if not res.success:   # e.g. terminal infeasible: relax
            return solve_window_v2(pnet_fc,price,dt,soc0,peak_ref,onpeak,nc_floor,summer_vec,seg,None)
        x=res.x
    return x[iCH:iCH+T],x[iDS:iDS+T],x[iSO:iSO+T]

def mpc_v2(p_true, fc_mat, index, terminal=False, split=False, H=24):
    """Same as mg_ems.mpc_controller, plus optional terminal SoC and month-split peaks."""
    C=CFG; dt=C['DT']; soc=C['SOC_0']*C['E_RATED']; smin,smax=C['SOC_MIN']*C['E_RATED'],C['SOC_MAX']*C['E_RATED']
    T=len(p_true); PG,S,CH,DIS=np.zeros(T),np.zeros(T),np.zeros(T),np.zeros(T)
    running_peak=0.0; cur=(index[0].year,index[0].month); running_annual=0.0
    months=index.year.values*100+index.month.values
    price_all=tariff(index); onp_all=onpeak_mask(index); summ_all=np.isin(index.month.values,[6,7,8,9,10])
    for t in range(T):
        ym=(index[t].year,index[t].month)
        if ym!=cur: running_peak,cur=0.0,ym
        nc_floor=C['NONCOINC_RATCHET']*running_annual
        k=min(H,T-t)
        fc=np.concatenate([[p_true[t]],fc_mat[t,:k-1]]) if k>1 else np.array([p_true[t]])
        if split: seg=(months[t:t+k]!=months[t]).astype(int)
        else: seg=np.zeros(k,int)
        sv=summ_all[t:t+k] if split else np.full(k,summ_all[t])
        c,d,s=solve_window_v2(fc,price_all[t:t+k],dt,soc,running_peak,onp_all[t:t+k],nc_floor,sv,seg,
                              C['SOC_0']*C['E_RATED'] if terminal else None)
        c0,d0=float(c[0]),float(d[0])
        soc=float(np.clip(soc+(C['ETA_CH']*c0-d0/C['ETA_DIS'])*dt,smin,smax))
        pg=p_true[t]+c0-d0; running_peak=max(running_peak,max(pg,0)); running_annual=max(running_annual,max(pg,0))
        PG[t],S[t],CH[t],DIS[t]=pg,soc,c0,d0
    return PG,S,CH,DIS

def monthly_table(pg, index, ch=None, dis=None, ratchet='window', init_kW=None):
    """Monthly bill with ratchet variants. Complete months (>=80% coverage) are charged demand.
    ratchet: 'window' (original: 50% of max over whole window), 'causal' (prior observed months only),
             'causal_init' (prior months; months before window imputed with init_kW)."""
    C=CFG; price=tariff(index); imp=np.clip(pg,0,None); exp=np.clip(-pg,0,None)
    deg=C['C_DEG']*(np.asarray(ch)+np.asarray(dis)) if ch is not None else np.zeros(len(pg))
    df=pd.DataFrame(dict(imp=imp,exp=exp,pr=price,on=onpeak_mask(index),deg=deg),index=index)
    df['m']=df.index.to_period('M')
    rows=[];hist=[]
    win_max=imp[[ (p.days_in_month*24)>0 for p in df.m]].max()
    cnt=df.groupby('m').size()
    full={m for m in cnt.index if cnt[m]/(m.days_in_month*24)>=0.8}
    for m,g in df.groupby('m'):
        en=(g.imp*g.pr).sum(); cr=(C['FIT_RATIO']*g.pr*g.exp).sum(); dg=g.deg.sum()
        pmax=g.imp.max(); pon=g.imp[g.on].max() if g.on.any() else 0.0
        if ratchet=='window': R=imp[df.m.isin(full).values].max()
        else:
            prev=hist[-11:]
            if ratchet=='causal_init': prev=prev+[init_kW]*(11-len(prev))
            R=max(prev) if prev else 0.0
        pnc=max(pmax,C['NONCOINC_RATCHET']*R)
        sm=m.month in (6,7,8,9,10)
        dem=(C['DEMAND_NONCOINC']*pnc+(C['DEMAND_ONPEAK_S'] if sm else C['DEMAND_ONPEAK_W'])*pon) if m in full else 0.0
        rows.append(dict(month=str(m),full=m in full,energy=en,credit=cr,demand=dem,deg=dg,pmax=pmax,pon=pon,R=R,pnc=pnc,
                         binds=(m in full) and C['NONCOINC_RATCHET']*R>pmax,total=en-cr+dem+dg,bill=en-cr+dem))
        hist.append(pmax)
    return pd.DataFrame(rows).set_index('month')

def blend_mats(p, H=24):
    truth=np.column_stack([np.roll(p,-k) for k in range(1,H)])
    ser=pd.Series(p,index=idx)
    naive=np.column_stack([np.roll(p,-(k-24)) if k>=24 else ser.shift(24).bfill().values for k in range(1,H)])
    return truth,naive
