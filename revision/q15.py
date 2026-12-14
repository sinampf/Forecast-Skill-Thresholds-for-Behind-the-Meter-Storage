from ext import *
import mg_data
def read15(p):
    df=pd.read_csv(p,encoding='utf-8-sig',low_memory=False); df.columns=[str(c).strip() for c in df.columns]
    t=pd.to_datetime(df[df.columns[0]],format='%m/%d/%Y %H:%M',errors='coerce')
    if t.isna().mean()>0.05: t=pd.to_datetime(df[df.columns[0]],errors='coerce')
    s=pd.Series(pd.to_numeric(df[df.columns[1]],errors='coerce').values,index=t).dropna().sort_index()
    return s.groupby(level=0).mean()
R=os.environ.get('HOPKINS_DIR','./')+'/'
pv,ld,ev=read15(R+'HopkinsParkingPV.csv'),read15(R+'HopkinsBuilding.csv'),read15(R+'HopkinsEV.csv')
# hourly via pipeline logic
pvh,ldh,evh=pv.resample('1h').mean(),ld.resample('1h').mean(),ev.resample('1h').mean()
neth=(ldh+(-pvh).clip(lower=0))+evh.clip(lower=0)-pvh.clip(lower=0)
ref=B['net'].loc[idx,'P_net']
print('hourly check max abs diff', float((neth.reindex(idx)-ref).abs().max()))
# 15-min net
net15=(ld+(-pv).clip(lower=0))+ev.clip(lower=0)-pv.clip(lower=0)
g=pd.date_range(idx[0],idx[-1]+pd.Timedelta('45min'),freq='15min')
net15=net15.reindex(g)
print('15-min missing',int(net15.isna().sum()),'of',len(net15))
net15=net15.interpolate(limit=8).ffill().bfill()
net15.to_pickle('out/net15.pkl')
# compare hourly mean of filled 15-min to ref
print('hourly mean of 15-min vs ref max diff', float((net15.resample('1h').mean().reindex(idx)-ref).abs().max()))
