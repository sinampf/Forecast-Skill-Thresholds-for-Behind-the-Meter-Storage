import sys; sys.argv=['x']
exec(open('bill15.py').read().split("out={}")[0])
import json
AF=sum(1/1.08**t for t in range(1,11)); ANN=8760/6241; OM=0.025
def irr(c,a):
    lo,hi=-0.99,3
    for _ in range(200):
        m=(lo+hi)/2; v=-c+sum(a/(1+m)**t for t in range(1,11)); lo,hi=(m,hi) if v>0 else (lo,m)
    return 100*m
def dpb(c,a):
    cum=-c
    for t in range(1,11):
        d=a/1.08**t
        if cum+d>=0: return t-1+(-cum)/d
        cum+=d
    return None
b0=bill15(); rows=[]
for E,cr in [(25,.3),(50,.5),(75,.5),(100,.3),(150,.5),(200,.5),(300,.5),(400,.5)]:
    z=np.load(f'out/SZ_{E}.npz'); r=bill15(z['c'],z['d'])
    util=(b0['bill']-r['bill'])*ANN; deg=r['deg']*ANN; cap=250*E
    aA=util-OM*cap; aB=aA-deg
    rows.append(dict(E=E,C=cr,sav=100*(1-r['total']/b0['total']),billred=100*(1-r['bill']/b0['bill']),npvA=aA*AF-cap,irrA=irr(cap,aA),dpbA=dpb(cap,aA),
                     beA=util*AF/(E*(1+OM*AF)),npvB=aB*AF-cap,util=util))
d=pd.DataFrame(rows); print(d.round(2).to_string())
for c in [200,250,300,350,400]:
    v=[(r['util']*AF-c*r['E']*(1+OM*AF),r['E']) for r in rows]; print(c,max(v))
# 150 sensitivity & case B BE
r=[x for x in rows if x['E']==150][0]
z=np.load('out/SZ_150.npz'); degw=bill15(z['c'],z['d'])['deg']*ANN
lo,hi=50,800
for _ in range(100):
    m=(lo+hi)/2; v=(r['util']-OM*150*m-degw*m/250)*AF-150*m; lo,hi=(m,hi) if v>0 else (lo,m)
print('BE B 150',m)
json.dump(dict(rows=rows,beB150=m),open('out/econ15.json','w'),default=float)
