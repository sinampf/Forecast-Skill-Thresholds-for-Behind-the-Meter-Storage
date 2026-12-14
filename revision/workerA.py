from ext import *
import time,json
res={}
H=24
for mode in ['crossfit','causal']:
    for tgt in ['import','net']:
        for name in ['RF','ET','Ridge','MLP']:
            key=f'{mode}|{name}|{tgt}'
            CFG['FC_OOS']=mode; CFG['NET_FC_TARGET']=tgt
            t=time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                fc,_,_=mg_forecast.direct_net_forecast(B['df'],B['net'],H,name)
            f=fc.reindex(idx).ffill().bfill().values
            pg,so,c,d=mpc_controller(p_net,f,idx)
            np.savez_compressed(f'out/A_{mode}_{name}_{tgt}.npz',f=f.astype(np.float32),pg=pg,so=so,c=c,d=d)
            k=evaluate(pg,idx,so,c,d)
            print(key,round(100*(1-k['total_cost']/30957.91),2),f'{time.time()-t:.0f}s',flush=True)
