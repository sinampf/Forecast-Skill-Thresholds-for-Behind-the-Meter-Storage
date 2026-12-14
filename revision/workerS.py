from ext import *
import sys
sizes=[(25,.3),(50,.5),(75,.5),(100,.3),(150,.5),(200,.5),(300,.5),(400,.5)]
part=int(sys.argv[1]); fc=B['fc_net'].values
for E,cr in sizes[part::2]:
    CFG['E_RATED']=float(E); CFG['P_RATED']=float(E*cr)
    pg,so,c,d=mpc_controller(p_net,fc,idx); k=evaluate(pg,idx,so,c,d)
    np.savez_compressed(f'out/SZ_{E}.npz',pg=pg,so=so,c=c,d=d)
    print(E,cr,round(100*(1-k['total_cost']/30957.91),2),flush=True)
