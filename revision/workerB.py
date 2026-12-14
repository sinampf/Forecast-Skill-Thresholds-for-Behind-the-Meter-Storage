from ext import *
import time
truth,naive=blend_mats(p_net); E0=naive-truth
fc_net=B['fc_net'].values; fc_alt=B['fc_alt'].reindex(idx).ffill().bfill().values
def run(tag,fc,**kw):
    t=time.time()
    if kw: pg,so,c,d=mpc_v2(p_net,fc,idx,**kw)
    else: pg,so,c,d=mpc_controller(p_net,fc,idx)
    np.savez_compressed(f'out/B_{tag}.npz',pg=pg,so=so,c=c,d=d)
    k=evaluate(pg,idx,so,c,d); print(tag,round(100*(1-k['total_cost']/30957.91),3),f'{time.time()-t:.0f}s',flush=True)
# sanity + controller variants
run('v2_check',fc_net,terminal=False,split=False)
run('S3_terminal',fc_net,terminal=True)
run('S3_split',fc_net,split=True)
run('S3_terminal_split',fc_net,terminal=True,split=True)
run('S3net_terminal',fc_alt,terminal=True)
# dense alpha (scaled family) incl originals
for a in [0,.05,.10,.15,.20,.21,.22,.23,.24,.25,.26,.27,.28,.29,.30,.40,.50,.60,.70,.725,.75,.775,.80,.825,.85,1.0]:
    run(f'scaled_{a:.3f}',a*truth+(1-a)*naive)
rng=np.random.default_rng(7)
e=E0.ravel(); phi=np.corrcoef(e[:-1],e[1:])[0,1]
z=np.empty_like(e); z[0]=rng.normal()
for i in range(1,len(e)): z[i]=phi*z[i-1]+np.sqrt(1-phi**2)*rng.normal()
Z=(z/np.sqrt(np.mean(z**2))*np.sqrt(np.mean(e**2))).reshape(E0.shape)
shift=24*int(np.random.default_rng(11).integers(5,25)); Ed=np.roll(E0,shift,axis=0)
np.save('out/alt_meta.npy',np.array([phi,shift]))
np.save('out/Z_ar1.npy',Z.astype(np.float32))
for a in [0,.1,.2,.3,.4,.5,.6,.7,.85]:
    run(f'clip_{a:.3f}',np.clip(a*truth+(1-a)*naive,0,None))
    run(f'dayshift_{a:.3f}',truth+(1-a)*Ed)
    run(f'ar1_{a:.3f}',truth+(1-a)*Z)
print('DONE')
