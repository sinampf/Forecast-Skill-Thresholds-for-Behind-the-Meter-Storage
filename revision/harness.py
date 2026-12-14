import sys,os,pickle,io,contextlib,numpy as np,pandas as pd
_here=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,_here)
sys.path.insert(0,os.path.join(os.path.dirname(_here),'pipeline'))  # core modules in ../pipeline
with contextlib.redirect_stdout(io.StringIO()):
    import mg_config
B=pickle.load(open(os.environ.get('MG_BUNDLE','outputs/results.pkl'),'rb'))
mg_config.CFG.update(B['cfg']); mg_config.CFG['OUT_DIR']='/tmp/mgout'
import mg_data, mg_forecast, mg_ems, mg_fast_lp, mg_studies
mg_ems.enable_fast_lp()
CFG=mg_config.CFG
idx=B['idx']; p_net=B['net'].loc[idx,'P_net'].values
from mg_ems import evaluate, mpc_controller, milp_perfect_foresight, rule_based, tariff, onpeak_mask
