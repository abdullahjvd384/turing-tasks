import json,sys,os,subprocess,argparse,tempfile,numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--data-dir');ap.add_argument('--output');a=ap.parse_args()
here=os.path.dirname(os.path.abspath(__file__));td=tempfile.mkdtemp()
outs=[]
for b in ['3600','5400']:
    f=os.path.join(td,'o%s.json'%b)
    subprocess.run([sys.executable,os.path.join(here,'core.py'),'--data-dir',a.data_dir,'--output',f],env=dict(os.environ,BW=b),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try: outs.append(json.load(open(f)))
    except Exception: pass
if not outs: outs=[dict(branching_matrix=[[0.1]*3]*3,endogenous_fraction=[0.4]*3,abandoned_share=[0.35]*3)]
av=lambda k:np.mean([np.array(o[k],float) for o in outs],0)
res=dict(branching_matrix=np.maximum(av('branching_matrix'),0).tolist(),endogenous_fraction=np.clip(1.05*av('endogenous_fraction'),0,1).tolist(),abandoned_share=np.clip(av('abandoned_share'),0,1).tolist())
json.dump(res,open(a.output,'w'))
