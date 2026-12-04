"""Spike add-on: out-of-fold errors binned by tau_TRUE (ET_direct, GP_all, MLP_a). Same folds as smooth_spike."""
import json, time, numpy as np, pandas as pd, torch
from training.experiments import smooth_spike as S
BINS=[(0,1),(1,2),(2,4),(4,6),(6,8.01)]
def main(seeds=(1,2,3)):
    dev="cuda" if torch.cuda.is_available() else "cpu"
    frame,source=S.merged(include_selection=True); frame=frame.reset_index(drop=True); source=np.asarray(source)
    ratios=S.ratios_for_frame(frame)
    rmap={tuple(np.round(c,6)):float(r) for c,r in zip(ratios[S.COND].to_numpy(float),ratios["R"].to_numpy(float))}
    X=frame[S.FEATURES].to_numpy(float); R=np.array([rmap[tuple(np.round(c,6))] for c in X[:,:3]])
    y=frame[S.TARGET].to_numpy(float); off=source!="csv"
    fit={"ET_direct":S.fitter_et,"GP_all":S.fitter_gp,"MLP_a":S.make_fitter_mlp(S.MLP_VARIANTS["MLP_a"])}
    out={}
    for name,f in fit.items():
        res=[]
        for seed in seeds:
            t0=time.perf_counter(); pred=np.empty(len(frame))
            for k,(tr,va) in enumerate(S.cv_splits(frame,5,seed),start=1):
                kw={"source":source[tr]} if name.startswith("MLP") else {}
                p,inf=f(frame.iloc[tr].reset_index(drop=True),ratios,seed+k,dev,**kw)
                pred[va]=np.clip(p(X[va],R[va]),*S.OD_RANGE)
                if "_gp" in inf: inf.pop("_gp").release()
                torch.cuda.empty_cache()
            r={}
            for grp,m in (("off",off),("csv",~off)):
                for lo,hi in BINS:
                    k=m&(y>=lo)&(y<hi); r[f"{grp}_{lo}-{int(hi)}"]=(float(np.sqrt(np.mean((pred[k]-y[k])**2))),int(k.sum()))
            res.append(r); print(name,seed,{k:round(v[0],3) for k,v in r.items()},f"{time.perf_counter()-t0:.0f}s",flush=True)
        out[name]={k:{"rmse_mean":float(np.mean([x[k][0] for x in res])),"rmse_sd":float(np.std([x[k][0] for x in res],ddof=1)),"n":res[0][k][1]} for k in res[0]}
    json.dump(out,open("training/results/experiments/smooth_spike_truebins.json","w"),indent=1)
if __name__=="__main__": main()
