"""Additional geometric check. Run from the code root with --data pointing at data/processed."""
from pathlib import Path
import argparse,sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data_utils import sample_surface
from src.models import farthest_point_sampling

def refine(p,n,fps,weight=1):
    # One Voronoi update. Minimize squared disagreement in both position and normal.
    group=cKDTree(p[fps]).query(p)[1]
    refined=fps.copy()
    for j in range(len(fps)):
        ids=np.flatnonzero(group==j)
        if len(ids)<2: continue
        delta=p[ids]-np.mean(p[ids],axis=0)
        r2=np.sum(delta**2,axis=1)
        dn=n[ids]-np.mean(n[ids],axis=0)
        refined[j]=ids[np.argmin(r2+weight*r2.mean()*np.sum(dn**2,axis=1))]
    assert len(np.unique(refined))==len(fps)
    return refined

def run(root):
    old=pd.read_csv(Path(__file__).resolve().parents[1]/'role5-anchor-sampling/experiment-records/phase1-coverage.csv')
    records=[]
    for version in sorted(old.dataset_version.unique()):
        path=root/version
        with np.load(path/'samples.npz') as d:
            p,n=d['surface_points'],d['surface_normals']
            keep=d['region_test']!=0
            x,y=d['x_test'][keep],d['sdf_test'][keep,0]
        assert len(x)==4096 and len(p)==4096
        with np.load(path/'normalized_mesh.npz') as d:
            probes,_=sample_surface(d['triangles'].astype(np.float64),16384,20261201)
        for seed in (42,43,44):
            k=128
            fps=farthest_point_sampling(p,k,seed)
            rnd=np.random.default_rng(seed).choice(len(p),k,replace=False)
            iid=np.random.default_rng(seed).choice(len(p),k,replace=True)
            for method,idx in [('iid',iid),('random',rnd),('fps',fps),('position',refine(p,n,fps,weight=0)),('refined',refine(p,n,fps))]:
                tree=cKDTree(p[idx])
                dist,ids=tree.query(probes)
                j=idx[ids]
                plane=np.abs(((probes-p[j])*n[j]).sum(axis=1))
                v=idx[tree.query(x)[1]]
                near=np.abs(((x-p[v])*n[v]).sum(axis=1)-y)
                records.append(dict(shape=version.split('_')[1],version=version,seed=seed,method=method,k=k,
                    mean=dist.mean(),p95=np.quantile(dist,.95),maximum=dist.max(),surface_plane=plane.mean(),
                    near_plane=near.mean()))
                if method in ('random','fps'):
                    r=old[(old.dataset_version==version)&(old.method==method)&(old.experts==k)&(old.seed==seed)].iloc[0]
                    np.testing.assert_allclose([dist.mean(),dist.max(),plane.mean()],[r.mean_distance,r.max_probe_distance,r.plane_mae],rtol=1e-5)
    df=pd.DataFrame(records)
    assert len(df)==165
    df.to_csv(Path(__file__).with_name('anchor_check.csv'),index=False)
    means=df.groupby(['shape','method']).mean(numeric_only=True)
    print(means.groupby('method').mean().to_string())
    for method in ['fps','refined']:
        a=means.xs(method,level=1); b=means.xs('random',level=1)
        print(method,'vs random', (a<b).sum().to_dict(),(a/b-1).mean().to_dict())
    print('refined vs position', (means.xs('refined',level=1)<means.xs('position',level=1)).sum().to_dict())
    print('refined vs fps', (means.xs('refined',level=1)<means.xs('fps',level=1)).sum().to_dict())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/processed'))
    run(parser.parse_args().data)
