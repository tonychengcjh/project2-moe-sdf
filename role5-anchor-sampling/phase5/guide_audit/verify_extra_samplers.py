"""Check medoid descent, normal-variation weights, and the exact projection-DPP law."""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import extra_samplers as ex


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_dpp():
    values = np.array([0., 0.4, 0.7, 1.1, 2., 2.2, 3.])
    points = np.column_stack((values,np.zeros((len(values),2))))
    n,k = len(points),3
    kernel = np.zeros((n,n))
    local_laws = []
    for rows,t,leverage in ex._blocks(points,k):
        m = len(rows)
        basis = np.ones((m,1))/np.sqrt(m)
        if t is None:
            table = {(int(i),):1./m for i in rows}
        else:
            basis = np.column_stack((basis,t))
            table = {}
            for i,j in combinations(range(m),2):
                key = tuple(sorted((int(rows[i]),int(rows[j]))))
                diff = (t[i]-t[j])**2
                table[key] = diff*(leverage[i]/np.sum((t-t[i])**2)+leverage[j]/np.sum((t-t[j])**2))
        require(np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-14), "Nonorthogonal block")
        kernel[np.ix_(rows,rows)] = basis@basis.T
        local_laws.append((set(rows),table))
    require(np.isclose(np.trace(kernel),k) and np.min(np.linalg.eigvalsh(kernel))>-1e-12 and
            np.allclose(kernel@kernel,kernel,atol=1e-14), "Invalid projection kernel")
    exact = {}
    max_law_delta = 0.
    for subset in combinations(range(n),k):
        mass = max(0.,float(np.linalg.det(kernel[np.ix_(subset,subset)])))
        ordering_mass = math.prod(table.get(tuple(i for i in subset if i in rows),0.) for rows,table in local_laws)
        max_law_delta = max(max_law_delta,abs(mass-ordering_mass))
        exact[subset] = mass
    require(abs(sum(exact.values())-1.)<1e-12 and max_law_delta<1e-12, "Ordered sampling differs from the determinant law")
    draw = ex.prepare(points,np.tile([0.,0.,1.],(n,1)),k,"dpp")
    trials = 8192
    counts = Counter(tuple(sorted(draw(seed))) for seed in range(trials))
    require(all(exact[s]>1e-15 for s in counts), "Sample with zero determinant")
    empirical_delta = max(abs(counts[s]/trials-p) for s,p in exact.items())
    empirical_marginal = np.zeros(n)
    for s,c in counts.items():
        empirical_marginal[list(s)] += c/trials
    marginal_delta = float(np.max(np.abs(empirical_marginal-np.diag(kernel))))
    # Simultaneous Hoeffding threshold, for both subset probabilities and single-point marginals.
    threshold = math.sqrt(math.log(2*(len(exact)+n)/0.001)/(2*trials))
    require(max(empirical_delta,marginal_delta)<threshold, "Empirical frequencies exceed the test threshold")
    return dict(n=n,k=k,subsets_enumerated=len(exact),max_exact_probability_delta=max_law_delta,
                trials=trials,max_empirical_subset_delta=empirical_delta,max_empirical_marginal_delta=marginal_delta,
                simultaneous_hoeffding_tolerance=threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",type=Path)
    args = parser.parse_args()
    x = np.linspace(0.,1.,64)
    points = np.column_stack((x,np.zeros((len(x),2))))
    angles = 4.*np.maximum(0., x-0.5)
    normals = np.column_stack((np.sin(angles),np.zeros(len(x)),np.cos(angles)))
    reflected = normals.copy()
    reflected[::2] *= -1
    weights = ex._curvature_probabilities(points,normals)
    require(np.isclose(weights.sum(),1.) and weights.min()>=ex.UNIFORM_MASS/len(x)-1e-15,"Wrong curvature weights")
    require(weights[:16].sum()<weights[-16:].sum(),"Changing normals should have more mass than the flat patch")
    require(np.allclose(weights,ex._curvature_probabilities(points,reflected),atol=1e-15),"Normal sign flip changed weights")
    require(np.allclose(ex._curvature_probabilities(points,np.tile([0.,0.,1.],(len(x),1))),1./len(x)),"Wrong planar fallback")
    strict = 0
    for seed in range(16):
        start = np.random.default_rng(seed).choice(len(points),5,replace=False)
        medoids = ex.select_indices(points,normals,5,"kmedoids",seed)
        before = cdist(points,points[start]).min(axis=1).sum()
        after = cdist(points,points[medoids]).min(axis=1).sum()
        require(after<=before+1e-12,"Medoid objective increased")
        strict += int(after<before-1e-12)
    require(strict>0, "Medoid updates failed to improve any initialization")
    for m in ex.METHODS:
        for k in (1,3,len(x)):
            draw = ex.prepare(points,normals,k,m)
            result = draw(42)
            require(len(np.unique(result))==k and np.array_equal(result,ex.select_indices(points,normals,k,m,42)),
                    "Prepared method changed selection or selected duplicate rows")
        repeated = np.zeros((5,3))
        require(len(set(ex.select_indices(repeated,normals[:5],5,m,42)))==5,"Coincident positions lost rows")
    receipt = dict(medoids_seeds_tested=16,strict_medoid_improvements=strict,curvature_weights_sum=float(weights.sum()),
                   curvature_first_quarter_mass=float(weights[:16].sum()),curvature_last_quarter_mass=float(weights[-16:].sum()),
                   normal_sign_flip_invariant=True,planar_curvature_fallback_uniform=True,duplicate_and_boundary_cases=True,
                   dpp=check_dpp())
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt))


if __name__=="__main__":
    main()
