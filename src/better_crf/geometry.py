"""Blind rigid registration, without identity labels or scale fitting."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def registration_poses(source,target,*,maximum=4,iterations=24):
    """48 signed PCA starts, robust rectangular-assignment ICP, no scaling."""
    _,_,sx=np.linalg.svd(source-source.mean(0),full_matrices=False)
    _,_,tx=np.linalg.svd(target-target.mean(0),full_matrices=False)
    proposals=[]
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            p=np.zeros((3,3));p[np.arange(3),permutation]=signs
            matrix=sx.T@p@tx;offset=target.mean(0)-source.mean(0)@matrix
            for _ in range(iterations):
                transformed=source@matrix+offset
                cost=cdist(transformed,target)**2
                assignment=linear_sum_assignment(cost)[1]
                destination=target[assignment]
                residual=np.linalg.norm(transformed-destination,axis=1)
                weight=np.minimum(1,4/np.maximum(residual,1e-8))**2
                weight/=weight.sum()
                xc,yc=(source*weight[:,None]).sum(0),(destination*weight[:,None]).sum(0)
                u,_,vt=np.linalg.svd((source-xc).T@(weight[:,None]*(destination-yc)))
                matrix=u@vt;offset=yc-xc@matrix
            transformed=source@matrix+offset
            cost=cdist(transformed,target)**2
            selected=linear_sum_assignment(cost)[1]
            distance=np.sqrt(cost[np.arange(len(source)),selected])
            proposals.append(dict(xyz=transformed,matrix=matrix,offset=offset,
                cost=float(np.minimum(distance**2,144).mean()),
                determinant=float(np.linalg.det(matrix)),median_distance_um=float(np.median(distance))))
    result=[]
    # Preserve handedness modes explicitly in the displayed alternatives.
    order=sorted(proposals,key=lambda a:a['cost'])
    for handedness in [1,-1]:
        subset=[a for a in order if a['determinant']*handedness>0]
        if subset:
            result.append(subset[0])
    for p in order:
        if all(np.sqrt(np.mean(np.sum((p['xyz']-q['xyz'])**2,axis=1)))>2 for q in result):
            result.append(p)
        if len(result)>=maximum:
            break
    return sorted(result,key=lambda a:a['cost'])[:maximum]
