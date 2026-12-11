"""Label-free scale measurements and rigid registration against the atlas."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def centered_rms_radius(xyz):
    points = np.asarray(xyz, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("Geometry must be a finite N x 3 point cloud with at least two ROIs.")
    radius = float(np.sqrt(np.mean(np.sum((points - points.mean(0))**2, axis=1))))
    if not np.isfinite(radius) or radius <= np.finfo(float).eps:
        raise ValueError("Cannot normalize a degenerate point cloud with zero spread.")
    return radius


def normalize_scale(source, target, *, mode="rms"):
    """Match centered RMS radii with one isotropic factor, preserving the centroid."""
    if mode not in {"rms", "none"}:
        raise ValueError("scale_normalization must be rms or none.")
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    source_radius = centered_rms_radius(source)
    target_radius = centered_rms_radius(target)
    factor = target_radius / source_radius if mode == "rms" else 1.
    if np.isclose(factor, 1., rtol=1e-12, atol=0.):
        factor = 1.
    center = source.mean(0)
    scaled = source.copy() if factor == 1. else (source - center) * factor + center
    return scaled, dict(
        mode=mode, method="centered_rms_radius_to_training_mean" if mode == "rms" else "disabled",
        scale_factor=float(factor), scale_applied=bool(factor != 1.),
        source_rms_radius=source_radius, reference_rms_radius=target_radius,
        scaled_rms_radius=centered_rms_radius(scaled), scale_center=center.tolist(),
        reference_center=target.mean(0).tolist(), isotropic=True,
        physical_calibration_estimated=False, unknown_truth_used=False)


def registration_poses(source,target,*,maximum=4,iterations=24):
    """48 signed PCA starts, robust rectangular-assignment ICP, no scaling."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    centered_rms_radius(source)
    centered_rms_radius(target)
    if min(np.linalg.matrix_rank(source-source.mean(0)),
           np.linalg.matrix_rank(target-target.mean(0))) < 2:
        raise ValueError("Blind 3D registration needs at least three noncollinear points.")
    if maximum < 1 or iterations < 1:
        raise ValueError("Registration candidate and iteration counts must be positive.")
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
                matched_rows,assignment=linear_sum_assignment(cost)
                matched_source=source[matched_rows]
                destination=target[assignment]
                residual=np.linalg.norm(transformed[matched_rows]-destination,axis=1)
                weight=np.minimum(1,4/np.maximum(residual,1e-8))**2
                weight/=weight.sum()
                xc,yc=(matched_source*weight[:,None]).sum(0),(destination*weight[:,None]).sum(0)
                u,_,vt=np.linalg.svd((matched_source-xc).T@(weight[:,None]*(destination-yc)))
                matrix=u@vt;offset=yc-xc@matrix
            transformed=source@matrix+offset
            cost=cdist(transformed,target)**2
            matched_rows,selected=linear_sum_assignment(cost)
            distance=np.sqrt(cost[matched_rows,selected])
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
