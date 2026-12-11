"""Standalone orchestration of the historical seven-stage CRF pipeline.

The numerical kernels are the original implementations. This layer supplies
portable resources, explicit configuration and label-free query adaptation.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import gc
import time
from numbers import Real
import numpy as np
import torch
from ..data import Query, arrays, read_json, write_json
from .continuous_activity import ContinuousSettings, extract_continuous, continuous_unary, set_activity_strength
from .general_activity_pairs import PairSettings, extract_pairs
from .general_activity_crf import GeneralActivityBP
from .geometric_prior_crf import GeometricWeights, position_scores, rigid_anchor_alignment
from .public_pairwise import PairwisePrior
from .joint_assignment import AssignmentProblem, local_improvement, dual_decomposition
from .assignment_blocks import improve_blocks
from .components import apply_weights
from .shared_pose import finite_pose_candidates, select_pose


@dataclass(frozen=True)
class Config21:
    version: str = '2.1'
    family: str = 'pair_spearman'
    beta: float = 16.
    activity_unary: float = 1.
    pair_strength: float = 12.
    distance: float = 1.
    ap: float = .5
    angle: float = 4.
    reject_cost: float = 8.
    neighbors: int = 24
    iterations: int = 180
    average_after: int = 120
    damping: float = .8
    local_moves: int = 200
    triple_cycles: bool = True
    multistart: bool = True
    bp360: bool = True
    blocks: bool = True
    block_size: int = 8
    block_domain: int = 8
    block_count: int = 8
    block_seconds: float = .5
    dual_iterations: int = 160
    shared_pose: bool = True
    reflection_cost: float = 25.
    translation_sd_um: float = 2.
    rotation_sd_degrees: float = 5.
    learned_weights: tuple = (1., 4., 4., 4., 1.)
    transport: bool = True
    epsilon_ratio: float = .03
    transport_iterations: int = 40
    triangle_weight: float = 0.
    tetrahedron_weight: float = 0.
    activity_clique_weight: float = 0.
    activity_clique_diagonal: bool = False
    clique_domains: int = 6
    triangles: int = 40
    tetrahedra: int = 12
    activity_triangles: int = 40
    device: str = 'auto'

    def validate(self):
        for name in ['beta','activity_unary','pair_strength','distance','ap','angle','reject_cost',
                     'damping','reflection_cost','translation_sd_um','rotation_sd_degrees','block_seconds',
                     'epsilon_ratio','triangle_weight','tetrahedron_weight','activity_clique_weight']:
            value=getattr(self,name)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<0:
                raise ValueError('Finite nonnegative value required: '+name)
        for name in ['neighbors','iterations','average_after','local_moves','block_size','block_domain',
                     'block_count','dual_iterations','transport_iterations','clique_domains','triangles',
                     'tetrahedra','activity_triangles']:
            value=getattr(self,name)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0:
                raise ValueError('Nonnegative integer required: '+name)
        if min(self.neighbors,self.iterations,self.block_size,self.block_domain,self.clique_domains)<1:
            raise ValueError('Graph, iteration and domain sizes must be positive.')
        if min(self.translation_sd_um,self.rotation_sd_degrees,self.block_seconds,self.epsilon_ratio)<=0:
            raise ValueError('Pose scales, block seconds and entropic epsilon must be positive.')
        if not isinstance(self.device,str) or (self.device not in {'auto','cpu','cuda'}
                and not (self.device.startswith('cuda:') and self.device[5:].isdigit())):
            raise ValueError('Unsupported inference device.')
        if self.version != '2.1' or not (0 <= self.average_after < self.iterations):
            raise ValueError('Invalid 2.1 inference configuration.')
        if not 0 <= self.damping < 1:
            raise ValueError('Invalid damping.')
        if self.family not in {'null','bilateral_signed','bilateral_covariance','pair_pearson',
            'pair_spearman','pair_covariance','pair_state_residual','pair_state_conditioned','pair_sign'}:
            raise ValueError('Unsupported activity pair family.')
        w=np.asarray(self.learned_weights,float)
        if w.shape!=(5,) or w[0]!=1 or np.any(w<=0) or not np.isfinite(w).all():
            raise ValueError('Five positive component weights; position must equal one.')
        if (self.triangle_weight or self.tetrahedron_weight) and (np.any(w!=1) or self.activity_clique_weight):
            raise ValueError('Geometry cliques are a separate unweighted branch; combined high-order configuration is unsupported.')
        if min(self.beta,self.activity_unary,self.pair_strength,self.distance,self.ap,self.angle,
               self.reject_cost,self.triangle_weight,self.tetrahedron_weight,
               self.activity_clique_weight)<0 or self.pair_strength<=0:
            raise ValueError('Nonnegative weights and a positive geometric pair strength required.')
        return self


def load(folder):
    folder=Path(folder)
    metadata=read_json(folder/'metadata.json')
    from ..data import sha256
    for name,digest in metadata.get('checksums',{}).items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()):raise ValueError('Resource checksum path escapes its folder.')
        if not path.is_file() or sha256(path)!=digest:raise ValueError('Resource checksum mismatch: '+name)
    return dict(folder=folder,metadata=metadata,
        prior=PairwisePrior.load(folder/'geometry'),
        positions=arrays(folder/'geometry/position_priors.npz'),
        continuous=arrays(folder/'continuous_templates.npz'),
        pairs=arrays(folder/'pair_templates.npz'),
        protocol=read_json(folder/'feature_settings.json'))


def feature_inputs(query, resource):
    """All observed pairs come from this query's simultaneous recording."""
    q=query.validate(); n=len(q.xyz)
    x=q.activity if q.activity is not None else np.full((n,4),np.nan)
    timestamps,velocity=q.time,q.velocity
    if x.shape[1]<4:
        x=np.full((n,4),np.nan);timestamps=velocity=None
    pairs,_=extract_pairs(x,timestamps=timestamps,velocity=velocity,
                         settings=PairSettings(**resource['protocol']['pair_settings']))
    f,_=extract_continuous(x,velocity,timestamps,
                         ContinuousSettings(**resource['protocol']['unary_settings']))
    unary=continuous_unary(f,resource['continuous'],q.condition,
                          ContinuousSettings(**resource['protocol']['unary_settings']))
    return dict(pairs=pairs,activity_unary=unary,continuous=f)


def build_engine(resource, xyz, anchors, observed, activity, condition, cfg, *, theta=None):
    cfg.validate()
    device=('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device=='auto' else cfg.device
    geometry=position_scores(xyz,resource['positions'])
    e=GeneralActivityBP(resource['prior'],xyz,geometry,anchors,observed,resource['pairs'],condition,
        settings=PairSettings(**resource['protocol']['pair_settings']),
        weights=GeometricWeights(pair_strength=cfg.pair_strength,distance=cfg.distance,ap=cfg.ap,
                                  angle=cfg.angle,reject_cost=cfg.reject_cost),
        neighbors=cfg.neighbors,device=device)
    e.set_family(cfg.family); e.set_strength(cfg.beta)
    set_activity_strength(e,geometry,activity,cfg.activity_unary)
    if theta is not None:
        # The historical learned profile replaces the continuous-unary coefficient.
        apply_weights(e,geometry,activity*cfg.activity_unary,theta)
    return e,geometry


def bp(e,cfg,budget=None, *, progress=None, stage="bp", span=(0., 1.)):
    budget=budget or cfg.iterations
    callback = None
    if progress is not None:
        progress(stage, span[0], current=0, total=budget)
        def callback(iteration, total):
            progress(stage, span[0]+(span[1]-span[0])*iteration/total,
                     current=iteration, total=total)
    return e.infer(max_iter=budget,average_after=(cfg.average_after if budget==cfg.iterations else budget-60),
                   damping=cfg.damping, progress_callback=callback)


def refine(problem, initial, cfg):
    return local_improvement(problem,initial,max_moves=cfg.local_moves,triple_cycles=cfg.triple_cycles)


def block_refine(problem, initial, cfg):
    y,diag=improve_blocks(problem,initial,block_size=cfg.block_size,domain_size=cfg.block_domain,
        blocks=cfg.block_count,seconds_per_block=cfg.block_seconds)
    y,local=refine(problem,y,cfg)
    return y,dict(blocks=diag,final_local=local)


def problem_from_engine(engine):
    """Audit reciprocity at float32 relative precision before canonical import.

    The historical absolute 3e-5 gate is overly strict for small, high-weight
    graphs. The kernel stays unchanged; this adapter additionally checks every
    corresponding value with atol=3e-5 plus rtol=1e-6 and records both errors.
    """
    maximum=relative=scaled=0.
    ids=torch.nonzero(engine.src<engine.dst,as_tuple=True)[0]
    for start in range(0,len(ids),64):
        index=ids[start:start+64]
        a=engine.factors[index];b=engine.factors[engine.reverse[index]].transpose(1,2)
        delta=(a-b).abs()
        maximum=max(maximum,float(delta.max().item()))
        relative=max(relative,float((delta/(1+torch.maximum(a.abs(),b.abs()))).max().item()))
        scaled=max(scaled,float((delta/(3e-5+1e-6*torch.maximum(a.abs(),b.abs()))).max().item()))
    if scaled>1.000001:raise ValueError(f'Nonreciprocal CRF factors, scaled error {scaled:g}')
    problem=AssignmentProblem.from_engine(engine,symmetry_atol=max(3e-5,maximum*1.000001))
    problem.import_audit.update(max_normalised_reverse_discrepancy=relative,
        relative_symmetry_tolerance=1e-6,absolute_floor=3e-5,max_scaled_symmetry_error=scaled)
    return problem


def weighted_stage(resource, xyz, anchors, observed, activity, condition, cfg, initial, *,
                   progress=None):
    """Exact stage-5 inference, reusable for historical regression probes."""
    started=time.perf_counter()
    if progress is not None:progress("weighted_graph", .65)
    e,g=build_engine(resource,xyz,anchors,observed,activity,condition,cfg,theta=cfg.learned_weights)
    pred,_,bp_diag,beliefs=bp(e,cfg,progress=progress,stage="weighted_bp",span=(.68,.84))
    if progress is not None:progress("weighted_refine", .84)
    p=problem_from_engine(e)
    a,da=refine(p,p.indices(pred),cfg); b,db=refine(p,initial,cfg)
    y=a if p.score(a)>=p.score(b) else b
    if cfg.blocks: y,blocks=block_refine(p,y,cfg)
    else: blocks=None
    diag=dict(BP=bp_diag,local_multistart=[da,db],integer_blocks=blocks,
              weights=list(cfg.learned_weights),original_score_parts=p.score_parts(y),
              seconds=time.perf_counter()-started)
    del e; gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return y,beliefs,p,diag


def solve(resource, query, cfg=None, *, features=None, keep_problem=False, progress=None):
    """Full pipeline, with no reference identities accepted by the solver."""
    cfg=(cfg or Config21()).validate();q=query.validate(); started=time.perf_counter()
    def report(stage, fraction, **counts):
        if progress is not None:progress(stage, fraction, **counts)
    report("prepare", .01)
    if not isinstance(resource,dict):resource=load(resource)
    physical=q.xyz.copy(); transform=None
    if q.coordinate_frame=='native':
        xyz,transform=rigid_anchor_alignment(physical,q.anchors,resource['prior'].labels,
                                             resource['positions']['position_mean'])
    else:xyz=q.xyz.copy()
    f=features or feature_inputs(q,resource)
    act=np.asarray(f['activity_unary']);observed=f['pairs']
    report("build_graph", .03)
    e,_=build_engine(resource,xyz,q.anchors,observed,act,q.condition,cfg)
    pred,_,bp_diag,beliefs=bp(e,cfg,progress=progress,stage="bp",span=(.06,.27))
    report("assignment", .27)
    p=problem_from_engine(e); base=p.indices(pred)
    diag=dict(BP=bp_diag,transform=transform,version='2.1',all_ROIs_enter_solver=True,
              unknown_truth_used=False,cross_animal_time_series_compared=False)
    y=base.copy()
    if cfg.multistart:
        starts=[('BP180',base)]
        if cfg.bp360:
            pred360,_,d360,_=bp(e,cfg,360,progress=progress,stage="bp360",span=(.29,.43))
            starts.append(('BP360',p.indices(pred360)))
            diag['BP360']=d360
        starts.append(('unary',p.linear_assignment()[0]))
        choices=[];ds=[]
        for index,(name,start) in enumerate(starts):
            report("local_refine", .44+.05*index/len(starts), current=index, total=len(starts))
            z,d=refine(p,start,cfg);choices.append(z);ds.append(dict(start=name,**d))
        y=choices[int(np.argmax([p.score(z) for z in choices]))];diag['local_multistart']=ds
    if cfg.blocks:
        report("blocks", .50)
        by,bd=block_refine(p,y,cfg);diag['stage2_blocks']=bd
    else:by=y.copy()
    if cfg.dual_iterations:
        report("dual", .54)
        dy,dd=dual_decomposition(p,y,iterations=cfg.dual_iterations,device=str(e.device))
        dy,ld=refine(p,dy,cfg);diag['stage2_dual']=dict(dual=dd,final_local=ld)
        y=dy if p.score(dy)>p.score(by) else by
    else:y=by
    diag['stage2_score']=p.score(y)
    del e,p;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    if cfg.shared_pose and len(q.anchors)>=4:
        report("pose", .58)
        raw=dict(xyz=xyz,physical_xyz=physical,anchor_rows=np.array(list(q.anchors)),
                 anchor_names=np.array(list(q.anchors.values())))
        try:
            poses=finite_pose_candidates(raw,resource['prior'].labels,resource['positions']['position_mean'],
                translation_sd_um=cfg.translation_sd_um,rotation_sd_degrees=cfg.rotation_sd_degrees,
                reflection_cost=cfg.reflection_cost)
        except ValueError:poses=[dict(name='baseline',xyz=xyz,prior_cost=0.)]
        candidates=[]
        for index,pose in enumerate(poses):
            report("pose", .58+.05*index/len(poses), current=index, total=len(poses))
            e,_=build_engine(resource,pose['xyz'],q.anchors,observed,act,q.condition,cfg)
            p=problem_from_engine(e)
            if pose['name']=='baseline':z=y.copy();d=None
            else:
                pp,_,d,_=bp(e,cfg)
                a,_=refine(p,p.indices(pp),cfg);b,_=refine(p,y,cfg)
                z=a if p.score(a)>=p.score(b) else b
            candidates.append(dict(**pose,joint_score=p.score(z),assignment=z,BP=d))
            del e,p
            if torch.cuda.is_available():torch.cuda.empty_cache()
        chosen=select_pose(candidates);y=candidates[chosen]['assignment'];xyz=candidates[chosen]['xyz']
        diag['shared_pose']=dict(selected=chosen,candidates=[{k:v for k,v in c.items()
            if k not in {'xyz','assignment'}} for c in candidates])
    else:diag['shared_pose']=dict(selected=0,reason='disabled or fewer than four declared anchors; supplied orientation retained')
    # Sparse geometry is an alternative branch, as in the historical experiments.
    geometry_selected=False
    if cfg.triangle_weight or cfg.tetrahedron_weight:
        report("geometry_cliques", .64)
        from .higher_order import ShapeTemplate, restricted_domains, geometry_tables, refine_cliques
        cloud=arrays(resource['folder']/'training_clouds.npz')
        template=ShapeTemplate(cloud['clouds'],orientation_valid=cloud['orientation_valid'])
        e,_=build_engine(resource,xyz,q.anchors,observed,act,q.condition,cfg)
        p=problem_from_engine(e);domains=restricted_domains(p,y,top=cfg.clique_domains)
        cliques=geometry_tables(template,xyz,domains,triangles=cfg.triangles,tetrahedra=cfg.tetrahedra)
        gy,gd=refine_cliques(p,cliques,domains,y,dict(triangle=cfg.triangle_weight,tetrahedron=cfg.tetrahedron_weight))
        diag['geometry_clique_branch']=dict(diagnostics=gd,prediction=p.names(gy),
            branch_used_for_final=tuple(cfg.learned_weights)==(1.,)*5)
        if tuple(cfg.learned_weights)==(1.,)*5:y=gy;geometry_selected=True
        del e,p
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if geometry_selected:
        e,_=build_engine(resource,xyz,q.anchors,observed,act,q.condition,cfg)
        _,_,_,beliefs=bp(e,cfg,progress=progress,stage="final_bp",span=(.68,.84))
        p=problem_from_engine(e);del e
        weighted=dict(enabled=False,reason='alternative geometry-clique branch selected')
    else:
        y,beliefs,p,weighted=weighted_stage(resource,xyz,q.anchors,observed,act,q.condition,cfg,y,
                                          progress=progress)
    diag['learned_weights']=weighted
    if cfg.transport and not geometry_selected:
        report("transport", .90)
        from .entropic_matching import entropic_graph_matching
        y,soft,td=entropic_graph_matching(p,y,epsilon_ratio=cfg.epsilon_ratio,
            iterations=cfg.transport_iterations,device=('cuda' if cfg.device=='auto' and torch.cuda.is_available() else 'cpu')
            if cfg.device=='auto' else cfg.device)
        diag['transport']=td
    if cfg.activity_clique_weight and not geometry_selected:
        report("activity_cliques", .95)
        from .activity_cliques import ActivityGroupTemplate,activity_group_tables
        from .higher_order import restricted_domains,refine_cliques
        path=resource['folder']/'activity_group_training.npz'
        if not path.exists():raise ValueError('This resource has no activity-clique training observations.')
        a=arrays(path);template=ActivityGroupTemplate.__new__(ActivityGroupTemplate)
        template.labels=list(p.labels[:-1]);template.k=p.unknown;template.metric=1;template.minimum=5
        template.condition_shrinkage=5.;template.clip_score=3.;template.cache={}
        template.values=a['values'];template.measurement=a['measurement'];template.conditions=list(a['conditions'])
        template.null_covariance=a['null_covariance'];template.null=(a['null_mean'],a['null_precision'],float(a['null_logdet']))
        domains=restricted_domains(p,y,top=cfg.clique_domains)
        cliques=activity_group_tables(template,observed,domains,q.condition,
            maximum=cfg.activity_triangles,diagonal=cfg.activity_clique_diagonal)
        y,ad=refine_cliques(p,cliques,domains,y,dict(activity_triangle=cfg.activity_clique_weight))
        diag['activity_cliques']=ad
        diag['final_augmented_score']=ad['final_score']
    report("candidate_scores", .97)
    p.validate(y)
    fields=p.fields(y);prediction=np.asarray(p.names(y),str)
    # Assigned identity first; remaining identities ordered by final conditional field.
    ranking=np.empty((p.n,p.k),dtype=f'<U{max(map(len,p.labels))}')
    for i in range(p.n):
        order=np.argsort(np.where(p.allowed[i],fields[i],-np.inf))[::-1]
        ranking[i]=np.asarray(p.labels)[np.r_[y[i],order[order!=y[i]]]]
    mahal=np.zeros(p.n);good=np.flatnonzero(y<p.unknown)
    residual=xyz[good]-resource['positions']['position_mean'][y[good]]
    mahal[good]=np.einsum('ni,nij,nj->n',residual,resource['positions']['position_precision'][y[good]],residual)
    from .structured_confidence import full_score_confidence_features
    confidence=full_score_confidence_features(p,y,position_mahalanobis=mahal,baseline_assignment=base)
    report("finalize", .99)
    diag.update(final_score_parts=p.score_parts(y),seconds=time.perf_counter()-started,
        global_optimality_proved=False,ranking='assigned first, then final conditional-field scores',
        confidence_score_is_CRF_probability=False,
        confidence_features_scope='base pairwise objective; clique terms are not included in these confidence contrasts'
            if geometry_selected or cfg.activity_clique_weight else 'complete pairwise objective')
    acceleration = getattr(p, "_move_cuda", None)
    diag["runtime_acceleration"] = dict(
        move_backend=str(p.move_backend),
        cuda_move_calls=acceleration.calls if acceleration is not None else 0,
        cuda_move_seconds=acceleration.seconds if acceleration is not None else 0.,
        cpu_fallback=getattr(p, "_move_cuda_fallback", None),
        all_candidates_and_stages_retained=True, move_arithmetic="float64")
    if geometry_selected:
        diag['final_augmented_score']=gd['final_score']
    out=dict(prediction=prediction,states=y,ranking=ranking,labels=np.asarray(p.labels,str),beliefs=beliefs,fields=fields,xyz=xyz,
             diagnostics=diag,confidence_features=confidence,baseline_states=base)
    if keep_problem:out['problem']=p
    return out
