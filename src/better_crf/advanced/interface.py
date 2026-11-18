"""Versioned user inference, portable annotation export and blind pose handling."""
from __future__ import annotations
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np,pandas as pd
from ..data import load_query,read_json,write_json,sha256
from .engine import Config21,load,solve,feature_inputs


def compatibility_geometry(resource):
    p=resource['positions'];a=resource['prior'].arrays
    return dict(labels=np.asarray(resource['prior'].labels),mean=p['position_mean'],
        position_precision=p['position_precision'],covariance=p['position_cov_predictive'],
        position_count=p['position_count'],position_logdet=p['position_logdet'],
        distance_mean=a['distance_mean'],distance_sd=np.sqrt(a['distance_var_predictive']),
        pair_count=a['pair_count'],direction_mean=a['direction_mean'],
        order_probability=a['order_probability'],backend='advanced21')


def export(result,query,folder,resource_folder,config,*,pose_info=None,input_file=None):
    query=query.validate()
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    score=result['confidence_features']['normalised_full_score_margin']
    frame=pd.DataFrame(dict(row=np.arange(len(query.xyz)),roi_id=query.roi_id,
        prediction=result['prediction'],score=score,confidence=np.nan,
        given_anchor=[i in query.anchors for i in range(len(query.xyz))],
        AP=result['xyz'][:,0],DV=result['xyz'][:,1],LR=result['xyz'][:,2]))
    calibration_status='uncalibrated after model/source refit; margins are not probability'
    calpath=Path(resource_folder)/'calibration21.json'
    if calpath.exists():
        calibration=read_json(calpath)
        regime='with_activity' if query.activity is not None else 'geometry_only'
        metadata=read_json(Path(resource_folder)/'metadata.json')
        matched=(calibration.get('config')==json_compatible(asdict(config)) and
                 calibration.get('resource_signature')==metadata.get('signature'))
        activity_supported=False
        if query.activity is not None:
            settings=Path(resource_folder)/'feature_settings.json'
            minimum=read_json(settings)['unary_settings']['min_valid'] if settings.exists() else 100
            finite=np.isfinite(query.activity);rows=np.flatnonzero(finite.sum(1)>=minimum)
            if len(rows):
                values=np.where(finite[rows],query.activity[rows],np.nan)
                activity_supported=bool(np.any(np.nanvar(values,axis=1)>0))
        domain=(len(query.anchors)>=4 and query.coordinate_unit=='um'
                and not (config.triangle_weight or config.tetrahedron_weight or config.activity_clique_weight)
                and regime in calibration.get('strata',{}) and
                (regime=='geometry_only' or (query.velocity is not None and query.time is not None
                 and activity_supported and query.condition.startswith('free_'))))
        if matched and domain:
            from .structured_confidence import calibrated_probability
            features=pd.DataFrame(result['confidence_features'])
            frame['confidence']=calibrated_probability(features,calibration['strata'][regime])
            calibration_status='animal-held-out empirical '+regime+' calibration; not a CRF posterior'
    for j in range(5):frame['candidate_'+str(j+1)]=result['ranking'][:,j] if j<result['ranking'].shape[1] else ''
    frame.to_csv(folder/'annotations.csv',index=False,encoding='utf-8-sig')
    payload={}
    for key,series in frame.items():
        value=series.to_numpy();payload[key]=value.astype(str) if value.dtype.kind=='O' else value
    np.savez_compressed(folder/'annotations.npz',**payload,beliefs=result['beliefs'],states=result['states'])
    np.savez_compressed(folder/'full_ranking.npz',ranking=np.asarray(result['ranking'],str),
                        roi_id=(query.roi_id.astype(str) if query.roi_id.dtype.kind=='O' else query.roi_id),
                        fields=result['fields'],labels=np.asarray(result.get('labels',np.array([],str)),str))
    np.savez_compressed(folder/'confidence_features.npz',**result['confidence_features'])
    save=dict(version='2.1',input_file=str(input_file) if input_file else None,resource_folder=str(resource_folder),
        config=asdict(config),diagnostics=result['diagnostics'],pose_hypotheses=pose_info,
        calibration_status=calibration_status,
        prediction_is_ground_truth=False,coordinate_order=['AP','DV','LR'],
        resource_metadata_sha256=sha256(Path(resource_folder)/'metadata.json'))
    write_json(folder/'inference.json',save)
    return frame,result


def json_compatible(value):
    import json
    def numeric(item):
        if isinstance(item,np.generic):return item.item()
        if isinstance(item,np.ndarray):return item.tolist()
        raise TypeError('Unsupported configuration value: '+type(item).__name__)
    return json.loads(json.dumps(value,default=numeric))


def predict_file(input_file,resource_folder,output_folder,*,file_type='auto',anchors=None,
                 activity_file=None,config=None,coordinate_frame=None,registration='auto'):
    resource_folder=Path(resource_folder);res=load(resource_folder)
    cfg=config or Config21(**read_json(resource_folder/'config.json'))
    if isinstance(cfg,dict):cfg=Config21(**cfg)
    if not isinstance(cfg,Config21):raise TypeError('A 2.1 resource requires Config21, not the former Config.')
    query=load_query(input_file,file_type=file_type,anchors=anchors,activity_file=activity_file,
                     coordinate_frame=coordinate_frame)
    folder=Path(output_folder);folder.mkdir(parents=True,exist_ok=True)
    pose_info=None
    if query.coordinate_frame=='native' and (registration=='blind' or (registration=='auto' and len(query.anchors)<4)):
        if query.anchors:raise ValueError('A partially anchored native query needs at least four noncoplanar declared anchors.')
        from ..geometry import registration_poses
        poses=registration_poses(query.xyz,res['positions']['position_mean'])
        f=feature_inputs(query,res);results=[]
        for pose in poses:
            q=replace(query,xyz=pose['xyz'],coordinate_frame='AP_DV_LR')
            results.append(solve(res,q,cfg,features=f))
        values=[r['diagnostics'].get('final_augmented_score',r['diagnostics']['final_score_parts']['total']) for r in results]
        chosen=int(np.argmax(values));result=results[chosen]
        pose_info=dict(selected=chosen,joint_scores=values,orientation_verified=False,
                       method='fixed blind rigid candidates selected by model score; no scale fit')
        np.savez_compressed(folder/'pose_hypotheses.npz',
            **{f'pose_{i}_xyz':r['xyz'] for i,r in enumerate(results)},
            **{f'pose_{i}_prediction':r['prediction'] for i,r in enumerate(results)})
    else:
        result=solve(res,query,cfg)
    return export(result,query,folder,resource_folder,cfg,pose_info=pose_info,input_file=input_file)
