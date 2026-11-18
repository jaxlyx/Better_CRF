"""Deterministic signatures used by saved annotation sessions."""
import hashlib
import json
import numpy as np

def model_signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def array_fingerprint(array):
    a=np.asarray(array)
    if a.dtype.kind=='O':a=a.astype(str)
    h=hashlib.sha256();h.update(str((a.dtype.str,a.shape)).encode());h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def query_fingerprint(query):
    payload={name:array_fingerprint(getattr(query,name)) if getattr(query,name) is not None else None
             for name in ['xyz','roi_id','activity','time','velocity','volume_id']}
    payload.update(anchors=sorted(query.anchors.items()),condition=query.condition,
                   frame=query.coordinate_frame,unit=query.coordinate_unit)
    return model_signature(payload)
