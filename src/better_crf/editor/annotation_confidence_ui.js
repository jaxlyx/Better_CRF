"use strict";
(() => {
  function assignedSupport(roi) {
    if(roi.lock || roi.prediction==="__unassigned__")return null;
    const index=roi.topk?.indexOf(roi.prediction) ?? -1;
    const value=index<0 ? null : roi.topk_support?.[index];
    return typeof value==="number" && Number.isFinite(value) && value>=0 && value<=1
      ? value : null;
  }
  function isAnnotation(roi) {
    return !!(roi.lock || roi.pending_action);
  }
  function visibleRois(rois, minimum=0, keepAnnotations=true) {
    return rois.filter(roi=>{
      if(isAnnotation(roi))return keepAnnotations;
      if(minimum===0)return true;
      const support=assignedSupport(roi);
      return support!==null && support>=minimum;
    });
  }
  window.crfConfidenceFilter=Object.freeze({assignedSupport,isAnnotation,visibleRois});
})();
