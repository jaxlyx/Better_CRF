/* Offline read-only transport. Samples stay float64 and are decoded per channel. */
"use strict";
(() => {
  const payload=JSON.parse(document.getElementById("crf21-snapshot-data").textContent);
  if(payload.format!=="better_crf_offline_annotation_v1")throw new Error("不支持的离线标注格式。");
  const state=payload.state, activity=payload.activity, decoded=new Map(), traces=new Map();
  function channelData(key) {
    if(!decoded.has(key)) {
      const item=activity.channels[key];
      if(item.encoding!=="float64-le-base64")throw new Error("不支持的活动编码。");
      const binary=atob(item.data), bytes=new Uint8Array(binary.length);
      for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
      if(bytes.length!==item.shape[0]*item.shape[1]*8)throw new Error("活动样本大小不一致。");
      decoded.set(key,new DataView(bytes.buffer));
    }
    return decoded.get(key);
  }
  function trace(row) {
    if(!Number.isInteger(row)||row<0||row>=state.rois.length)throw new Error("无效的 ROI 行号。");
    if(traces.has(row))return traces.get(row);
    const roi=state.rois[row], series={};
    if(activity.mapped_rows[row]) {
      for(const [key,item] of Object.entries(activity.channels)) {
        const data=channelData(key), t=item.shape[1], baseline=item.baselines[row];
        const raw=[], drr=[], validBaseline=typeof baseline==="number"&&
          Number.isFinite(baseline)&&baseline>1e-12;
        for(let i=0;i<t;i++) {
          const value=data.getFloat64((row*t+i)*8,true);
          raw.push(Number.isFinite(value)?value:null);
          const normalised=key.startsWith("ratio")&&validBaseline&&Number.isFinite(value)
            ? (value-baseline)/baseline : NaN;
          drr.push(Number.isFinite(normalised)?normalised:null);
        }
        series[key]={raw,drr,baseline,finite_count:item.finite_counts[row]};
      }
    }
    const result={row,roi_id:String(roi.roi_id),available:!!Object.keys(series).length,
      series,note:Object.keys(series).length?"":activity.meta.note||"该原始 ROI 没有匹配的活动数据。"};
    traces.set(row,result);
    return result;
  }
  async function api(path,body) {
    if(path==="/state")return state;
    if(path==="/activity/meta")return activity.meta;
    const match=/^\/activity\?row=(\d+)$/.exec(path);
    if(match)return trace(Number(match[1]));
    if(path==="/select") {
      const row=body?.row;
      if(!Number.isInteger(row)||!state.rois.some(r=>r.row===row))throw new Error("无效的 ROI 行号。");
      state.selected_row=row;
      return state;
    }
    throw new Error("这是保存时的离线查看快照；继续校正与推理请返回 Notebook 的标注网站。");
  }
  window.crfAnnotationSnapshot={api,trace,exported_utc:payload.exported_utc};
  document.body.dataset.offline="true";
  document.title="CRF 神经元标注 · 离线三维与活动";
  document.getElementById("app-title").textContent="神经元标注 · 三维与活动";
  document.getElementById("editor-mode").textContent="离线查看 · 点选 ROI 查看对应活动";
  const banner=document.getElementById("offline-banner");
  banner.hidden=false;
  banner.textContent="独立 HTML · 保存时修订 "+state.revision+" · "+
    new Date(payload.exported_utc).toLocaleString()+
    "。点选三维点或搜索原始 ROI / 身份；所有活动与行为已嵌入，关闭 Notebook 后仍可查看。";
  document.getElementById("manual-edit-panel").hidden=true;
  document.getElementById("session-actions").hidden=true;
  document.getElementById("batch-actions").hidden=true;
  if(state.pending_count>0)banner.textContent+=" 另有 "+state.pending_count+" 项暂存修改尚未推理，紫色点表示待应用。";
  document.getElementById("candidate-help").textContent=
    "候选颜色表示相对支持度，非校准正确率；人工锁定单独标明。此页保留保存时的标注结果。";
})();
