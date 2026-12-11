"""Shared live/offline annotation page and bundled browser clients."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CRF 2.1 神经元身份校正</title>
<style>
:root{font:14px/1.45 system-ui,"Microsoft YaHei",sans-serif;color:#223047;background:#edf1f6}
*{box-sizing:border-box}[hidden]{display:none!important}
html{height:100%;overflow:hidden}body{margin:0;height:100vh;height:100dvh;overflow:hidden;
  display:grid;grid-template-rows:auto minmax(0,1fr)}
header{padding:8px 16px;background:#12263d;color:white;display:flex;gap:16px;align-items:baseline}
h1{font-size:20px;margin:0}h2{font-size:16px;margin:14px 0 6px}
#layout{display:grid;grid-template-columns:minmax(0,1fr) 350px;min-height:0;height:100%;overflow:hidden}
#main{padding:8px;min-width:0;min-height:0;display:flex;flex-direction:column;gap:8px;overflow:hidden}
#cloud-panel{flex:1.08 1 0;min-height:0;display:flex;flex-direction:column}
#plot{flex:1 1 0;height:0;min-height:0;background:white;border-radius:8px;overflow:hidden}
aside{background:white;border-left:1px solid #dbe1e9;min-height:0;display:flex;flex-direction:column;overflow:hidden}
#sidebar-scroll{flex:1;min-height:0;min-width:0;overflow-y:auto;overflow-x:hidden;
  padding:10px 12px;overscroll-behavior:contain;overflow-wrap:anywhere}
#sidebar-scroll>h2:first-child{margin-top:0}
#batch-actions{flex:none;padding:9px 12px;background:#eef2ff;border-top:1px solid #c7d2fe}
#batch-actions .row{margin:5px 0 0}#pending-summary{font-size:12px;color:#4338a2}
#pending-summary[data-pending="true"]{font-weight:650}
#cloud-toolbar{flex:none;font-size:12px;margin:3px 0 5px;gap:8px}
#cloud-toolbar button{font-size:12px;padding:4px 6px}
#confidence-toolbar{flex:none;font-size:12px;margin:0 0 3px;gap:7px}
#confidence-threshold{flex:none;max-width:160px;padding:3px 5px}
#confidence-reset{font-size:12px;padding:3px 6px}
#confidence-help{flex:none;margin:0 0 4px}
#cloud-key{position:relative}#cloud-key summary{cursor:pointer;color:#52657d}
#cloud-key .key-content{position:absolute;right:0;top:25px;background:white;padding:8px;
  box-shadow:0 3px 16px #12263d33;border:1px solid #dbe1e9;border-radius:6px;z-index:5;width:200px}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:6px 0}
button,input,select{font:inherit;border:1px solid #c5cfdb;border-radius:4px;padding:5px 7px}
button{cursor:pointer;background:#f4f7fb}button.primary{background:#2563eb;color:white;border-color:#2563eb}
button:disabled,select:disabled{opacity:.45;cursor:wait}select{max-width:100%;flex:1}
.hint{font-size:12px;color:#66758c}.badge{display:inline-block;border-radius:4px;padding:2px 5px;margin:2px;font-size:12px;background:#edf2f8}
#status{flex:none;padding:5px 9px;background:white;border-radius:6px;white-space:normal;font-size:12px}
#message{flex:none;max-height:42px;overflow:auto;color:#1c6348;font-size:12px}
#message:empty{display:none}#message.error{color:#b42318}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:5px 4px;border-bottom:1px solid #e6ebf1;text-align:left}
tr.selected{background:#eef4ff}tr.clickable{cursor:pointer}
pre{font-size:12px;white-space:pre-wrap;word-break:break-all;margin:6px 0}
#candidate-list{display:grid;gap:6px}
#candidate-list button{position:relative;overflow:hidden;display:flex;justify-content:space-between;
  align-items:center;gap:12px;width:100%;font-size:13px;padding:8px 10px;text-align:left}
.candidate-name{font-weight:600}.candidate-support{font-variant-numeric:tabular-nums}
.candidate-meter{position:absolute;left:0;bottom:0;height:3px;background:currentColor;opacity:.5}
.support-legend{display:inline-block;width:90px;height:9px;border-radius:3px;
  background:linear-gradient(to right,#f5f8ff,#1e40af);vertical-align:middle;margin:0 6px}
.wide{width:100%}
#inference-feedback{flex:none;padding:5px 9px;margin:4px 0;background:#f0f6ff;border:1px solid #c7dbfc;
  border-radius:6px}
#inference-feedback[hidden]{display:none}
#inference-feedback[data-status="failed"]{background:#fff3f1;border-color:#f0b6ae}
#inference-feedback[data-status="completed"]{background:#edf8f1;border-color:#b4dfc4}
#inference-progress{display:block;width:100%;height:16px;accent-color:#2563eb;margin:4px 0}
#inference-feedback[data-status="failed"] #inference-progress{accent-color:#b42318}
#inference-feedback[data-status="completed"] #inference-progress{accent-color:#218253}
#inference-feedback[data-status="completed"]{display:grid;grid-template-columns:minmax(0,1fr) 95px;gap:2px 8px}
#inference-feedback[data-status="completed"] .row{margin:0}
#inference-feedback[data-status="completed"] #inference-progress{height:10px;align-self:center;margin:0}
#inference-feedback[data-status="completed"]>.hint{display:none}
#inference-stage{font-weight:600}#inference-percent{font-variant-numeric:tabular-nums;margin-left:auto}
#activity-panel{flex:1 1 0;min-height:0;display:flex;flex-direction:column;background:white;
  border-radius:8px;padding:6px 10px;overflow:hidden}
#activity-panel h2{flex:none;margin:0;font-size:14px}
#activity-plot{flex:1 1 0;height:0;min-height:0;width:100%;overflow:hidden}
#activity-panel .row{flex:none;gap:5px;margin:3px 0;font-size:12px}
#activity-panel select{flex:none;max-width:205px;padding:3px 5px}
#activity-panel button{font-size:12px;padding:3px 6px}
#activity-status{flex:none;white-space:normal;margin:2px 0;font-size:11px}
#activity-panel>details{flex:none;font-size:11px}
#activity-source{max-height:150px;overflow:auto}
#behavior-legend{flex:none;display:flex;gap:8px;flex-wrap:wrap;font-size:12px;font-weight:650;color:#1e293b}
#behavior-legend>span{padding:1px 5px;border:1px solid #cbd5e1;border-radius:4px;background:#f8fafc}
.swatch{display:inline-block;width:12px;height:12px;margin-right:4px;border:1px solid #33415544;border-radius:2px}
#knowledge-panel{padding:10px 12px;background:#f0f7f5;border:1px solid #c9ded6;border-radius:7px;margin:12px 0}
#knowledge-panel h2{margin:0 0 7px}#knowledge-summary{margin:7px 0;font-size:14px;overflow-wrap:anywhere}
#knowledge-sources{padding-left:18px;font-size:12px}#knowledge-sources a{color:#1b5c81}
#knowledge-identity{font-weight:650}#knowledge-candidate{width:100%;font-size:13px}
@media(max-width:1100px){#layout{grid-template-columns:minmax(0,1fr) 310px}
  header h1{font-size:17px}#cloud-toolbar{gap:5px}#editor-mode{font-size:11px}}
@media(max-width:760px){#layout{grid-template-columns:minmax(0,1fr) 275px}
  #sidebar-scroll{padding:7px}header{gap:7px;padding:6px 9px}#editor-mode{display:none}
  #main{padding:5px;gap:5px}#activity-panel select{max-width:150px}}
@media(max-width:560px){html,body{overflow:auto;height:auto;min-height:100vh}
  #layout{grid-template-columns:1fr;height:auto;overflow:visible}
  #main{height:calc(100dvh - 40px);min-height:520px}aside{height:75dvh;min-height:450px;border-left:0}}
</style></head><body>
<header><h1 id="app-title">CRF 2.1 · 神经元身份校正</h1><span id="editor-mode" class="hint" style="color:#c3d5e9">选择 ROI → 暂存多个身份 → 统一推理</span></header>
<div id="layout"><main id="main">
  <div id="offline-banner" class="hint" hidden style="padding:10px;background:#e7f3ee;border-radius:6px;margin-bottom:8px"></div>
  <section id="cloud-panel" aria-label="三维神经元分布">
  <div id="status" role="status">正在载入初始推断…</div>
  <section id="inference-feedback" hidden aria-label="重新推理进度">
    <div class="row" aria-live="polite"><span id="inference-stage"></span><span id="inference-percent"></span></div>
    <progress id="inference-progress" max="100" aria-label="CRF 计算阶段进度"></progress>
    <div id="inference-detail" class="hint"></div>
    <div class="hint">按已完成计算阶段与 BP 迭代显示；百分比不代表预计剩余时间。</div>
  </section>
  <div class="row" id="cloud-toolbar">
    <label><input id="show-labels" type="checkbox" checked> 显示身份文字</label>
    <label><input id="show-rois" type="checkbox"> 显示 ROI 编号</label>
    <label><input id="focus-cloud" type="checkbox" checked> 聚焦主体</label>
    <button id="reset-camera">重置视角</button>
    <label for="point-size">点大小 <span id="point-size-value">6</span></label>
    <input id="point-size" type="range" min="3" max="10" step=".5" value="6" aria-label="点云点大小" style="width:80px;padding:0">
    <details id="cloud-key"><summary>图例</summary><div class="key-content">
    <span class="badge" style="color:#176844">绿色：模型预测</span>
    <span class="badge" style="color:#2563eb">蓝色菱形：原姿势锚点</span>
    <span class="badge" style="color:#be3740">红色菱形：人工锁定</span>
    <span class="badge" style="color:#a26300">橙色：本次改变</span>
    <span class="badge" style="color:#7c3aed">紫色方块：待应用标注</span>
    </div></details>
  </div>
  <div class="row" id="confidence-toolbar" aria-label="置信度显示筛选">
    <label for="confidence-threshold">置信度筛选 · 当前身份相对支持度</label>
    <select id="confidence-threshold" aria-describedby="confidence-help">
      <option value="0">全部（不设阈值）</option>
      <option value="0.2">≥ 20%</option><option value="0.4">≥ 40%</option>
      <option value="0.5">≥ 50%</option><option value="0.6">≥ 60%</option>
      <option value="0.7">≥ 70%</option><option value="0.8">≥ 80%</option>
      <option value="0.9">≥ 90%</option><option value="0.95">≥ 95%</option>
      <option value="0.99">≥ 99%</option><option value="1">100%</option>
    </select>
    <label><input id="confidence-keep-annotations" type="checkbox" checked> 保留锚点 / 人工 / 暂存</label>
    <button id="confidence-reset">显示全部</button>
    <span id="confidence-count" role="status" aria-live="polite"></span>
  </div>
  <p class="hint" id="confidence-help">相对支持度未经正确率校准，≥ 90% 不代表识别正确率 ≥ 90%。
    锚点、人工锁定与暂存标注按复选框单独保留；未分配或无有效支持度的预测仅在“全部”中显示。</p>
  <div id="plot"></div>
  </section>
  <section id="activity-panel" aria-label="所选神经元活动与行为">
    <h2 id="activity-title">所选神经元 · ratio 与行为</h2>
    <div class="row">
      <label for="activity-channel">信号</label><select id="activity-channel"></select>
      <label for="activity-metric">显示</label><select id="activity-metric">
        <option value="drr">ΔR/R₀（ratio 的 P20 基线）</option><option value="raw">原始数值</option>
      </select>
      <label for="activity-smooth">平滑</label><select id="activity-smooth">
        <option value="1">关闭</option><option value="5">5 点均值</option><option value="11">11 点均值</option>
      </select>
      <label><input type="checkbox" id="activity-shading" checked> 行为背景</label>
      <button id="activity-export">导出所选曲线 CSV</button>
    </div>
    <div id="activity-status" class="hint" role="status">正在读取活动来源…</div>
    <div id="behavior-legend"></div><div id="activity-plot"></div>
    <details><summary class="hint">信号、行为与时间轴来源</summary><pre id="activity-source"></pre></details>
  </section>
  <div id="message" role="alert"></div>
</main><aside><div id="sidebar-scroll">
  <h2>选择神经元</h2>
  <div class="row"><label for="row">ROI 行号</label><input id="row" type="number" min="0" step="1" style="width:90px"><button id="select-row">选择</button></div>
  <input id="roi-search" class="wide" placeholder="按原始 ROI ID 或预测身份搜索">
  <select id="roi-select" class="wide" size="3"></select>
  <pre id="details">点击三维点或在列表中选择。</pre>
  <section id="manual-edit-panel">
  <h2>人工硬约束</h2>
  <input id="identity-search" class="wide" placeholder="筛选神经元身份，例如 AVA">
  <select id="identity" class="wide" aria-label="人工指定身份"></select>
  <div class="row"><button id="lock" class="primary">暂存此身份</button><button id="unlock">暂存解除约束</button>
  <button id="clear">暂存清空</button></div>
  <p class="hint">逐个选择 ROI 并暂存，最后统一推理。暂存期间候选得分来自上次推断；姿势锚点固定。</p>
  </section>
  <h2>Top5 · 相对支持度</h2>
  <div class="hint">低 <span class="support-legend" aria-hidden="true"></span> 高</div>
  <div id="candidate-list" class="row" aria-label="Top5 候选身份与相对支持度"></div>
  <div id="candidate-other" class="hint"></div>
  <p id="candidate-help" class="hint">百分比由全部可选身份（含未分配）的局部条件得分归一化，非校准正确率。
    当前全局分配仍排第一，支持度未必最高。点击候选可选择身份。</p>
  <section id="knowledge-panel" aria-label="神经元基础知识">
  <h2>神经元基础知识</h2>
  <label for="knowledge-candidate" class="hint">查看当前身份或候选资料</label>
  <select id="knowledge-candidate" aria-label="仅查看神经元知识"></select>
  <div><span id="knowledge-identity"></span> <span id="knowledge-context" class="badge"></span></div>
  <p id="knowledge-summary" aria-live="polite"></p>
  <div class="hint">上/下：化学连接前两位</div>
  <details><summary class="hint">资料来源与连接选取规则</summary>
    <p id="knowledge-evidence" class="hint"></p>
    <p id="knowledge-method" class="hint"></p>
    <ul id="knowledge-sources"></ul>
    <p class="hint">文献预期用于人工核对；符合预期本身不能确认身份，核对资料不改变模型得分。</p>
  </details>
  </section>
  <h2>约束记录（含暂存）</h2>
  <table><thead><tr><th>行 / ROI</th><th>身份</th><th>来源</th></tr></thead><tbody id="constraints"></tbody></table>
  <section id="session-actions">
  <h2>保存与恢复</h2>
  <input id="session-file" class="wide" value="interactive_session.json" aria-label="会话文件">
  <div class="row"><button id="save">保存 JSON / CSV / NPZ</button><button id="load">恢复会话</button></div>
  <p id="output-path" class="hint"></p>
  </section>
  <details><summary class="hint">输入与模型</summary><pre id="provenance"></pre></details>
</div><section id="batch-actions" aria-label="批量标注与推理">
  <div id="pending-summary" role="status">没有待应用的修改</div>
  <div class="row"><button id="infer" class="primary">重新推理</button><button id="discard-pending">撤销暂存</button></div>
</section></aside></div>
<script>__PLOTLY_JS__</script>
<script id="crf21-confidence-app">__CONFIDENCE_UI_JS__</script>
<script id="crf21-activity-app">__ACTIVITY_UI_JS__</script>
<script id="crf21-feedback-app">__FEEDBACK_UI_JS__</script>
<script id="crf21-knowledge-data" type="application/json">__KNOWLEDGE_JSON__</script>
<script id="crf21-knowledge-app">__KNOWLEDGE_UI_JS__</script>
<script id="crf21-editor-app">
"use strict";
(() => {
  const el = id => document.getElementById(id);
  let state = null, selected = null, busy = false, wired = false;
  let drawPromise = Promise.resolve();
  let camera = {eye:{x:0,y:-2.4,z:.35},up:{x:0,y:0,z:1},projection:{type:"orthographic"}};
  const controls = ["lock","unlock","infer","clear","save","load","select-row","identity",
                    "identity-search","roi-select","row","roi-search","discard-pending",
                    "confidence-threshold","confidence-keep-annotations","confidence-reset"];
  function message(text, error=false) {
    el("message").textContent = text;
    el("message").className = error ? "error" : "";
  }
  function selectedRoi() { return state && state.rois.find(r => r.row === selected); }
  function setBusy(value) {
    busy = value;
    for (const id of controls) el(id).disabled = value || !state;
    for (const button of el("candidate-list").children) {
      const name=button.dataset.identity;
      button.disabled=!!window.crfAnnotationSnapshot || value || !state || name==="__unassigned__" ||
        (state.pending_constraints||state.constraints).some(c=>c.identity===name&&c.row!==selected);
    }
    if (state && !value) {
      const r = selectedRoi();
      el("lock").disabled = !r || r.lock === "pose_anchor" || !el("identity").value;
      el("unlock").disabled = !r || !(state.pending_constraints||state.constraints).some(
        c=>c.row===selected&&c.source==="manual");
      el("clear").disabled = !(state.pending_constraints||state.constraints).some(c => c.source === "manual");
      el("discard-pending").disabled = !(state.pending_count>0);
    }
  }
  async function api(path, body) {
    if (window.crfAnnotationSnapshot) return window.crfAnnotationSnapshot.api(path, body);
    const options = body === undefined ? {method:"GET"} :
      {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)};
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
  }
  const activityPanel = window.createActivityPanel({el, api, selectedRoi,
    getSessionId:()=>state?.session_id});
  const inferenceFeedback = window.createInferenceFeedback({el, api});
  const supportDisplay = window.crfCandidateSupport;
  const confidenceFilter = window.crfConfidenceFilter;
  const knowledgePanel = window.createNeuronKnowledgePanel({el});
  function visibleRois() {
    return confidenceFilter.visibleRois(state.rois,Number(el("confidence-threshold").value),
      el("confidence-keep-annotations").checked);
  }
  function supportText(roi) {
    if(roi.lock)return roi.lock==="pose_anchor" ? "姿势锚点（无模型支持度）" : "人工锁定（无模型支持度）";
    if(roi.prediction==="__unassigned__")return "未分配";
    const support=confidenceFilter.assignedSupport(roi);
    return support===null ? "无有效支持度" : supportDisplay.percent(support);
  }
  function updateVisibility() {
    const visible=visibleRois(), annotations=visible.filter(confidenceFilter.isAnnotation).length;
    const unassigned=visible.filter(roi=>!confidenceFilter.isAnnotation(roi) &&
      roi.prediction==="__unassigned__").length;
    if(!visible.some(roi=>roi.row===selected))selected=null;
    el("confidence-count").textContent="显示 "+visible.length+" / "+state.rois.length+
      "（自动预测 "+visible.filter(roi=>!confidenceFilter.isAnnotation(roi) &&
        roi.prediction!=="__unassigned__").length+"，标注 "+annotations+
      (unassigned ? "，未分配 "+unassigned : "")+"）";
  }
  function summary() {
    return "ROI：" + state.n_rois + "   人工约束：" +
      state.constraints.filter(c => c.source === "manual").length +
      "   本次改变：" + state.changed_predictions + "   相对初始改变：" + state.changed_from_initial +
      "   耗时：" + Number(state.inference_seconds).toFixed(2) + " 秒   修订：" + state.revision +
      "   XYZ 与姿势固定";
  }
  function fillIdentities(preferred) {
    const select = el("identity"), previous = preferred || select.value;
    const filter = el("identity-search").value.trim().toUpperCase();
    const locked = new Map((state.pending_constraints||state.constraints).map(c => [c.identity,c.row]));
    const available = state.all_identities.filter(name =>
      (!locked.has(name) || locked.get(name) === selected) && name.toUpperCase().includes(filter)).sort();
    select.replaceChildren();
    available.forEach(name => {
      const option = document.createElement("option"); option.value=name; option.textContent=name;
      select.appendChild(option);
    });
    if (available.includes(previous)) select.value = previous;
    else if (available.length) select.value = available[0];
  }
  function fillRois() {
    const term = el("roi-search").value.trim().toUpperCase(), list = el("roi-select");
    list.replaceChildren();
    visibleRois().filter(r => !term || (r.roi_id+" "+r.prediction+" "+r.row+" "+(r.pending_identity||"")).toUpperCase().includes(term))
      .forEach(r => {
        const option=document.createElement("option");
        option.value=String(r.row); option.textContent=r.row+" · ROI "+r.roi_id+" · "+r.prediction+
          " · "+supportText(r)+
          (r.pending_action ? " → "+(r.pending_identity||"待解除") : "");
        list.appendChild(option);
      });
    list.value=selected===null ? "" : String(selected);
  }
  function fillDetails() {
    const r=selectedRoi(), candidates=el("candidate-list");
    candidates.replaceChildren();
    el("candidate-other").textContent="";
    knowledgePanel.show(r);
    if (!r) {
      el("row").value="";
      el("details").textContent="当前筛选下未选择 ROI；请选择显示的神经元，或降低阈值。";
      return;
    }
    el("row").value=r.row;
    el("details").textContent="ROI "+r.roi_id+" · 当前身份："+r.prediction+
      "\nAP / DV / LR："+[r.AP,r.DV,r.LR].map(v=>Number(v).toFixed(2)).join(" / ")+
      "\n得分："+(r.score===null?"未定义":Number(r.score).toFixed(3))+
      " · "+(r.lock==="manual"?"人工硬约束":r.lock==="pose_anchor"?"原姿势锚点":"未锁定")+
      "\n当前身份相对支持度："+supportText(r)+
      (r.pending_action ? "\n待应用："+(r.pending_identity||"解除人工约束") : "");
    r.topk.forEach((name,i)=>{
      const button=document.createElement("button");
      const support=r.topk_support?.[i], valid=supportDisplay.valid(support);
      const label=document.createElement("span"), value=document.createElement("span");
      label.className="candidate-name";label.textContent=(i+1)+". "+name;
      value.className="candidate-support";
      value.textContent=r.lock ? (r.lock==="pose_anchor"?"姿势锚点":"人工锁定") :
        supportDisplay.percent(support);
      Object.assign(button.style,supportDisplay.colors(support));
      button.title=(valid ? "相对支持度 "+supportDisplay.percent(support)+
        "；对全部未被硬约束占用的身份（含未分配）做 softmax，不单独归一化 Top5。" :
        r.lock ? "硬约束固定身份，未将人工指定显示为 100% 模型把握。" : "无有效候选得分。")+
        (window.crfAnnotationSnapshot ? " 保存时的候选身份。" : " 选择此候选后，点击“暂存此身份”，可继续标注其他 ROI。");
      button.title += "\n" + knowledgePanel.description(name);
      button.setAttribute("aria-label",label.textContent+"，"+value.textContent);
      button.appendChild(label);button.appendChild(value);
      if(valid){
        const meter=document.createElement("span");meter.className="candidate-meter";
        meter.style.width=(100*support)+"%";meter.setAttribute("aria-hidden","true");
        button.appendChild(meter);
      }
      button.dataset.identity=name;
      if(valid)button.dataset.support=String(support);
      button.disabled=!!window.crfAnnotationSnapshot || busy || name==="__unassigned__" ||
        (state.pending_constraints||state.constraints).some(c=>c.identity===name&&c.row!==selected);
      button.onclick=()=>{el("identity-search").value="";fillIdentities(name);knowledgePanel.select(name);setBusy(false)};
      candidates.appendChild(button);
    });
    el("candidate-other").textContent=r.lock ? "此身份由硬约束固定，未计算模型支持度。" :
      supportDisplay.valid(r.other_support) ? "其余候选身份合计："+supportDisplay.percent(r.other_support) : "";
  }
  function fillConstraints() {
    const body=el("constraints");body.replaceChildren();
    (state.pending_constraints||state.constraints).forEach(c=>{
      const tr=document.createElement("tr");tr.className="clickable"+(c.row===selected?" selected":"");
      const pending=state.pending_changes?.some(change=>change.row===c.row);
      [c.row+" / "+c.roi_id,c.identity,pending?"待应用":c.source==="manual"?"人工":"姿势锚点"].forEach(value=>{
        const td=document.createElement("td");td.textContent=value;tr.appendChild(td);
      });
      tr.onclick=()=>selectRow(c.row);body.appendChild(tr);
    });
  }
  function plotSpec() {
    const rois=visibleRois(), labels=el("show-labels").checked, ids=el("show-rois").checked;
    const text=rois.map(r=>(ids?"ROI "+r.roi_id+" ":"")+(labels?
      r.prediction+(r.pending_action?" → "+(r.pending_identity||"待解除"):""):""));
    const pointSize=Number(el("point-size").value)||6;
    const trace={type:"scatter3d",mode:labels||ids?"markers+text":"markers",
      x:rois.map(r=>r.AP),y:rois.map(r=>r.LR),z:rois.map(r=>r.DV),
      customdata:rois.map(r=>r.row),text,textposition:"top center",textfont:{size:10},
      marker:{size:rois.map(r=>r.row===selected?pointSize+3:pointSize),
        color:rois.map(r=>r.pending_action?"#7c3aed":r.lock==="pose_anchor"?"#2563eb":r.lock==="manual"?"#ce3d4a":
          r.changed?"#d78c14":r.prediction==="__unassigned__"?"#a2abb8":"#24885e"),
        symbol:rois.map(r=>r.pending_action?"square":r.lock?"diamond":"circle"),line:{width:.7,color:"#fff"}},
      hovertext:rois.map(r=>"行 "+r.row+" · ROI "+r.roi_id+"<br>身份 "+r.prediction+
        "<br>当前身份相对支持度 "+supportText(r)+
        "<br>Top5 "+r.topk.join(", ")+"<br>局部目标差 "+(r.score===null?"未定义":Number(r.score).toFixed(3))),
      hoverinfo:"text"};
    function limits(field) {
      if(!el("focus-cloud").checked)return undefined;
      const values=state.rois.map(r=>r[field]).sort((a,b)=>a-b);
      if(!values.length)return undefined;
      function quantile(q){
        const index=(values.length-1)*q,low=Math.floor(index),high=Math.ceil(index);
        return values[low]+(values[high]-values[low])*(index-low);
      }
      let low=quantile(.02),high=quantile(.98);
      const r=selectedRoi();
      if(r){low=Math.min(low,r[field]);high=Math.max(high,r[field])}
      const padding=Math.max((high-low)*.12,1);
      return [low-padding,high+padding];
    }
    const unit=state.coordinate_unit==="um"?" (µm)":" (经验尺度)";
    const layout={uirevision:state.session_id,title:{text:"AP 横向 · DV 向上",font:{size:16}},
      margin:{l:0,r:0,b:0,t:36},showlegend:false,
      annotations:rois.length ? [] : [{text:"没有符合当前筛选条件的神经元，请降低阈值或点击“显示全部”。",
        x:.5,y:.5,xref:"paper",yref:"paper",showarrow:false,font:{size:14,color:"#66758c"}}],
      scene:{uirevision:state.session_id,xaxis:{title:{text:"AP"+unit},range:limits("AP")},
        yaxis:{title:{text:"LR"+unit},range:limits("LR")},
        zaxis:{title:{text:"DV"+unit},range:limits("DV")},aspectmode:"data",camera},paper_bgcolor:"#fff"};
    return {data:[trace],layout};
  }
  function draw() {
    const spec=plotSpec();
    drawPromise=drawPromise.then(async()=>{
      await Plotly.react("plot",spec.data,spec.layout,{responsive:true,displaylogo:false});
      if(!wired){
        el("plot").on("plotly_click",ev=>{
          if(!busy&&ev.points&&ev.points.length)selectRow(ev.points[0].customdata);
        });
        el("plot").on("plotly_relayout",ev=>{
          if(ev["scene.camera"])camera=ev["scene.camera"];
        });
        wired=true;
      }
    }).catch(err=>message("三维绘图失败："+err.message,true));
    return drawPromise;
  }
  function render(preferred) {
    updateVisibility();
    fillRois();fillIdentities(preferred);fillDetails();fillConstraints();
    el("status").textContent=summary();
    el("pending-summary").textContent=state.pending_count>0 ?
      "已暂存 "+state.pending_count+" 项修改 · 尚未重新推理" : "没有待应用的修改";
    el("pending-summary").dataset.pending=String(state.pending_count>0);
    el("infer").textContent=state.pending_count>0 ? "应用 "+state.pending_count+" 项并推理" : "重新推理";
    el("output-path").textContent="输出目录："+state.output_folder;
    el("provenance").textContent="输入："+state.input_file+"\n模型："+state.resource_folder+
      "\n坐标单位："+state.coordinate_unit+"\n活动特征已缓存；人工约束后概率尚未重新校准。";
    setBusy(busy);return Promise.all([draw(),activityPanel.show(selectedRoi())]);
  }
  async function selectRow(value) {
    if(busy)return;
    if(value===null || value===""){
      message("请先选择当前筛选下可见的 ROI。",true);return;
    }
    const row=Number(value);
    if(!Number.isInteger(row)||!state.rois.some(r=>r.row===row)){
      message("请选择有效的 ROI 行号。",true);return;
    }
    if(!visibleRois().some(roi=>roi.row===row)){
      message("该 ROI 已被显示条件隐藏；请降低相对支持度阈值，或点击“显示全部”后再选择。",true);return;
    }
    setBusy(true);
    try {
      state=await api("/select",{row}); selected=row; el("identity-search").value="";
      const r=selectedRoi(); await render(r.prediction);
    } catch(err) {message(err.message,true)}
    finally {setBusy(false)}
  }
  async function action(path,body,success) {
    if(busy)return;
    const staging=path==="/constraints"&&["stage","stage_remove","stage_replace","stage_clear","discard"].includes(body?.action);
    setBusy(true);message(path==="/save"?"正在保存标注…":staging?"正在暂存标注…":"正在重新推理，请稍候…");
    try{
      const response=await (!staging&&["/constraints","/infer","/load"].includes(path) ?
        inferenceFeedback.run(path,body) : api(path,body));
      if(path==="/save"){
        message("已保存："+response.path+"\n"+response.csv+"\n"+response.query+
          (response.pending_count>0?"；另有 "+response.pending_count+" 项暂存于会话 JSON，等待推理。":""));
      }else{
        state=response;selected=state.selected_row??selected;
        await render(selectedRoi()?.prediction);
        message(success||"推理完成，三维身份与候选已更新。");
      }
    }catch(err){message(err.message,true)}
    finally{setBusy(false)}
  }
  el("select-row").onclick=()=>selectRow(el("row").value);
  el("row").onkeydown=ev=>{if(ev.key==="Enter")selectRow(el("row").value)};
  el("roi-select").onchange=()=>selectRow(el("roi-select").value);
  el("roi-search").oninput=()=>{if(state)fillRois()};
  el("identity-search").oninput=()=>{if(state){fillIdentities();setBusy(false)}};
  el("identity").onchange=()=>knowledgePanel.select(el("identity").value);
  el("lock").onclick=()=>action("/constraints",{action:"stage",row:selected,identity:el("identity").value,
    draft_revision:state.draft_revision},"已暂存此身份。可继续选择其他 ROI，最后统一推理。");
  el("unlock").onclick=()=>action("/constraints",{action:"stage_remove",row:selected,
    draft_revision:state.draft_revision},"已暂存解除约束，等待统一推理。");
  el("clear").onclick=()=>action("/constraints",{action:"stage_clear",
    draft_revision:state.draft_revision},"已暂存清空人工约束，等待应用。");
  el("discard-pending").onclick=()=>action("/constraints",{action:"discard",
    draft_revision:state.draft_revision},"已撤销暂存，保留上次推理结果。");
  el("infer").onclick=()=>action("/infer",{draft_revision:state.draft_revision}); // Always POST.
  el("save").onclick=()=>action("/save",{path:el("session-file").value});
  el("load").onclick=()=>action("/load",{path:el("session-file").value},"会话约束已恢复并重新推理。");
  el("show-labels").onchange=()=>{if(state)draw()};
  el("show-rois").onchange=()=>{if(state)draw()};
  el("focus-cloud").onchange=()=>{if(state)draw()};
  for(const id of ["confidence-threshold","confidence-keep-annotations"]){
    el(id).onchange=()=>{if(state)return render(selectedRoi()?.prediction)};
  }
  el("confidence-reset").onclick=()=>{
    el("confidence-threshold").value="0";el("confidence-keep-annotations").checked=true;
    if(state)return render(selectedRoi()?.prediction);
  };
  el("point-size").oninput=()=>{el("point-size-value").textContent=el("point-size").value;if(state)draw()};
  if(typeof ResizeObserver==="function"){
    const observer=new ResizeObserver(()=>{
      if(typeof Plotly.Plots?.resize==="function"){
        for(const id of ["plot","activity-plot"])if(el(id).data)Plotly.Plots.resize(el(id));
      }
    });
    observer.observe(el("plot"));observer.observe(el("activity-plot"));
  }
  el("reset-camera").onclick=()=>{
    camera={eye:{x:0,y:-2.4,z:.35},up:{x:0,y:0,z:1},projection:{type:"orthographic"}};
    return Plotly.relayout("plot",{"scene.camera":camera});
  };
  setBusy(true);
  const ready=api("/state").then(async value=>{
    state=value;selected=state.selected_row??0;busy=false;
    await render(selectedRoi()?.prediction);setBusy(false);return state;
  }).catch(err=>{message("初始化失败："+err.message,true);throw err});
  window.crf21Editor={ready,plotSpec,getState:()=>state,getSelected:()=>selected,
                     selectRow,action,getDrawPromise:()=>drawPromise,activityPanel,knowledgePanel,
                     getVisibleRows:()=>visibleRois().map(roi=>roi.row)};
})();
</script></body></html>"""


def make_html(plotly_js):
    if not isinstance(plotly_js, str):
        raise TypeError("Plotly JavaScript must be text.")
    activity_js = (ROOT / "annotation_activity_ui.js").read_text(encoding="utf-8")
    feedback_js = (ROOT / "annotation_feedback_ui.js").read_text(encoding="utf-8")
    confidence_js = (ROOT / "annotation_confidence_ui.js").read_text(encoding="utf-8")
    knowledge_js = (ROOT / "annotation_knowledge_ui.js").read_text(encoding="utf-8")
    knowledge = json.loads((ROOT / "neuron_knowledge.json").read_text(encoding="utf-8"))
    knowledge_text = json.dumps(knowledge, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    knowledge_text = knowledge_text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return (HTML.replace("__PLOTLY_JS__", plotly_js)
            .replace("__CONFIDENCE_UI_JS__", confidence_js)
            .replace("__KNOWLEDGE_JSON__", knowledge_text)
            .replace("__KNOWLEDGE_UI_JS__", knowledge_js)
            .replace("__ACTIVITY_UI_JS__", activity_js)
            .replace("__FEEDBACK_UI_JS__", feedback_js))
