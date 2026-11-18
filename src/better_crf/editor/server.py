"""Serve the local fixed-pose CRF 2.1 annotation editor.

Run from the project root:
    better-crf-editor --input my_query.npz --output output/editor
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
from better_crf.advanced.interactive import ConstraintError, InteractiveSession
from better_crf.data import default_resource_folder, read_json
from .activity import ActivityView, build_activity_view

HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CRF 2.1 神经元身份校正</title>
<style>
:root{font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif;color:#223047;background:#edf1f6}
*{box-sizing:border-box}body{margin:0}
header{padding:12px 20px;background:#12263d;color:white;display:flex;gap:20px;align-items:baseline}
h1{font-size:20px;margin:0}h2{font-size:16px;margin:14px 0 6px}
#layout{display:grid;grid-template-columns:minmax(500px,1fr) 380px;min-height:calc(100vh - 58px)}
#main{padding:10px;min-width:0}#plot{height:48vh;min-height:350px;background:white;border-radius:8px}
aside{background:white;padding:16px;border-left:1px solid #dbe1e9;max-height:calc(100vh - 58px);overflow:auto}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:6px 0}
button,input,select{font:inherit;border:1px solid #c5cfdb;border-radius:4px;padding:7px 8px}
button{cursor:pointer;background:#f4f7fb}button.primary{background:#2563eb;color:white;border-color:#2563eb}
button:disabled,select:disabled{opacity:.45;cursor:wait}select{max-width:100%;flex:1}
.hint{font-size:12px;color:#66758c}.badge{display:inline-block;border-radius:4px;padding:2px 5px;margin:2px;font-size:12px;background:#edf2f8}
#status{padding:8px 12px;background:white;border-radius:6px;margin-bottom:8px;white-space:pre-wrap}
#message{min-height:24px;color:#1c6348;font-size:13px}#message.error{color:#b42318}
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
#inference-feedback{padding:10px 12px;margin-bottom:8px;background:#f0f6ff;border:1px solid #c7dbfc;
  border-radius:6px}
#inference-feedback[hidden]{display:none}
#inference-feedback[data-status="failed"]{background:#fff3f1;border-color:#f0b6ae}
#inference-feedback[data-status="completed"]{background:#edf8f1;border-color:#b4dfc4}
#inference-progress{display:block;width:100%;height:16px;accent-color:#2563eb;margin:4px 0}
#inference-feedback[data-status="failed"] #inference-progress{accent-color:#b42318}
#inference-feedback[data-status="completed"] #inference-progress{accent-color:#218253}
#inference-stage{font-weight:600}#inference-percent{font-variant-numeric:tabular-nums;margin-left:auto}
#activity-panel{background:white;border-radius:8px;margin-top:10px;padding:10px 14px}
#activity-panel h2{margin:0}#activity-plot{height:340px;width:100%}
#activity-panel select{flex:none;max-width:300px}
#activity-status{white-space:pre-wrap;margin:5px 0}
#activity-source{max-height:150px;overflow:auto}
#behavior-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px}
.swatch{display:inline-block;width:10px;height:10px;margin-right:4px;border-radius:2px}
@media(max-width:1000px){#layout{grid-template-columns:1fr}aside{max-height:none;border-left:0}#plot{height:50vh}}
</style></head><body>
<header><h1>CRF 2.1 · 神经元身份校正</h1><span class="hint" style="color:#c3d5e9">选择 ROI → 指定身份 → 硬约束推理</span></header>
<div id="layout"><main id="main">
  <div id="status" role="status">正在载入初始推断…</div>
  <section id="inference-feedback" hidden aria-label="重新推理进度">
    <div class="row" aria-live="polite"><span id="inference-stage"></span><span id="inference-percent"></span></div>
    <progress id="inference-progress" max="100" aria-label="CRF 计算阶段进度"></progress>
    <div id="inference-detail" class="hint"></div>
    <div class="hint">按已完成计算阶段与 BP 迭代显示；百分比不代表预计剩余时间。</div>
  </section>
  <div class="row">
    <label><input id="show-labels" type="checkbox" checked> 显示身份文字</label>
    <label><input id="show-rois" type="checkbox"> 显示 ROI 编号</label>
    <label><input id="focus-cloud" type="checkbox" checked> 聚焦主体</label>
    <button id="reset-camera">重置视角</button>
    <span class="badge" style="color:#176844">绿色：模型预测</span>
    <span class="badge" style="color:#2563eb">蓝色菱形：原姿势锚点</span>
    <span class="badge" style="color:#be3740">红色菱形：人工锁定</span>
    <span class="badge" style="color:#a26300">橙色：本次改变</span>
  </div>
  <div id="plot"></div>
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
</main><aside>
  <h2>选择神经元</h2>
  <div class="row"><label for="row">ROI 行号</label><input id="row" type="number" min="0" step="1" style="width:90px"><button id="select-row">选择</button></div>
  <input id="roi-search" class="wide" placeholder="按原始 ROI ID 或预测身份搜索">
  <select id="roi-select" class="wide" size="5"></select>
  <pre id="details">点击三维点或在列表中选择。</pre>
  <h2>Top5 · 相对支持度</h2>
  <div class="hint">低 <span class="support-legend" aria-hidden="true"></span> 高</div>
  <div id="candidate-list" class="row" aria-label="Top5 候选身份与相对支持度"></div>
  <div id="candidate-other" class="hint"></div>
  <p class="hint">百分比由全部可选身份（含未分配）的局部条件得分归一化，非校准正确率。
    当前全局分配仍排第一，支持度未必最高。点击候选可选择身份。</p>
  <h2>人工硬约束</h2>
  <input id="identity-search" class="wide" placeholder="筛选神经元身份，例如 AVA">
  <select id="identity" class="wide" aria-label="人工指定身份"></select>
  <div class="row"><button id="lock" class="primary">锁定并重新推理</button><button id="unlock">移除此人工约束</button></div>
  <div class="row"><button id="infer">重新推理</button><button id="clear">清空人工约束</button></div>
  <p class="hint">姿势与 XYZ 已冻结。修改人工身份会重新求解唯一身份分配；原姿势锚点保留。得分是局部目标差，尚未校准为正确概率。</p>
  <h2>已锁定身份</h2>
  <table><thead><tr><th>行 / ROI</th><th>身份</th><th>来源</th></tr></thead><tbody id="constraints"></tbody></table>
  <h2>保存与恢复</h2>
  <input id="session-file" class="wide" value="interactive_session.json" aria-label="会话文件">
  <div class="row"><button id="save">保存 JSON / CSV / NPZ</button><button id="load">恢复会话</button></div>
  <p id="output-path" class="hint"></p>
  <details><summary class="hint">输入与模型</summary><pre id="provenance"></pre></details>
</aside></div>
<script>__PLOTLY_JS__</script>
<script id="crf21-activity-app">__ACTIVITY_UI_JS__</script>
<script id="crf21-feedback-app">__FEEDBACK_UI_JS__</script>
<script id="crf21-editor-app">
"use strict";
(() => {
  const el = id => document.getElementById(id);
  let state = null, selected = null, busy = false, wired = false;
  let drawPromise = Promise.resolve();
  let camera = {eye:{x:0,y:-2.4,z:.35},up:{x:0,y:0,z:1},projection:{type:"orthographic"}};
  const controls = ["lock","unlock","infer","clear","save","load","select-row","identity",
                    "identity-search","roi-select","row","roi-search"];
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
      button.disabled=value || !state || name==="__unassigned__" ||
        state.constraints.some(c=>c.identity===name&&c.row!==selected);
    }
    if (state && !value) {
      const r = selectedRoi();
      el("lock").disabled = !r || r.lock === "pose_anchor" || !el("identity").value;
      el("unlock").disabled = !r || r.lock !== "manual";
      el("clear").disabled = !state.constraints.some(c => c.source === "manual");
    }
  }
  async function api(path, body) {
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
  function summary() {
    return "ROI：" + state.n_rois + "   人工约束：" +
      state.constraints.filter(c => c.source === "manual").length +
      "   本次改变：" + state.changed_predictions + "   相对初始改变：" + state.changed_from_initial +
      "\n耗时：" + Number(state.inference_seconds).toFixed(2) + " 秒   修订：" + state.revision +
      "   XYZ 与姿势固定";
  }
  function fillIdentities(preferred) {
    const select = el("identity"), previous = preferred || select.value;
    const filter = el("identity-search").value.trim().toUpperCase();
    const locked = new Map(state.constraints.map(c => [c.identity,c.row]));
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
    state.rois.filter(r => !term || (r.roi_id+" "+r.prediction+" "+r.row).toUpperCase().includes(term))
      .forEach(r => {
        const option=document.createElement("option");
        option.value=String(r.row); option.textContent=r.row+" · ROI "+r.roi_id+" · "+r.prediction;
        list.appendChild(option);
      });
    list.value=selected===null ? "" : String(selected);
  }
  function fillDetails() {
    const r=selectedRoi(), candidates=el("candidate-list");
    candidates.replaceChildren();
    el("candidate-other").textContent="";
    if (!r) {el("details").textContent="未选择 ROI"; return;}
    el("row").value=r.row;
    el("details").textContent="原始 ROI ID："+r.roi_id+"\n当前身份："+r.prediction+
      "\nAP / DV / LR："+[r.AP,r.DV,r.LR].map(v=>Number(v).toFixed(2)).join(" / ")+
      "\n得分："+(r.score===null?"未定义":Number(r.score).toFixed(3))+
      "\n"+(r.lock==="manual"?"人工硬约束":r.lock==="pose_anchor"?"原姿势锚点":"未锁定");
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
        " 选择此候选后，点击“锁定并重新推理”应用。";
      button.setAttribute("aria-label",label.textContent+"，"+value.textContent);
      button.appendChild(label);button.appendChild(value);
      if(valid){
        const meter=document.createElement("span");meter.className="candidate-meter";
        meter.style.width=(100*support)+"%";meter.setAttribute("aria-hidden","true");
        button.appendChild(meter);
      }
      button.dataset.identity=name;
      if(valid)button.dataset.support=String(support);
      button.disabled=busy || name==="__unassigned__" || state.constraints.some(c=>c.identity===name&&c.row!==selected);
      button.onclick=()=>{el("identity-search").value="";fillIdentities(name);setBusy(false)};
      candidates.appendChild(button);
    });
    el("candidate-other").textContent=r.lock ? "此身份由硬约束固定，未计算模型支持度。" :
      supportDisplay.valid(r.other_support) ? "其余候选身份合计："+supportDisplay.percent(r.other_support) : "";
  }
  function fillConstraints() {
    const body=el("constraints");body.replaceChildren();
    state.constraints.forEach(c=>{
      const tr=document.createElement("tr");tr.className="clickable"+(c.row===selected?" selected":"");
      [c.row+" / "+c.roi_id,c.identity,c.source==="manual"?"人工":"姿势锚点"].forEach(value=>{
        const td=document.createElement("td");td.textContent=value;tr.appendChild(td);
      });
      tr.onclick=()=>selectRow(c.row);body.appendChild(tr);
    });
  }
  function plotSpec() {
    const rois=state.rois, labels=el("show-labels").checked, ids=el("show-rois").checked;
    const text=rois.map(r=>(ids?"ROI "+r.roi_id+" ":"")+(labels?r.prediction:""));
    const trace={type:"scatter3d",mode:labels||ids?"markers+text":"markers",
      x:rois.map(r=>r.AP),y:rois.map(r=>r.LR),z:rois.map(r=>r.DV),
      customdata:rois.map(r=>r.row),text,textposition:"top center",textfont:{size:10},
      marker:{size:rois.map(r=>r.row===selected?8:4.5),
        color:rois.map(r=>r.lock==="pose_anchor"?"#2563eb":r.lock==="manual"?"#ce3d4a":
          r.changed?"#d78c14":r.prediction==="__unassigned__"?"#a2abb8":"#24885e"),
        symbol:rois.map(r=>r.lock?"diamond":"circle"),line:{width:.5,color:"#fff"}},
      hovertext:rois.map(r=>"行 "+r.row+" · ROI "+r.roi_id+"<br>身份 "+r.prediction+
        "<br>Top5 "+r.topk.join(", ")+"<br>局部目标差 "+(r.score===null?"未定义":Number(r.score).toFixed(3))),
      hoverinfo:"text"};
    function limits(field) {
      if(!el("focus-cloud").checked)return undefined;
      const values=rois.map(r=>r[field]).sort((a,b)=>a-b);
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
    fillRois();fillIdentities(preferred);fillDetails();fillConstraints();
    el("status").textContent=summary();
    el("output-path").textContent="输出目录："+state.output_folder;
    el("provenance").textContent="输入："+state.input_file+"\n模型："+state.resource_folder+
      "\n坐标单位："+state.coordinate_unit+"\n活动特征已缓存；人工约束后概率尚未重新校准。";
    setBusy(busy);return Promise.all([draw(),activityPanel.show(selectedRoi())]);
  }
  async function selectRow(value) {
    if(busy)return;
    const row=Number(value);
    if(!Number.isInteger(row)||!state.rois.some(r=>r.row===row)){
      message("请选择有效的 ROI 行号。",true);return;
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
    setBusy(true);message(path==="/save"?"正在保存标注…":"正在重新推理，请稍候…");
    try{
      const response=await (["/constraints","/infer","/load"].includes(path) ?
        inferenceFeedback.run(path,body) : api(path,body));
      if(path==="/save"){
        message("已保存："+response.path+"\n"+response.csv+"\n"+response.query);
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
  el("lock").onclick=()=>action("/constraints",{action:"add",row:selected,identity:el("identity").value});
  el("unlock").onclick=()=>action("/constraints",{action:"remove",row:selected},"人工约束已移除；身份已更新。");
  el("clear").onclick=()=>action("/constraints",{action:"clear"},"人工约束已清空，已恢复初始推断。");
  el("infer").onclick=()=>action("/infer",{}); // Always POST.
  el("save").onclick=()=>action("/save",{path:el("session-file").value});
  el("load").onclick=()=>action("/load",{path:el("session-file").value},"会话约束已恢复并重新推理。");
  el("show-labels").onchange=()=>{if(state)draw()};
  el("show-rois").onchange=()=>{if(state)draw()};
  el("focus-cloud").onchange=()=>{if(state)draw()};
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
                     selectRow,action,getDrawPromise:()=>drawPromise,activityPanel};
})();
</script></body></html>"""


def make_html(plotly_js):
    if not isinstance(plotly_js, str):
        raise TypeError("Plotly JavaScript must be text.")
    activity_js = (ROOT / "annotation_activity_ui.js").read_text(encoding="utf-8")
    feedback_js = (ROOT / "annotation_feedback_ui.js").read_text(encoding="utf-8")
    return (HTML.replace("__PLOTLY_JS__", plotly_js)
            .replace("__ACTIVITY_UI_JS__", activity_js)
            .replace("__FEEDBACK_UI_JS__", feedback_js))


def _plotly_js():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


class Handler(BaseHTTPRequestHandler):
    server_version = "CRF21Interactive/2.1"

    def _send(self, status, payload, content_type="application/json; charset=utf-8", *, download=None):
        if isinstance(payload, (dict, list)):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        else:
            body = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0 or size > 1024 * 1024:
            raise ConstraintError("Invalid JSON request size.")
        value = json.loads(self.rfile.read(size).decode("utf-8") if size else "{}")
        if not isinstance(value, dict):
            raise ConstraintError("Request body must be a JSON object.")
        return value

    @property
    def session(self):
        return self.server.session

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in {"/", "/index.html"}:
                self._send(200, self.server.html, "text/html; charset=utf-8")
            elif path == "/health":
                self._send(200, dict(ok=True, version="2.1"))
            elif path == "/state":
                self._send(200, self.session.state())
            elif path == "/progress":
                self._send(200, self.session.progress())
            elif path == "/activity/meta":
                self._send(200, self.server.activity_view.metadata())
            elif path == "/activity":
                params = parse_qs(urlparse(self.path).query)
                value = params.get("row", [])
                if len(value) != 1 or not value[0].isascii() or not value[0].isdigit():
                    raise ValueError("Activity request needs one integer row.")
                self._send(200, self.server.activity_view.trace(int(value[0])))
            elif path in {
                "/artifacts/annotations.csv", "/artifacts/annotations.json",
                "/artifacts/annotations.query.npz", "/artifacts/annotation_editor.html",
                "/artifacts/annotation_run.json",
            }:
                name = path.rsplit("/", 1)[1]
                artifact = self.session.output_folder / name
                if not artifact.is_file():
                    self._send(404, dict(error="Save the annotations before downloading this file."))
                else:
                    self._send(200, artifact.read_bytes(), "application/octet-stream", download=name)
            else:
                self._send(404, dict(error="Unknown endpoint."))
        except (ValueError, KeyError, TypeError) as exc:
            self._send(400, dict(error=str(exc), type=type(exc).__name__))
        except Exception as exc:
            self._send(500, dict(error=str(exc), type=type(exc).__name__))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/constraints":
                action = body.get("action", "add")
                progress = dict(progress_id=body.get("progress_id"))
                if action == "add":
                    payload = self.session.add_constraint(body["row"], body["identity"], **progress)
                elif action == "remove":
                    payload = self.session.remove_constraint(body["row"], **progress)
                elif action == "clear":
                    payload = self.session.clear_constraints(**progress)
                else:
                    raise ConstraintError("action must be add, remove, or clear.")
            elif path == "/infer":
                payload = self.session.infer(progress_id=body.get("progress_id"))
            elif path == "/select":
                payload = self.session.set_selected(body.get("row"))
            elif path == "/save":
                payload = self.session.save(body.get("path"))
            elif path == "/load":
                payload = self.session.restore(body.get("path"), progress_id=body.get("progress_id"))
            else:
                self._send(404, dict(error="Unknown endpoint."))
                return
            self._send(200, payload)
        except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            self._send(400, dict(error=str(exc), type=type(exc).__name__))
        except Exception as exc:
            self._send(500, dict(error=str(exc), type=type(exc).__name__))

    def log_message(self, fmt, *args):
        return


def create_server(session, host="127.0.0.1", port=8765, *, html=None,
                  display_activity=None, activity_view=None):
    if activity_view is None:
        try:
            activity_view = build_activity_view(session, display_activity)
        except Exception as exc:
            if display_activity is not None:
                raise
            activity_view = ActivityView(session.query.roi_id,
                note="自动活动来源未通过核对："+str(exc)+"；可用 --display-activity 显式指定。")
    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.session = session
    server.activity_view = activity_view
    server.html = make_html(_plotly_js()) if html is None else html
    return server


def start_background(session, port=8765, *, display_activity=None, activity_view=None):
    """Notebook entry point; call server.shutdown() when finished."""
    server = create_server(session, port=port, display_activity=display_activity,
                           activity_view=activity_view)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--resource", type=Path, default=default_resource_folder(ROOT))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--type", default="auto", choices=["auto", "npz", "h5", "hdf5",
                                                          "csv", "tsv", "json"])
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--activity", type=Path)
    parser.add_argument("--display-activity", type=Path,
        help="Display-only Session-H5 or NPZ with native roi_id and stored ratio; CRF inputs unchanged.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--coordinate-frame", choices=["native", "AP_DV_LR"])
    parser.add_argument("--registration", choices=["auto", "anchors", "blind"], default="auto")
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive.")
    torch.set_num_threads(args.torch_threads)
    print("Preparing CRF 2.1 initial pose and activity features…", flush=True)
    session = InteractiveSession(args.input, args.resource, args.output,
        file_type=args.type, anchors=read_json(args.anchors) if args.anchors else None,
        activity_file=args.activity, config=read_json(args.config) if args.config else None,
        coordinate_frame=args.coordinate_frame, registration=args.registration)
    httpd = create_server(session, args.host, args.port, display_activity=args.display_activity)
    address = f"http://{args.host}:{httpd.server_address[1]}/"
    print("CRF 2.1 editor:", address, flush=True)
    print("Initial inference:", round(session.initial_seconds, 2), "seconds", flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(address)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
