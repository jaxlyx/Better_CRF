"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const vm=require("node:vm");

const editorFolder=path.join(__dirname,"../src/better_crf/editor");
const filterScript=fs.readFileSync(path.join(editorFolder,"annotation_confidence_ui.js"),"utf8");
const pageSource=fs.readFileSync(path.join(editorFolder,"page.py"),"utf8");
const editorScript=pageSource.match(/<script id="crf21-editor-app">([\s\S]*?)<\/script>/)[1];

function fixture() {
  const identities=["AVAL","AVAR","AVBL","AVBR","RIML","__unassigned__","RIMR","RIS","AIBL","AIBR"];
  const support=[.02,.5,.8,.95,null,.99,1,.1,1,.01];
  const rois=identities.map((identity,row)=>({
    row,roi_id:"native_"+(row*17+3),prediction:identity,
    AP:row*10,DV:row%3,LR:row%2,topk:[identity,"other"],
    topk_support:[support[row],support[row]===null?null:1-support[row]],
    other_support:0,score:row,lock:null,pending_action:null,changed:false
  }));
  rois[6].lock="pose_anchor";
  rois[7].pending_action="add";rois[7].pending_identity="ALA";
  rois[8].lock="manual";
  rois[9].topk=["RIS","AIBR"];rois[9].topk_support=[.99,.01];
  return {rois,n_rois:rois.length,all_identities:identities,constraints:[],
    pending_constraints:[],pending_count:1,pending_changes:[],revision:0,draft_revision:0,
    selected_row:1,session_id:"confidence-test",coordinate_unit:"um",output_folder:"test",
    input_file:"query.npz",resource_folder:"model",inference_seconds:0,
    changed_predictions:0,changed_from_initial:0};
}

class Element {
  constructor() {
    this.children=[];this.dataset={};this.style={};this.value="";
    this.checked=false;this.disabled=false;this.handlers={};
  }
  replaceChildren() {this.children=[];}
  appendChild(child) {this.children.push(child);}
  setAttribute(name,value) {this[name]=value;}
  on(name,handler) {this.handlers[name]=handler;}
}

async function application(state,offline=false) {
  const elements=new Map([...pageSource.matchAll(/id="([^"]+)"/g)].map(match=>[match[1],new Element()]));
  const element=id=>{
    assert.ok(elements.has(id),"Unknown DOM element: "+id);
    return elements.get(id);
  };
  element("confidence-threshold").value="0";
  element("confidence-keep-annotations").checked=true;
  element("show-labels").checked=true;
  element("focus-cloud").checked=true;
  element("point-size").value="6";
  const activitySelections=[],requests=[];
  const scope={console,document:{getElementById:element,createElement:()=>new Element()},
    createActivityPanel:()=>({show:async roi=>activitySelections.push(roi?.row??null)}),
    createInferenceFeedback:({api})=>({run:api}),
    createNeuronKnowledgePanel:()=>({show:()=>{},select:()=>{},description:()=>""}),
    crfCandidateSupport:{valid:value=>typeof value==="number"&&Number.isFinite(value),
      percent:value=>typeof value==="number"?(value*100).toFixed(1)+"%":"未定义",colors:()=>({})},
    Plotly:{react:async(id,data,layout)=>{
      element(id).data=data;element(id).layout=layout;
    },relayout:async()=>{},Plots:{}},
    fetch:async(request,options)=>{
      requests.push(request);
      if(request==="/select")state.selected_row=JSON.parse(options.body).row;
      return {ok:true,json:async()=>state};
    }};
  if(offline) {
    scope.crfAnnotationSnapshot={api:async(request,body)=>{
      requests.push(request);
      if(request==="/select")state.selected_row=body.row;
      return state;
    }};
    scope.fetch=()=>{throw new Error("Offline filtering must not use the network.");};
  }
  scope.window=scope;
  vm.createContext(scope);
  vm.runInContext(filterScript,scope);
  vm.runInContext(editorScript,scope);
  await scope.crf21Editor.ready;
  return {scope,editor:scope.crf21Editor,filter:scope.crfConfidenceFilter,
    element,requests,activitySelections};
}

async function run() {
  const state=fixture(),app=await application(state);
  const rows=values=>Array.from(values,roi=>roi.row);
  assert.deepEqual(rows(app.filter.visibleRois(state.rois)),[0,1,2,3,4,5,6,7,8,9]);
  assert.deepEqual(rows(app.filter.visibleRois(state.rois,.8)),[2,3,6,7,8]);
  assert.deepEqual(rows(app.filter.visibleRois(state.rois,.8,false)),[2,3]);
  assert.deepEqual(rows(app.filter.visibleRois(state.rois,0,false)),[0,1,2,3,4,5,9]);
  assert.deepEqual(rows(app.filter.visibleRois(state.rois,1,false)),[]);
  assert.equal(app.filter.assignedSupport(state.rois[9]),.01);
  for(const roi of [state.rois[4],state.rois[5],state.rois[6],state.rois[8],
    {prediction:"AVA",topk:["AVA"]},
    {prediction:"AVA",topk:["AVA"],topk_support:[NaN]},
    {prediction:"AVA",topk:["AVA"],topk_support:["0.9"]},
    {prediction:"AVA",topk:["AVA"],topk_support:[1.1]}]) {
    assert.equal(app.filter.assignedSupport(roi),null);
  }

  const before=JSON.stringify(state),requestCount=app.requests.length;
  const baselineRange=app.editor.plotSpec().layout.scene.xaxis.range;
  app.element("confidence-threshold").value="0.8";
  await app.element("confidence-threshold").onchange();
  await app.editor.getDrawPromise();
  assert.equal(JSON.stringify(state),before);
  assert.equal(app.requests.length,requestCount);
  assert.deepEqual(Array.from(app.editor.getVisibleRows()),[2,3,6,7,8]);
  assert.deepEqual(app.element("roi-select").children.map(option=>option.value),["2","3","6","7","8"]);
  assert.deepEqual(Array.from(app.editor.plotSpec().data[0].customdata),[2,3,6,7,8]);
  assert.equal(app.editor.getSelected(),null);
  assert.equal(app.activitySelections.at(-1),null);
  assert.deepEqual(app.editor.plotSpec().layout.scene.xaxis.range,baselineRange);
  assert.match(app.element("confidence-count").textContent,/显示 5 \/ 10/);
  assert.match(app.element("confidence-count").textContent,/自动预测 2，标注 3/);
  assert.equal(app.element("row").value,"");
  await app.editor.selectRow(1);
  await app.editor.selectRow("");
  assert.equal(app.requests.length,requestCount);
  assert.equal(app.editor.getSelected(),null);

  await app.editor.selectRow(3);
  assert.equal(app.editor.getSelected(),3);
  assert.equal(app.activitySelections.at(-1),3);
  assert.equal(app.editor.getState().rois[3].roi_id,"native_54");
  app.element("plot").handlers.plotly_click({points:[{customdata:2}]});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(app.editor.getSelected(),2);
  assert.equal(app.activitySelections.at(-1),2);

  app.element("confidence-threshold").value="1";
  app.element("confidence-keep-annotations").checked=false;
  await app.element("confidence-keep-annotations").onchange();
  await app.editor.getDrawPromise();
  assert.equal(app.editor.getVisibleRows().length,0);
  assert.equal(app.element("roi-select").children.length,0);
  assert.equal(app.editor.plotSpec().data[0].x.length,0);
  assert.match(app.editor.plotSpec().layout.annotations[0].text,/没有符合当前筛选条件/);
  assert.ok(app.editor.plotSpec().layout.scene.xaxis.range.every(Number.isFinite));

  await app.element("confidence-reset").onclick();
  await app.editor.getDrawPromise();
  assert.equal(app.editor.getVisibleRows().length,10);
  assert.equal(app.element("confidence-keep-annotations").checked,true);
  assert.equal(app.element("confidence-threshold").value,"0");
  await app.editor.selectRow(1);
  assert.equal(app.activitySelections.at(-1),1);
  app.element("confidence-threshold").value="0.8";
  await app.element("confidence-threshold").onchange();
  state.rois[1].topk_support=[.9,.1];
  state.rois[2].topk_support=[.1,.9];
  await app.editor.action("/infer",{});
  assert.equal(app.element("confidence-threshold").value,"0.8");
  assert.deepEqual(Array.from(app.editor.getVisibleRows()),[1,3,6,7,8]);
  const offline=await application(fixture(),true);
  const offlineRequests=offline.requests.length;
  offline.element("confidence-threshold").value="0.95";
  await offline.element("confidence-threshold").onchange();
  assert.deepEqual(Array.from(offline.editor.getVisibleRows()),[3,6,7,8]);
  assert.equal(offline.requests.length,offlineRequests);
  await offline.editor.selectRow(3);
  assert.equal(offline.activitySelections.at(-1),3);
  assert.ok(offline.element("candidate-list").children.every(button=>button.disabled));
  const result={passed:true,checks:[
    "inclusive current-assignment support; never largest candidate support",
    "null, invalid, unassigned and hard constraints keep distinct semantics",
    "cloud, labels and ROI list preserve original row and native ROI identity",
    "filtering makes no server request and does not mutate annotations",
    "hidden selection clears linked activity and cannot be selected implicitly",
    "empty results keep finite full-cloud axes and show a recovery message",
    "reset restores every ROI and point click selects original activity row",
    "updated inference retains threshold and recomputes visibility",
    "offline snapshot filters and selects original activity without a network"
  ]};
  console.log(JSON.stringify(result,null,2));
  return result;
}

if(require.main===module)run().catch(error=>{console.error(error);process.exitCode=1;});
module.exports={run};
