/* Display-only activity panel. Each response is keyed by immutable native ROI. */
"use strict";
window.createActivityPanel = function ({el, api, selectedRoi, getSessionId}) {
  let meta = null, metaPromise = null, current = null, sequence = 0;
  let drawPromise = Promise.resolve(), lastSpec = null;
  const cache = new Map();
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const nameOf = name => meta.names[name] || name;
  const strongColors = {forward:"#087f5b",reversal:"#c92a2a",omegaturn:"#6741d9",
    pause:"#495057",unknown:"#868e96",pushback:"#b65c00",circle:"#086f9b",laser:"#c44900"};
  const colorOf = name => strongColors[name] || meta.colors[name] || "#52657d";
  const channel = () => meta?.channels.find(c => c.key === el("activity-channel").value);

  function smooth(values, width) {
    const result = values.slice(), volume = meta.volume_id;
    // Segment first: neither NaN gaps nor absent volumes are crossed.
    for (let start=0; start<values.length;) {
      if (!finite(values[start])) {start++;continue;}
      let end=start+1;
      while (end<values.length && finite(values[end]) && volume[end]===volume[end-1]+1) end++;
      const prefix=[0];
      for (let i=start;i<end;i++) prefix.push(prefix.at(-1)+values[i]);
      const half=Math.floor(width/2);
      for (let i=start;i<end;i++) {
        const low=Math.max(start,i-half), high=Math.min(end,i+half+1);
        result[i]=(prefix[high-start]-prefix[low-start])/(high-low);
      }
      start=end;
    }
    return result;
  }
  function lineArrays(values) {
    const x=[], y=[], customdata=[];
    for (let i=0;i<values.length;i++) {
      if (i && meta.volume_id[i]!==meta.volume_id[i-1]+1) {
        x.push((meta.x[i-1]+meta.x[i])/2); y.push(null);customdata.push(null);
      }
      x.push(meta.x[i]);y.push(values[i]);customdata.push(meta.volume_id[i]);
    }
    return {x,y,customdata};
  }
  function edges(event) {
    const x=meta.x, v=meta.volume_id, a=event.start, b=event.end;
    const spacing=(a+1<x.length&&v[a+1]===v[a]+1) ? x[a+1]-x[a] :
      (a>0&&v[a]===v[a-1]+1 ? x[a]-x[a-1] : 1);
    const left=a>0&&v[a]===v[a-1]+1 ? (x[a-1]+x[a])/2 : x[a]-spacing/2;
    const right=b<x.length&&v[b]===v[b-1]+1 ? (x[b-1]+x[b])/2 : x[b-1]+spacing/2;
    return [left,right];
  }
  async function loadMeta() {
    if (!metaPromise) metaPromise=api("/activity/meta").then(value=>{
      meta=value;
      const select=el("activity-channel");select.replaceChildren();
      meta.channels.forEach(c=>{
        const option=document.createElement("option");option.value=c.key;option.textContent=c.label;
        select.appendChild(option);
      });
      if (meta.channels.length) select.value=meta.channels[0].key;
      el("activity-source").textContent="信号文件："+meta.source+"\n"+meta.note+
        "\n行为："+meta.behavior_status+"\n时间："+meta.time_status+
        "\n按原始 ROI ID 匹配："+meta.mapped_rois+" / "+meta.n_rois+
        "；"+meta.n_samples+" 个样本。";
      const legend=el("behavior-legend");legend.replaceChildren();
      [...new Set(meta.events.map(e=>e.name))].forEach(name=>{
        const entry=document.createElement("span"), swatch=document.createElement("span");
        swatch.className="swatch";swatch.style.background=colorOf(name);
        entry.appendChild(swatch);entry.appendChild(document.createTextNode(nameOf(name)));
        legend.appendChild(entry);
      });
      return value;
    }).catch(err=>{metaPromise=null;throw err;});
    return metaPromise;
  }
  function spec() {
    const roi=selectedRoi(), c=channel(), series=current?.series[c?.key];
    const metric=el("activity-metric").value, width=Number(el("activity-smooth").value);
    const isDrr=metric==="drr" && c?.is_ratio;
    const data=[], shapes=[], names=[...new Set(meta.events.map(e=>e.name))];
    const plotHeight=el("activity-plot").clientHeight || 260;
    const behaviorFraction=Math.min(.60,Math.max(.22,names.length*16/Math.max(80,plotHeight-43)));
    const ytitle=isDrr ? "ΔR/R₀" : c?.is_ratio ? "ratio" : "activity";
    if (series) {
      const values=isDrr ? series.drr : series.raw;
      data.push({type:"scatter",mode:"lines",...lineArrays(values),
        name:isDrr?"ΔR/R₀":c.label,line:{color:width>1?"#b4becb":"#c02670",width:width>1?1:1.4},
        connectgaps:false,hovertemplate:"volume %{customdata}<br>%{x}<br>"+ytitle+
          " %{y:.5g}<extra></extra>"});
      if (width>1) data.push({type:"scatter",mode:"lines",...lineArrays(smooth(values,width)),
        name:width+" 点均值",line:{color:"#c02670",width:1.8},connectgaps:false,
        hovertemplate:"volume %{customdata}<br>平滑 %{y:.5g}<extra></extra>"});
    }
    names.forEach((name,index)=>{
      const x=[], y=[], customdata=[];
      for (const event of meta.events.filter(e=>e.name===name)) {
        const [left,right]=edges(event);
        x.push(left,right,null);y.push(index,index,null);
        const tip=nameOf(name)+" · volume "+meta.volume_id[event.start]+"–"+
          meta.volume_id[event.end-1];
        customdata.push(tip,tip,null);
        if (el("activity-shading").checked && name!=="unknown" && event.kind!=="stimulus") {
          shapes.push({type:"rect",xref:"x",yref:"y domain",x0:left,x1:right,y0:0,y1:1,
            fillcolor:colorOf(name),opacity:.22,line:{width:0},layer:"below"});
        }
      }
      data.push({type:"scatter",mode:"lines",x,y,yaxis:"y2",
        customdata,line:{color:colorOf(name),width:11},showlegend:false,connectgaps:false,
        hovertemplate:"%{customdata}<extra></extra>",name:nameOf(name)});
    });
    const layout={margin:{l:65,r:16,b:36,t:7},paper_bgcolor:"#fff",plot_bgcolor:"#fff",
      uirevision:getSessionId()+":"+meta.source,showlegend:false,hovermode:"closest",
      xaxis:{title:{text:meta.x_label},anchor:"y2",showgrid:true,zeroline:false},
      yaxis:{title:{text:ytitle},domain:names.length?[behaviorFraction+.10,1]:[0,1],zeroline:false,
        uirevision:(c?.key||"")+":"+metric},
      yaxis2:{domain:[0,behaviorFraction],tickmode:"array",tickvals:names.map((_,i)=>i),
        ticktext:names.map(nameOf),range:[-.6,Math.max(names.length-.4,.6)],fixedrange:true,
        tickfont:{size:12,color:"#1e293b",family:"Microsoft YaHei, sans-serif"},
        showgrid:true,gridcolor:"#e2e8f0",zeroline:false,visible:!!names.length},
      shapes,annotations:[]};
    if (!series || !series.finite_count) layout.annotations.push({
      x:.5,y:.7,xref:"paper",yref:"paper",showarrow:false,
      text:current?.note||"该 ROI 没有有效活动样本",font:{color:"#66758c"}});
    if (series && isDrr && (!finite(series.baseline)||series.baseline<=1e-12)) {
      layout.annotations.push({x:.5,y:.7,xref:"paper",yref:"paper",showarrow:false,
        text:"ratio 基线为零或无效，请切换原始数值",font:{color:"#b42318"}});
    }
    return {data,layout,roi_id:roi?.roi_id,row:roi?.row};
  }
  function draw() {
    if (!meta) return Promise.resolve();
    const c=channel();
    if (!c?.is_ratio) el("activity-metric").value="raw";
    el("activity-metric").disabled=!c?.is_ratio;
    el("activity-export").disabled=!current?.available;
    const roi=selectedRoi();
    el("activity-title").textContent=roi ? "行 "+roi.row+" · 原始 ROI "+roi.roi_id+
      " · 当前身份 "+roi.prediction : "未选择神经元";
    const series=current?.series[c?.key];
    el("activity-status").textContent=meta.available ?
      c?.label+"；有效 "+(series?.finite_count||0)+" / "+meta.n_samples+" 个样本"+
      (finite(series?.baseline)?"；R₀=P20="+series.baseline.toPrecision(5):"")+
      "\n"+meta.behavior_status+"；"+meta.time_status :
      meta.note||"无可用活动数据";
    const value=spec();lastSpec=value;
    drawPromise=drawPromise.catch(()=>{}).then(()=>Plotly.react("activity-plot",value.data,value.layout,
      {responsive:true,displaylogo:false,scrollZoom:true}));
    return drawPromise;
  }
  async function show(roi) {
    const token=++sequence;
    el("activity-title").textContent=roi ? "原始 ROI "+roi.roi_id+" · 正在读取活动…" : "未选择神经元";
    try {
      await loadMeta();
      if (!roi) {if(token===sequence){current=null;await draw();}return;}
      if (!cache.has(roi.row)) cache.set(roi.row,api("/activity?row="+roi.row).catch(err=>{
        cache.delete(roi.row);throw err;
      }));
      const result=await cache.get(roi.row);
      if (token!==sequence || selectedRoi()?.row!==roi.row) return;
      if (result.row!==roi.row || String(result.roi_id)!==String(roi.roi_id)) {
        throw new Error("活动响应与所选原始 ROI 不一致。");
      }
      current=result;await draw();
    } catch(err) {
      if(token!==sequence)return;
      current=null;
      el("activity-status").textContent="活动读取失败："+err.message;
      // Clear the previous trace immediately; never leave another neuron's data under this title.
      drawPromise=drawPromise.catch(()=>{}).then(()=>Plotly.react("activity-plot",[],{
        annotations:[{text:"活动读取失败："+err.message,x:.5,y:.5,xref:"paper",yref:"paper",
          showarrow:false}],margin:{t:20,b:30,l:50,r:20}},{responsive:true,displaylogo:false}));
      await drawPromise;
    }
  }
  function csvText() {
    const c=channel(), series=current?.series[c?.key];
    if(!series)return null;
    const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
    const rows=[["roi_id","signal","volume_id","time_seconds","ratio_or_activity","delta_R_R0","behavior","stimulus"]];
    for(let i=0;i<meta.n_samples;i++) {
      const events=meta.events.filter(e=>e.start<=i&&i<e.end);
      rows.push([current.roi_id,c.label,meta.volume_id[i],
        meta.x_label==="采集时间 (s)"?meta.x[i]:"",series.raw[i],series.drr[i],
        events.filter(e=>e.kind!=="stimulus").map(e=>e.name).join("|"),
        events.filter(e=>e.kind==="stimulus").map(e=>e.name).join("|")]);
    }
    return "\uFEFF"+rows.map(row=>row.map(quote).join(",")).join("\r\n");
  }
  for(const id of ["activity-channel","activity-metric","activity-smooth","activity-shading"]) {
    el(id).onchange=()=>draw().catch(err=>{el("activity-status").textContent=err.message;});
  }
  el("activity-export").onclick=()=>{
    const text=csvText();if(text===null)return;
    const url=URL.createObjectURL(new Blob([text],{type:"text/csv;charset=utf-8"}));
    const a=document.createElement("a");a.href=url;
    a.download="ROI_"+current.roi_id+"_activity.csv";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  return {show,draw,spec,smooth,csvText,getMeta:()=>meta,getCurrent:()=>current,
    getDrawPromise:()=>drawPromise,getLastSpec:()=>lastSpec};
};
