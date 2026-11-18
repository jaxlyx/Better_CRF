/* Inference stage progress is observed, never extrapolated from a timer. */
"use strict";
window.createInferenceFeedback = function ({el, api}) {
  const stages = {
    validate:"核对人工约束", prepare:"准备固定姿势与活动特征",
    build_graph:"构建 CRF 图", bp:"BP 消息传递", assignment:"构建唯一分配",
    bp360:"扩展 BP 消息传递", local_refine:"多起点分配优化",
    blocks:"局部分块优化", dual:"对偶分解优化", pose:"姿势候选比较",
    geometry_cliques:"几何高阶优化", weighted_graph:"构建加权 CRF 图",
    weighted_bp:"加权 BP 消息传递", final_bp:"最终 BP 消息传递",
    weighted_refine:"加权分配与分块优化", transport:"最优传输优化",
    activity_cliques:"活动高阶优化", candidate_scores:"计算候选得分",
    finalize:"整理推理结果", verify:"核对硬约束与固定坐标",
    restore_initial:"恢复缓存的初始推断", completed:"重新推理完成"
  };
  let active = null;
  function update(value) {
    const bar=el("inference-progress"), panel=el("inference-feedback");
    panel.hidden=false;
    panel.dataset.status=value.status;
    el("inference-stage").textContent=stages[value.stage] || value.stage;
    if (typeof value.fraction==="number" && Number.isFinite(value.fraction)) {
      bar.value=Math.max(0,Math.min(100,value.fraction*100));
      el("inference-percent").textContent=Math.round(bar.value)+"%";
    } else {
      bar.removeAttribute("value");
      el("inference-percent").textContent="等待开始";
    }
    const counts=Number.isInteger(value.current)&&Number.isInteger(value.total)
      ? " · "+value.current+" / "+value.total : "";
    el("inference-detail").textContent="已用 "+Number(value.elapsed_seconds||0).toFixed(1)+
      " 秒"+counts+(value.error ? " · "+value.error : "");
  }
  async function poll(ticket) {
    try {
      const value=await api("/progress");
      if (active!==ticket || ticket.done) return;
      // A previous operation, or another browser tab, cannot finish this bar.
      if (value.operation_id===ticket.id) {
        ticket.last=value;
        update(value);
      }
    } catch (_) {
      if (active===ticket && !ticket.done) {
        el("inference-detail").textContent="暂时无法读取进度；推理请求仍在进行。";
      }
    }
    if (active===ticket && !ticket.done) {
      ticket.timer=setTimeout(()=>poll(ticket),500);
    }
  }
  async function run(path, body) {
    const ticket={id:Date.now().toString(36)+"-"+Math.random().toString(36).slice(2),
      done:false, timer:null, last:null, started:Date.now()};
    active=ticket;
    update({stage:"正在提交推理请求",status:"running",elapsed_seconds:0});
    // Start the POST first. The independent progress endpoint never takes the solve lock.
    const request=api(path,{...body,progress_id:ticket.id});
    ticket.timer=setTimeout(()=>poll(ticket),100);
    try {
      const response=await request;
      if (active===ticket) update({stage:"completed",status:"completed",fraction:1,
        elapsed_seconds:(Date.now()-ticket.started)/1000});
      return response;
    } catch (err) {
      if (active===ticket) update({...ticket.last,stage:"推理请求失败",status:"failed",
        elapsed_seconds:(Date.now()-ticket.started)/1000,error:err.message});
      throw err;
    } finally {
      ticket.done=true;
      clearTimeout(ticket.timer);
    }
  }
  return {run};
};

window.crfCandidateSupport = {
  valid(value) {
    return typeof value==="number" && Number.isFinite(value) && value>=0 && value<=1;
  },
  percent(value) {
    if (!this.valid(value)) return "未计算";
    return value>0 && value<.001 ? "<0.1%" : (100*value).toFixed(1)+"%";
  },
  colors(value) {
    if (!this.valid(value)) return {background:"#f4f7fb",color:"#536176",borderColor:"#c5cfdb"};
    // Smooth monotone blue scale. Values are shared with the printed percentages.
    const t=Math.sqrt(value), low=[245,248,255], high=[30,64,175];
    const rgb=low.map((v,i)=>Math.round(v+(high[i]-v)*t));
    return {background:"rgb("+rgb.join(",")+")",color:t>.55?"#fff":"#18345b",
      borderColor:"rgb("+rgb.map(v=>Math.max(0,v-20)).join(",")+")"};
  }
};
