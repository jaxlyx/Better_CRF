"use strict";
(() => {
  const database = JSON.parse(document.getElementById("crf21-knowledge-data").textContent);
  window.createNeuronKnowledgePanel = function ({el}) {
    let current = null, inspected = null;
    const entries = database.neurons;
    function description(name) {
      return entries[name]?.summary || (name === "__unassigned__" ?
        "身份未分配，暂无对应知识。" : "身份未收录，暂无可核对资料。");
    }
    function draw(name) {
      inspected = name;
      const entry = entries[name];
      el("knowledge-identity").textContent = name === "__unassigned__" ? "未分配" : (name || "未选择 ROI");
      el("knowledge-context").textContent = !current ? "" : name === current.prediction ?
        (current.lock === "manual" ? "当前人工身份" : current.lock === "pose_anchor" ?
          "当前姿势锚点" : "当前模型身份") : "候选资料预览";
      el("knowledge-summary").textContent = current ? description(name) : "选择 ROI 后显示身份资料。";
      el("knowledge-sources").replaceChildren();
      if (!entry) {
        el("knowledge-evidence").textContent = "";
        return;
      }
      el("knowledge-evidence").textContent = entry.function_status === "unknown" ?
        "功能未明：此处资料尚不足以归纳确定功能。" :
        entry.function_status === "tentative" ? "功能描述仍带推测性，请结合来源核对。" :
        "类型与功能按神经元类别归纳；连接按具体左右细胞列出。";
      for (const key of entry.sources) {
        const reference = database.sources[key];
        if (!reference) continue;
        const item = document.createElement("li"), link = document.createElement("a");
        link.textContent = reference.title;
        link.href = reference.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.appendChild(link);
        el("knowledge-sources").appendChild(item);
      }
    }
    function select(name) {
      if (!current || !name) return;
      const selector = el("knowledge-candidate");
      if (![...selector.children].some(option => option.value === name)) {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name + " · 手动预览";
        selector.appendChild(option);
      }
      selector.value = name;
      draw(name);
    }
    function show(roi) {
      current = roi || null;
      const selector = el("knowledge-candidate");
      selector.replaceChildren();
      selector.disabled = !current;
      if (current) {
        const names = [...new Set([current.prediction, ...(current.topk || [])])];
        for (const name of names) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = (name === "__unassigned__" ? "未分配" : name) +
            (name === current.prediction ? " · 当前身份" : " · Top5 候选");
          selector.appendChild(option);
        }
        selector.value = current.prediction;
      }
      draw(current?.prediction || null);
    }
    el("knowledge-candidate").onchange = () => draw(el("knowledge-candidate").value);
    el("knowledge-method").textContent = database.method.short_explanation;
    show(null);
    return {show, select, description, getInspected: () => inspected};
  };
})();
