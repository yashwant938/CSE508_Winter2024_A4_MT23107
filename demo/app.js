"use strict";
const byId = id => document.getElementById(id);
const systems = [
  ["gpt2", "GPT-2", "#ff9987"],
  ["t5_beam1", "T5-small", "#83d8c2"],
  ["lead_16_words", "Lead-16", "#b5b7ff"]
];
const rows = JSON.parse(byId("data").textContent);
const words = text => text.toLowerCase().match(/[a-z0-9]+/g) || [];
function score(title, reference) {
  const a = words(title), b = words(reference);
  const counts = new Map();
  for (const w of b) counts.set(w, (counts.get(w) || 0) + 1);
  let overlap = 0, previous = Array(b.length + 1).fill(0);
  for (const w of a) {
    if (counts.get(w)) { overlap++; counts.set(w, counts.get(w) - 1); }
    const current = [0];
    b.forEach((v, i) => current.push(w === v ? previous[i] + 1 : Math.max(previous[i+1], current[i])));
    previous = current;
  }
  const scale = 2 / (a.length + b.length || 1);
  return [overlap * scale, previous[b.length] * scale];
}
function add(parent, tag, text, cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}
function matches(r, group, metric) {
  const a = r.scores.gpt2[metric], b = r.scores.t5_beam1[metric];
  switch (group) {
    case "audit": return !!r.audit;
    case "flag": return !!r.audit && Object.values(r.audit).some(x =>
      x.claims.some(c => ["unsupported","contradicted"].includes(c.verdict)));
    case "gpt": return a > b;
    case "t5": return b > a;
    case "tie": return a === b;
    case "base": return r.scores.lead_16_words[metric] > Math.max(a,b);
    default: return true;
  }
}
let selection = [], index = 0;
function refresh(preferred) {
  const query = byId("search").value.trim().toLowerCase();
  const group = byId("group").value, metric = byId("metric").value;
  selection = rows.filter(r => matches(r, group, metric) &&
    [r.source_row,r.visible_review,r.reference,...Object.values(r.predictions)].join(" ").toLowerCase().includes(query));
  index = Math.max(0,selection.findIndex(r => r.source_row === preferred));
  const n = selection.length;
  byId("count").textContent = n ? "Mean scores · " + n + " of " + rows.length + " reviews" : "No matches. Try another group or search.";
  byId("means").replaceChildren();
  byId("wins").textContent = "";
  byId("detail").hidden = !n;
  if (!n) return;
  for (const [key,name,color] of systems) {
    const mean = selection.reduce((s,r) => s + r.scores[key][metric],0) / n;
    const card = add(byId("means"),"article","");
    card.style.setProperty("--accent",color);
    add(card,"h2",name);
    add(card,"strong",mean.toFixed(4),"score");
    add(add(card,"div","","track"),"div","","bar").style.width = mean*100 + "%";
  }
  const counts = ["gpt","tie","t5"].map(g => selection.filter(r => matches(r,g,metric)).length);
  byId("wins").textContent = "GPT-2 wins " + counts[0] + "   ·   Ties " + counts[1] + "   ·   T5-small wins " + counts[2];
  show();
}
function show() {
  const r = selection[index], metric = byId("metric").value;
  byId("prev").disabled = !index;
  byId("next").disabled = index === selection.length - 1;
  byId("position").textContent = (index+1) + " / " + selection.length;
  byId("row").textContent = "Model input · Row " + r.source_row;
  byId("review").textContent = r.visible_review;
  byId("review").scrollTop = 0;
  byId("reference").textContent = r.reference;
  byId("facts").replaceChildren();
  if (r.facts) {
    const details = add(byId("facts"),"details","");
    add(details,"summary","Two facts selected before prediction");
    for (const f of r.facts) add(details,"p",f.fact + " Evidence — “" + f.evidence + "”");
  }
  byId("cards").replaceChildren();
  for (const [key,name,color] of systems) {
    const card = add(byId("cards"),"article","");
    card.style.setProperty("--accent",color);
    add(card,"small",name + " · " + byId("metric").selectedOptions[0].text + " " + r.scores[key][metric].toFixed(4));
    add(card,"p",r.predictions[key] || "(empty output)","title");
    if (r.audit) {
      const a = r.audit[key];
      add(card,"b",a.facts_preserved.filter(Boolean).length + " / 2 facts retained");
      add(card,"p",a.coverage_rationale,"muted");
      const detail = add(card,"details","");
      add(detail,"summary","Inspect claims (" + a.claims.length + ")");
      for (const c of a.claims) {
        add(detail,"b",c.verdict + " · " + c.claim);
        add(detail,"p",c.reason + (c.evidence ? " Evidence — “" + c.evidence + "”" : ""));
      }
    } else add(card,"small","No claim audit for this review");
  }
  byId("candidate").value = "";
  byId("result").textContent = "";
}
byId("candidate").oninput = () => {
  const value = byId("candidate").value;
  const [one,long] = score(value,selection[index].reference);
  byId("result").textContent = value.trim() ? "ROUGE-1 F1 " + one.toFixed(4) + " · ROUGE-L F1 " + long.toFixed(4) : "";
};
byId("prev").onclick = () => { index--; show(); };
byId("next").onclick = () => { index++; show(); };
byId("search").oninput = () => refresh();
byId("group").onchange = () => refresh();
byId("metric").onchange = () => refresh(selection[index]?.source_row);
byId("reset").onclick = () => {
  byId("search").value = "";
  byId("group").value = "all";
  byId("metric").value = "rougeL";
  refresh(38556);
};
byId("save").onclick = () => {
  const data = {metric:byId("metric").value,group:byId("group").value,search:byId("search").value,examples:selection};
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  link.download = "review-selection.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),10000);
};
refresh(38556);
