"""Builds the self-contained offline-portable FaithAudit Explorer 2.0 HTML dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from review_summarizer.data import read_json

DASHBOARD_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FaithAudit Explorer 2.0 · Review Summarization Research Lab</title>
<style>
:root{--bg:#0d121b;--panel:#151d2b;--panel2:#1b2537;--border:#2d3a50;--text:#edf2fa;--muted:#9fb0c8;--teal:#4cd3c2;--coral:#ff7f72;--amber:#f5b85c;--blue:#6da8ff;--violet:#b98eff;--green:#65d68a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:26px 22px 54px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:14px;flex-wrap:wrap;border-bottom:1px solid var(--border);padding-bottom:16px}
.kicker{color:var(--teal);font:700 11.5px/1.4 ui-monospace,Consolas,monospace;letter-spacing:2px;text-transform:uppercase}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.035em;margin:8px 0 4px;line-height:1.1}
h2{font-size:18px;margin:0 0 8px;letter-spacing:-.015em}
p{margin:6px 0 12px}
.muted,label,small{color:var(--muted)}
.tabs,.toolbar,.rowline{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.tabs{justify-content:flex-start;margin:18px 0 14px}
button,input,select{font:inherit;color:var(--text);background:#0f1622;border:1px solid #44536b;border-radius:8px;padding:8px 12px}
button{cursor:pointer;transition:border-color .15s,background .15s}
button:hover{border-color:var(--teal)}
button.active{background:var(--teal);color:#091318;border-color:transparent;font-weight:700}
button:disabled{opacity:.4;cursor:default}
.controls{display:grid;grid-template-columns:2fr 1.6fr 1.1fr;gap:12px;margin:14px 0}
input,select{width:100%;margin-top:4px}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:12px;margin:16px 0}
.card,section{background:var(--panel);border:1px solid var(--border);border-radius:13px;padding:16px}
.card{border-top:3px solid var(--accent,var(--teal))}
.kpi-val{font:700 24px ui-monospace,Consolas,monospace;color:var(--accent,var(--teal));margin:4px 0}
.sys-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:12px;margin:14px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font:600 11.5px ui-monospace,Consolas,monospace;margin-right:6px;margin-bottom:4px}
.b-ok{background:#12382c;color:#7cf2c8;border:1px solid #246854}
.b-warn{background:#3c2c12;color:#ffd07c;border:1px solid #755420}
.b-err{background:#421922;color:#ff9ba8;border:1px solid #8a2c40}
.b-term{background:#182b47;color:#9cc6ff;border:1px solid #2d4e7d}
.meter{display:grid;grid-template-columns:115px 1fr 48px;align-items:center;gap:8px;font-size:12.5px;margin:5px 0}
.track{height:7px;background:#263246;border-radius:4px;overflow:hidden}
.fill{height:100%;border-radius:4px}
.review-box{background:var(--panel2);border-radius:10px;padding:13px 15px;max-height:210px;overflow:auto;line-height:1.65;border:1px solid #27344a}
mark.sal{background:#1c3d5e;color:#d6ebff;padding:1px 4px;border-radius:4px}
.pred-title{font-size:17px;font-weight:700;margin:6px 0 8px;color:#fff}
.cal-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left}
th{color:var(--muted);font-weight:600}
td.num{font-family:ui-monospace,Consolas,monospace;text-align:right}
footer{margin-top:26px;font-size:13px;color:var(--muted);border-top:1px solid var(--border);padding-top:14px}
@media(max-width:860px){.controls,.cal-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<header>
  <div>
    <div class="kicker">FaithAudit Explorer 2.0 &nbsp;/&nbsp; CSE508 Research Overhaul</div>
    <h1>Beyond ROUGE: Faithfulness &amp; Product-Detail Audit</h1>
    <p class="muted">Compare recorded GPT-2 &amp; T5-small outputs against length-matched baselines and Entity-T5 + FaithRerank across 1,024 reviews (512 Fresh Test + 512 Untouched Holdout v2).</p>
  </div>
  <div id="apiStatus" class="badge b-term">Offline Replay Mode</div>
</header>

<div class="tabs">
  <button id="tabFresh" class="active">Fresh Test Split (512 · includes 24 audited)</button>
  <button id="tabHoldout">Holdout v2 Split (512 · brand-new untouched)</button>
  <button id="tabCalibration">72-Output Calibration &amp; Summary</button>
</div>

<div id="explorerView">
  <div class="controls">
    <label>Search review, title, or row ID
      <input id="search" type="search" placeholder="Try 38556, 12239, pump, coffee, dog">
    </label>
    <label>Diagnostic filter
      <select id="filter">
        <option value="all">All examples in split</option>
        <option value="audited">24 Pre-labeled Audited Rows (Fresh Test)</option>
        <option value="decoupled">ROUGE-Faithfulness Decoupling (High ROUGE, Low Entity Salience)</option>
        <option value="contradiction">High NLI Contradiction Risk (&gt;= 0.50)</option>
        <option value="cliche">Generic Cliché Collapse (Vanilla Model)</option>
        <option value="rerank_win">Entity-T5 + FaithRerank Beats Baseline (+0.15 FaithAudit)</option>
      </select>
    </label>
    <label>Highlight metric
      <select id="metric">
        <option value="faith_audit_score">FaithAudit Score</option>
        <option value="entity_salience_recall">Entity Salience Recall</option>
        <option value="rougeL">ROUGE-L F1</option>
        <option value="nli_entailment">NLI Entailment</option>
        <option value="nli_contradiction">NLI Contradiction</option>
        <option value="semantic_ref_sim">MiniLM Semantic Ref Sim</option>
      </select>
    </label>
  </div>

  <div class="toolbar">
    <strong id="matchCount"></strong>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button id="btnPump">Jump: Row 38556 (Syrup Pump)</button>
      <button id="btnDog">Jump: Row 12239 (Dog Illness)</button>
      <button id="btnExport">Export Filtered JSON ↓</button>
    </div>
  </div>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div id="detailPane">
    <div class="toolbar" style="margin:14px 0">
      <div><button id="prevBtn">← Previous</button> <button id="nextBtn">Next →</button></div>
      <strong id="posLabel"></strong>
      <small id="rowMeta" class="muted"></small>
    </div>

    <section>
      <div class="rowline">
        <span class="kicker" id="rowHeader"></span>
        <div id="salientChips"></div>
      </div>
      <div class="review-box" id="reviewText" style="margin:10px 0"></div>
      <small>Amazon Original Reference Title</small>
      <h2 id="refTitle" style="margin-top:3px"></h2>
      <div id="auditFacts"></div>
    </section>

    <div class="sys-grid" id="sysCards"></div>

    <section style="margin-top:14px">
      <h2>Live FaithAudit Title Tester</h2>
      <p class="muted">Type any candidate summary for the visible review above to inspect ROUGE-1/2/L, product-entity salience retention, lexical grounding, and polarity conflict (uses live neural MiniLM + DeBERTa NLI when served via <code>review-summarizer serve --neural</code>).</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <input id="candInput" placeholder="e.g., Torani syrup pump dispenses exact coffee amount" style="flex:1;min-width:260px;margin:0">
        <button id="candBtn" class="active">Analyze Title</button>
      </div>
      <div id="candResult" style="margin-top:12px"></div>
    </section>
  </div>
</div>

<div id="calibrationView" style="display:none">
  <div class="cal-grid">
    <section>
      <h2>Unsupported / Contradicted Detection (72 Audited Outputs)</h2>
      <p class="muted">Direct validation against the prespecified 24-review (72-summary) claim audit in <code>results/t5-comparison/detail_audit.json</code>.</p>
      <table id="calErrTable"></table>
    </section>
    <section>
      <h2>Fact Preservation Correlation (Spearman ρ, n=72)</h2>
      <p class="muted">Automated metrics ranked against the number of preselected product facts preserved (0, 1, or 2).</p>
      <table id="calFactTable"></table>
    </section>
  </div>
  <section style="margin-top:14px">
    <h2>Split Summary Table (Holdout v2 vs. Fresh Test)</h2>
    <table id="splitSummaryTable"></table>
  </section>
</div>

<footer>
  All metrics, predictions, NLI probabilities, and embeddings are computed from real model executions in <code>results/research-v2/</code>. Zero fabricated numbers. Offline single-file bundle.
</footer>
</main>
<script id="payload" type="application/json"><!--PAYLOAD--></script>
<script>
const PAYLOAD = JSON.parse(document.getElementById("payload").textContent);
const LABELS = {
  gpt2: ["GPT-2 (PR#2)", "#ff7f72"],
  t5_beam1: ["T5-small Greedy (PR#2)", "#f5b85c"],
  vanilla_t5_greedy: ["Vanilla T5-small (Greedy)", "#f5b85c"],
  vanilla_t5_beam4: ["Vanilla T5-small (Beam-4)", "#ff9e7d"],
  vanilla_t5_faith_rerank: ["Vanilla T5 + FaithRerank", "#b98eff"],
  entity_t5_greedy: ["Entity-T5-small (Greedy)", "#6da8ff"],
  entity_t5_faith_rerank: ["Entity-T5 + FaithRerank (Ours)", "#4cd3c2"],
  lead_4_words: ["Lead-4 (Length-Matched)", "#8b9db8"],
  lead_8_words: ["Lead-8 (Extractive)", "#788da8"],
  lead_16_words: ["Lead-16 (Extractive)", "#647a96"],
  tfidf_salient_span: ["TF-IDF Salient Span", "#65d68a"],
  mmr_minilm_span: ["MMR-MiniLM Span", "#46b3e6"]
};
const STOP = new Set(["a","an","and","are","as","at","be","but","by","for","from","has","have","i","in","is","it","its","my","of","on","or","that","the","they","this","to","was","were","with","you"]);
let currentSplit = "fresh";
let filtered = [];
let idx = 0;
let liveApi = false;

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const toks = s => (String(s).toLowerCase().match(/[a-z0-9]+/g) || []);
function rougeL(pred, ref) {
  const a = toks(pred), b = toks(ref);
  if (!a.length || !b.length) return 0;
  let prev = new Array(b.length + 1).fill(0);
  for (const w of a) {
    const cur = [0];
    for (let j = 1; j <= b.length; j++) cur.push(w === b[j-1] ? prev[j-1] + 1 : Math.max(prev[j], cur[j-1]));
    prev = cur;
  }
  return 2 * prev[b.length] / (a.length + b.length);
}
function activeRows() { return currentSplit === "fresh" ? PAYLOAD.fresh_examples : PAYLOAD.holdout_examples; }
function baselineKey() { return currentSplit === "fresh" ? "t5_beam1" : "vanilla_t5_greedy"; }

function applyFilters(jumpRow) {
  const q = $("search").value.trim().toLowerCase();
  const f = $("filter").value;
  const rows = activeRows();
  const base = baselineKey();
  filtered = rows.filter(r => {
    if (q && !(String(r.source_row).includes(q) || r.visible_review.toLowerCase().includes(q) || r.reference.toLowerCase().includes(q))) return false;
    const bm = r.systems[base];
    const em = r.systems["entity_t5_faith_rerank"];
    if (f === "audited") return Boolean(r.audit_facts);
    if (f === "decoupled") return bm && bm.rougeL >= 0.25 && bm.entity_salience_recall < 0.25;
    if (f === "contradiction") return Object.values(r.systems).some(s => s.nli_contradiction >= 0.50);
    if (f === "cliche") return bm && bm.is_generic_cliche === 1;
    if (f === "rerank_win") return bm && em && (em.faith_audit_score - bm.faith_audit_score) >= 0.15;
    return true;
  });
  idx = 0;
  if (jumpRow !== undefined) {
    const found = filtered.findIndex(r => r.source_row === jumpRow);
    if (found >= 0) idx = found;
  }
  renderAll();
}

function renderKPIs() {
  const metric = $("metric").value;
  const rows = filtered.length ? filtered : activeRows();
  const keys = currentSplit === "fresh"
    ? ["gpt2", "t5_beam1", "entity_t5_faith_rerank", "tfidf_salient_span", "lead_16_words"]
    : ["vanilla_t5_greedy", "entity_t5_greedy", "entity_t5_faith_rerank", "tfidf_salient_span", "mmr_minilm_span"];
  $("kpiGrid").innerHTML = keys.filter(k => rows[0] && rows[0].systems[k]).map(k => {
    const [name, color] = LABELS[k] || [k, "#4cd3c2"];
    const meanVal = rows.reduce((acc, r) => acc + (r.systems[k][metric] || 0), 0) / rows.length;
    const meanWords = rows.reduce((acc, r) => acc + (r.systems[k].word_count || 0), 0) / rows.length;
    return `<div class="card" style="--accent:${color}">
      <small>${esc(name)}</small>
      <div class="kpi-val">${meanVal.toFixed(4)}</div>
      <small>Mean ${esc(metric)} · ${meanWords.toFixed(1)} words</small>
    </div>`;
  }).join("");
}

function highlightReview(text, terms) {
  let html = esc(text);
  for (const t of (terms || [])) {
    if (t.length < 3) continue;
    const re = new RegExp(`\\b(${t.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&")})\\b`, "gi");
    html = html.replace(re, '<mark class="sal">$1</mark>');
  }
  return html;
}

function meter(label, val, color) {
  const pct = Math.max(0, Math.min(100, val * 100));
  return `<div class="meter"><span class="muted">${label}</span><div class="track"><div class="fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div><span style="text-align:right;font-family:monospace">${val.toFixed(3)}</span></div>`;
}

function renderDetail() {
  $("matchCount").textContent = `${filtered.length} of ${activeRows().length} reviews matched`;
  $("detailPane").style.display = filtered.length ? "block" : "none";
  if (!filtered.length) return;
  const r = filtered[idx];
  $("posLabel").textContent = `Example ${idx + 1} / ${filtered.length}`;
  $("prevBtn").disabled = idx === 0;
  $("nextBtn").disabled = idx >= filtered.length - 1;
  $("rowHeader").textContent = `Source Row #${r.source_row} · ${currentSplit === "fresh" ? "Fresh Test" : "Holdout v2"}`;
  $("rowMeta").textContent = r.audit_facts ? "Includes 2 preselected audit facts" : "Automated FaithAudit diagnostics";
  $("salientChips").innerHTML = (r.salient_terms || []).map(t => `<span class="badge b-term">${esc(t)}</span>`).join("");
  $("reviewText").innerHTML = highlightReview(r.visible_review, r.salient_terms);
  $("refTitle").textContent = r.reference;
  $("auditFacts").innerHTML = r.audit_facts
    ? `<div style="margin-top:8px"><small>Preselected Audit Facts (Labeled Before Predictions):</small><ul style="margin:4px 0 0 18px">${r.audit_facts.map(f => `<li>${esc(f.fact)} <small class="muted">("${esc(f.evidence)}")</small></li>`).join("")}</ul></div>`
    : "";

  const order = currentSplit === "fresh"
    ? ["entity_t5_faith_rerank", "entity_t5_greedy", "t5_beam1", "gpt2", "tfidf_salient_span", "mmr_minilm_span", "lead_4_words", "lead_16_words"]
    : ["entity_t5_faith_rerank", "entity_t5_greedy", "vanilla_t5_faith_rerank", "vanilla_t5_greedy", "vanilla_t5_beam4", "tfidf_salient_span", "mmr_minilm_span", "lead_4_words", "lead_16_words"];

  $("sysCards").innerHTML = order.filter(k => r.systems[k]).map(k => {
    const s = r.systems[k];
    const [name, color] = LABELS[k] || [k, "#4cd3c2"];
    const badges = [];
    if (s.nli_contradiction >= 0.50) badges.push('<span class="badge b-err">NLI Contradiction Risk</span>');
    else if (s.nli_entailment >= 0.50) badges.push('<span class="badge b-ok">NLI Supported</span>');
    if (s.polarity_conflict > 0.25) badges.push('<span class="badge b-err">Polarity Flip</span>');
    if (s.is_generic_cliche) badges.push('<span class="badge b-warn">Generic Cliché</span>');
    if (s.matched_terms && s.matched_terms.length) badges.push(`<span class="badge b-term">Entities: ${esc(s.matched_terms.join(", "))}</span>`);

    return `<div class="card" style="--accent:${color}">
      <div class="rowline"><strong style="color:${color}">${esc(name)}</strong><small>${s.word_count} words</small></div>
      <div class="pred-title">${esc(s.prediction || "(empty)")}</div>
      <div style="margin-bottom:8px">${badges.join("")}</div>
      ${meter("FaithAudit", s.faith_audit_score, "#4cd3c2")}
      ${meter("Entity Salience", s.entity_salience_recall, "#65d68a")}
      ${meter("NLI Entailment", s.nli_entailment, "#6da8ff")}
      ${meter("NLI Contradict", s.nli_contradiction, "#ff7f72")}
      ${meter("ROUGE-L F1", s.rougeL, "#f5b85c")}
    </div>`;
  }).join("");
  $("candResult").innerHTML = "";
}

function renderCalibration() {
  const cal = PAYLOAD.calibration;
  if (!cal) return;
  const errRows = Object.entries(cal.error_detection_all_72).sort((a, b) => b[1].roc_auc - a[1].roc_auc);
  $("calErrTable").innerHTML = `<tr><th>Signal</th><th class="num">All-72 ROC-AUC</th><th class="num">Gen-48 ROC-AUC</th><th class="num">All-72 PR-AUC</th></tr>` +
    errRows.map(([k, v]) => {
      const g = (cal.error_detection_generative_48 && cal.error_detection_generative_48[k]) ? cal.error_detection_generative_48[k].roc_auc.toFixed(3) : "—";
      return `<tr><td><code>${esc(k)}</code></td><td class="num">${v.roc_auc.toFixed(3)}</td><td class="num">${g}</td><td class="num">${v.pr_auc.toFixed(3)}</td></tr>`;
    }).join("");

  const factRows = Object.entries(cal.fact_preservation_spearman).sort((a, b) => b[1].spearman_rho - a[1].spearman_rho);
  $("calFactTable").innerHTML = `<tr><th>Metric</th><th class="num">Spearman ρ</th><th class="num">p-value</th></tr>` +
    factRows.map(([k, v]) => `<tr><td><code>${esc(k)}</code></td><td class="num">${v.spearman_rho >= 0 ? "+" : ""}${v.spearman_rho.toFixed(3)}</td><td class="num">${v.p_value.toExponential(2)}</td></tr>`).join("");

  const hs = PAYLOAD.holdout_summary || {};
  $("splitSummaryTable").innerHTML = `<tr><th>System (Holdout v2, n=512)</th><th class="num">Words</th><th class="num">ROUGE-L</th><th class="num">Entity Salience</th><th class="num">NLI Entail</th><th class="num">NLI Contra %</th><th class="num">Cliché %</th><th class="num">FaithAudit</th></tr>` +
    Object.entries(hs).map(([k, v]) => {
      const [name] = LABELS[k] || [k];
      return `<tr><td><strong>${esc(name)}</strong></td>
        <td class="num">${v.word_count.mean.toFixed(2)}</td>
        <td class="num">${v.rougeL.mean.toFixed(4)}</td>
        <td class="num">${v.entity_salience_recall.mean.toFixed(4)}</td>
        <td class="num">${v.nli_entailment.mean.toFixed(4)}</td>
        <td class="num">${(v.nli_contradicted_flag.mean * 100).toFixed(1)}%</td>
        <td class="num">${(v.is_generic_cliche.mean * 100).toFixed(1)}%</td>
        <td class="num"><strong>${v.faith_audit_score.mean.toFixed(4)}</strong></td></tr>`;
    }).join("");
}

async function analyzeCandidate() {
  if (!filtered.length) return;
  const r = filtered[idx];
  const cand = $("candInput").value.trim();
  if (!cand) { $("candResult").innerHTML = '<small class="muted">Enter a title above first.</small>'; return; }
  if (liveApi) {
    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({review: r.visible_review, summary: cand, reference: r.reference})
      });
      if (resp.ok) {
        const d = await resp.json();
        $("candResult").innerHTML = `<div class="badge b-ok">Live Server FaithAudit</div>
          ${meter("FaithAudit", d.faith_audit_score, "#4cd3c2")}
          ${meter("Entity Salience", d.entity_salience_recall, "#65d68a")}
          ${d.nli_entailment !== undefined ? meter("NLI Entailment", d.nli_entailment, "#6da8ff") : ""}
          ${d.nli_contradiction !== undefined ? meter("NLI Contradict", d.nli_contradiction, "#ff7f72") : ""}
          ${meter("ROUGE-L F1", d.rougeL || 0, "#f5b85c")}`;
        return;
      }
    } catch (_) {}
  }
  const rl = rougeL(cand, r.reference);
  const cToks = toks(cand).filter(t => t.length > 1 && !STOP.has(t));
  const rSet = new Set(toks(r.visible_review));
  const ground = cToks.length ? cToks.filter(t => rSet.has(t)).length / cToks.length : 0;
  const salHits = (r.salient_terms || []).filter(t => cToks.includes(t));
  const salRate = (r.salient_terms && r.salient_terms.length) ? salHits.length / r.salient_terms.length : 0;
  $("candResult").innerHTML = `<div class="badge b-term">Local Browser Scorer</div>
    ${meter("ROUGE-L F1", rl, "#f5b85c")}
    ${meter("Source Grounding", ground, "#6da8ff")}
    ${meter("Salient Term Hit", salRate, "#65d68a")}
    <small class="muted">Matched salient terms: ${esc(salHits.join(", ") || "none")}</small>`;
}

function renderAll() { renderKPIs(); renderDetail(); }

$("tabFresh").onclick = () => {
  currentSplit = "fresh";
  $("tabFresh").classList.add("active"); $("tabHoldout").classList.remove("active"); $("tabCalibration").classList.remove("active");
  $("explorerView").style.display = "block"; $("calibrationView").style.display = "none";
  applyFilters(38556);
};
$("tabHoldout").onclick = () => {
  currentSplit = "holdout";
  $("tabHoldout").classList.add("active"); $("tabFresh").classList.remove("active"); $("tabCalibration").classList.remove("active");
  $("explorerView").style.display = "block"; $("calibrationView").style.display = "none";
  applyFilters();
};
$("tabCalibration").onclick = () => {
  $("tabCalibration").classList.add("active"); $("tabFresh").classList.remove("active"); $("tabHoldout").classList.remove("active");
  $("explorerView").style.display = "none"; $("calibrationView").style.display = "block";
  renderCalibration();
};
$("search").oninput = () => applyFilters();
$("filter").onchange = () => applyFilters();
$("metric").onchange = () => renderKPIs();
$("prevBtn").onclick = () => { if (idx > 0) { idx--; renderDetail(); } };
$("nextBtn").onclick = () => { if (idx < filtered.length - 1) { idx++; renderDetail(); } };
$("btnPump").onclick = () => { $("tabFresh").click(); $("search").value = ""; $("filter").value = "all"; applyFilters(38556); };
$("btnDog").onclick = () => { $("tabFresh").click(); $("search").value = ""; $("filter").value = "all"; applyFilters(12239); };
$("candBtn").onclick = analyzeCandidate;
$("btnExport").onclick = () => {
  const blob = new Blob([JSON.stringify({split: currentSplit, count: filtered.length, examples: filtered}, null, 2)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `faith-audit-${currentSplit}.json`; a.click();
};

if (location.protocol.startsWith("http")) {
  fetch("/health").then(r => r.ok ? r.json() : null).then(d => {
    if (d && d.status === "ok") {
      liveApi = true;
      $("apiStatus").textContent = d.neural_enabled ? "Live API · Neural NLI + MiniLM Active" : "Live API · Lexical FaithAudit Active";
      $("apiStatus").className = "badge b-ok";
    }
  }).catch(() => {});
}
renderCalibration();
applyFilters(38556);
</script>
</body>
</html>
"""


def build_faith_audit_dashboard(repo_root: str | Path) -> Path:
    """Assemble demo/faith-audit-dashboard.html from recorded Phase A + Phase B JSON artifacts."""
    root = Path(repo_root).resolve()
    phase_a = read_json(root / "results/research-v2/fresh_test_faith_audit.json")
    holdout = read_json(root / "results/research-v2/holdout_v2_evaluation.json")
    posthoc_path = root / "results/research-v2/fresh_test_posthoc_entity_t5.json"
    facts_by_row = {
        int(item["source_row"]): item["facts"]
        for item in read_json(root / "results/t5-comparison/detail_facts.json")["examples"]
    }

    posthoc_by_row: dict[int, dict[str, Any]] = {}
    if posthoc_path.exists():
        for entry in read_json(posthoc_path)["per_example"]:
            posthoc_by_row[int(entry["source_row"])] = entry

    fresh_examples: list[dict[str, Any]] = []
    for ex in phase_a["examples"]:
        rid = int(ex["source_row"])
        systems = dict(ex["systems"])
        if rid in posthoc_by_row:
            systems["entity_t5_greedy"] = posthoc_by_row[rid]["entity_t5_greedy"]
            systems["entity_t5_faith_rerank"] = posthoc_by_row[rid]["entity_t5_faith_rerank"]
        item: dict[str, Any] = {
            "source_row": rid,
            "visible_review": ex["visible_review"],
            "reference": ex["reference"],
            "salient_terms": ex["salient_terms"],
            "systems": systems,
        }
        if rid in facts_by_row:
            item["audit_facts"] = facts_by_row[rid]
        fresh_examples.append(item)

    payload = {
        "calibration": phase_a["audit_calibration_72"],
        "holdout_summary": holdout["systems"],
        "fresh_examples": fresh_examples,
        "holdout_examples": holdout["examples"],
    }
    safe_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = DASHBOARD_HTML_TEMPLATE.replace("<!--PAYLOAD-->", safe_json)

    out_path = root / "demo/faith-audit-dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
