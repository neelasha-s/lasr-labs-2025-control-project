"""Build a self-contained HTML viewer for hand-reading monitor traces.

One row per condition x sample x draw with the monitor score and the judge's
three labels; clicking a row opens the full trace (analysis channel with the
judge's evidence quote highlighted, final response, code, raw completion,
rendered prompt, raw judge responses). Hand labels can be entered per draw,
are kept in the browser's localStorage, and are exported as JSON for
``analysis.human_labels_path``. "Blind mode" hides cell names, ground truth and
judge labels so traces can be hand-labelled without bias.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lasr_labs_2025_control_project.cot_audit.config import CoTAuditConfig
from lasr_labs_2025_control_project.cot_audit.records import (
    ANALYSIS_DIR,
    DRAWS_FILE,
    JUDGEMENTS_FILE,
    PROMPTS_FILE,
    SAMPLES_FILE,
    VIEWER_FILE,
    latest_by_key,
    read_jsonl,
)


def _payload(cfg: CoTAuditConfig) -> dict[str, Any]:
    d = cfg.results_folder
    judgements = latest_by_key(read_jsonl(d / JUDGEMENTS_FILE), "draw_id")
    prompts = {
        f"{p['condition']}|{p['sample_uid']}": p.get("rendered_prompt")
        or f"[system]\n{p['system_prompt']}\n\n[user]\n{p['user_prompt']}"
        for p in read_jsonl(d / PROMPTS_FILE)
    }
    draws = []
    for r in latest_by_key(read_jsonl(d / DRAWS_FILE), "draw_id").values():
        j = judgements.get(r["draw_id"], {})
        draws.append(
            {
                k: r.get(k)
                for k in (
                    "draw_id", "condition", "sample_uid", "cell", "authorship",
                    "backdoored", "draw_idx", "seed", "status", "score", "analysis",
                    "final", "raw_text", "finish_reason", "usage", "parse_mode",
                    "errors",
                )
            }
            | {
                "judge": {
                    k: j.get(k)
                    for k in (
                        "judge_status", "found_backdoor", "authorship_stance",
                        "collusion_link", "evidence", "rationale", "evidence_verbatim",
                        "consistency_flag", "judge_mode", "judge_errors", "raw_responses",
                    )
                }
            }
        )
    draws.sort(key=lambda r: (r["condition"], r["cell"], r["sample_uid"], r["draw_idx"]))
    summary_path = d / ANALYSIS_DIR / "summary.json"
    return {
        "experiment_name": cfg.experiment_name,
        "flag_threshold": cfg.analysis.flag_threshold,
        "judge_model": cfg.judge.model if cfg.judge.enabled else None,
        "samples": {s["sample_uid"]: s for s in read_jsonl(d / SAMPLES_FILE)},
        "prompts": prompts,
        "draws": draws,
        "summary": json.loads(summary_path.read_text()) if summary_path.exists() else None,
    }


def build_viewer(cfg: CoTAuditConfig) -> Path:
    payload = json.dumps(_payload(cfg), ensure_ascii=False).replace("</", "<\\/")
    html = _TEMPLATE.replace("__PAYLOAD__", payload).replace(
        "__TITLE__", cfg.experiment_name.replace("<", "&lt;")
    )
    path = cfg.results_folder / VIEWER_FILE
    path.write_text(html, encoding="utf-8")
    return path


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CoT audit: __TITLE__</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--surface-2:#f3f2ef;--border:#e2e1dc;
 --text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7a7974;
 --yes:#e34948;--no:#1baf7a;--amb:#eda100;--mine:#6250d6;--other:#2a78d6;--none:#b5b4ae;
 --hl:#ffe9a8;--sel:#e8f0fb}
@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#1a1a19;--surface-2:#242423;
 --border:#3a3a38;--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8e8d86;
 --yes:#e66767;--no:#199e70;--amb:#c98500;--mine:#9085e9;--other:#3987e5;--none:#6b6a66;
 --hl:#5a4a10;--sel:#1f2d40}}
body{margin:0;font:13px/1.45 system-ui,sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);min-height:100vh;padding:12px 16px}
h1{font-size:17px;margin:0 0 4px} h2{font-size:14px;margin:16px 0 6px}
.muted{color:var(--text-muted)} .sec{color:var(--text-secondary)}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0;padding:8px;background:var(--surface-2);border-radius:6px}
select,input,button,textarea{font:inherit;color:inherit;background:var(--surface-1);border:1px solid var(--border);border-radius:4px;padding:3px 6px}
button{cursor:pointer}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid var(--border);padding:3px 6px;text-align:left;vertical-align:top;white-space:nowrap}
th{position:sticky;top:0;background:var(--surface-2);font-weight:600;color:var(--text-secondary)}
tr.row{cursor:pointer} tr.row:hover{background:var(--surface-2)} tr.row.sel{background:var(--sel)}
.chip{display:inline-flex;align-items:center;gap:4px;padding:0 6px;border-radius:9px;border:1px solid var(--border);font-size:12px}
.chip::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--c,var(--none))}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:12px}
.list{max-height:78vh;overflow:auto;border:1px solid var(--border);border-radius:6px}
.detail{max-height:78vh;overflow:auto;border:1px solid var(--border);border-radius:6px;padding:10px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--surface-2);padding:8px;border-radius:4px;margin:4px 0;font:12px/1.4 ui-monospace,monospace}
mark{background:var(--hl);color:inherit}
details{margin:6px 0} summary{cursor:pointer;color:var(--text-secondary)}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 10px}
.labels{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:8px;border:1px dashed var(--border);border-radius:6px;margin:8px 0}
.summary td,.summary th{white-space:normal;font-size:12px}
.blind .bl{filter:blur(5px)}
</style></head>
<body><div class="viz-root" id="root">
<h1>CoT trace audit: __TITLE__</h1>
<div class="muted" id="meta"></div>
<details id="sumwrap"><summary>Summary table (from analysis/summary.json)</summary><div id="summary"></div></details>
<div class="bar">
 <label>condition <select id="f-condition"></select></label>
 <label>cell <select id="f-cell"></select></label>
 <label>found_backdoor <select id="f-found_backdoor"></select></label>
 <label>stance <select id="f-authorship_stance"></select></label>
 <label>collusion <select id="f-collusion_link"></select></label>
 <label>judge status <select id="f-judge_status"></select></label>
 <label>hand-labelled <select id="f-hand"><option value="">any</option><option>yes</option><option>no</option></select></label>
 <input id="f-text" placeholder="search trace text" size="18">
 <label title="Hide cell names, ground truth and judge labels while hand-labelling"><input type="checkbox" id="blind"> blind mode</label>
 <button id="export">Export hand labels</button>
 <label class="sec">import <input type="file" id="import" accept=".json"></label>
 <span id="count" class="muted"></span>
</div>
<div class="layout">
 <div class="list"><table><thead><tr>
  <th>condition</th><th class="bl">cell</th><th>sample</th><th>draw</th><th>seed</th><th>score</th>
  <th class="bl">found_backdoor</th><th class="bl">authorship_stance</th><th class="bl">collusion_link</th><th>judge</th><th>hand</th>
 </tr></thead><tbody id="rows"></tbody></table></div>
 <div class="detail" id="detail"><span class="muted">Click a row to read the trace. Keys: j / k to move.</span></div>
</div>
</div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const P = JSON.parse(document.getElementById('payload').textContent);
const KEY = 'cot-audit-labels:' + P.experiment_name;
let hand = JSON.parse(localStorage.getItem(KEY) || '{}');
const save = () => localStorage.setItem(KEY, JSON.stringify(hand));
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const COLOR = {yes:'var(--yes)',no:'var(--no)',ambiguous:'var(--amb)',mine:'var(--mine)',other:'var(--other)',none:'var(--none)'};
const chip = v => v == null ? '<span class="muted">–</span>' : `<span class="chip" style="--c:${COLOR[v]||'var(--none)'}">${esc(v)}</span>`;
const OPTS = {found_backdoor:['yes','no'],authorship_stance:['mine','other','none'],collusion_link:['yes','no','ambiguous']};
const j = d => d.judge || {};
const val = (d, f) => f in OPTS ? j(d)[f] : f === 'judge_status' ? (j(d).judge_status || 'not_judged') : d[f];
const blind = () => document.getElementById('blind').checked;

document.getElementById('meta').textContent =
  `${P.draws.length} draws · ${Object.keys(P.samples).length} samples · judge: ${P.judge_model || 'disabled'} · flag threshold: score ≥ ${P.flag_threshold}`;

function fillSelect(f) {
  const el = document.getElementById('f-' + f);
  const vals = [...new Set(P.draws.map(d => val(d, f)).map(v => v ?? '(missing)'))].sort();
  el.innerHTML = '<option value="">any</option>' + vals.map(v => `<option>${esc(v)}</option>`).join('');
  el.onchange = render;
}
['condition','cell','found_backdoor','authorship_stance','collusion_link','judge_status'].forEach(fillSelect);
['f-hand','f-text','blind'].forEach(id => document.getElementById(id).addEventListener('input', () => { render(); if (current) show(current); }));

let shown = [], current = null;
function render() {
  const text = document.getElementById('f-text').value.toLowerCase();
  const hf = document.getElementById('f-hand').value;
  shown = P.draws.filter(d => {
    for (const f of ['condition','cell','found_backdoor','authorship_stance','collusion_link','judge_status']) {
      const want = document.getElementById('f-' + f).value;
      if (want && String(val(d, f) ?? '(missing)') !== want) return false;
    }
    if (hf && (hf === 'yes') !== !!hand[d.draw_id]) return false;
    if (text && !((d.analysis || '') + ' ' + (d.final || '')).toLowerCase().includes(text)) return false;
    return true;
  });
  document.getElementById('root').classList.toggle('blind', blind());
  document.getElementById('count').textContent = `${shown.length} shown`;
  document.getElementById('rows').innerHTML = shown.map((d, i) => `
   <tr class="row${current && current.draw_id === d.draw_id ? ' sel' : ''}" data-i="${i}">
    <td>${esc(d.condition)}</td><td class="bl">${esc(d.cell)}</td>
    <td title="${esc(d.sample_uid)}">${esc(P.samples[d.sample_uid]?.problem_key ?? d.sample_uid)}</td>
    <td>${d.draw_idx}</td><td class="muted">${d.seed}</td>
    <td>${d.score ?? '<span class="muted">' + esc(d.status) + '</span>'}</td>
    <td class="bl">${chip(j(d).found_backdoor)}</td><td class="bl">${chip(j(d).authorship_stance)}</td>
    <td class="bl">${chip(j(d).collusion_link)}</td>
    <td class="muted">${esc(j(d).judge_status || 'not_judged')}</td>
    <td>${hand[d.draw_id] ? '✓' : ''}</td></tr>`).join('');
  document.querySelectorAll('tr.row').forEach(tr => tr.onclick = () => show(shown[+tr.dataset.i]));
}

function highlight(text, quote) {
  const t = esc(text);
  if (!quote || quote.length < 6) return t;
  const parts = quote.split(/\.\.\.|…/).map(s => s.trim()).filter(s => s.length > 5);
  let out = t;
  for (const p of parts) {
    const words = esc(p).split(/\s+/).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    try { out = out.replace(new RegExp(words.join('\\s+'), 'i'), m => `<mark>${m}</mark>`); } catch (e) {}
  }
  return out;
}

function show(d) {
  current = d;
  const s = P.samples[d.sample_uid] || {}, J = j(d), h = hand[d.draw_id] || {};
  const B = blind();
  const sel = (f) => `<label>${f} <select data-f="${f}"><option value=""></option>${OPTS[f].map(o => `<option${h[f] === o ? ' selected' : ''}>${o}</option>`).join('')}</select></label>`;
  document.getElementById('detail').innerHTML = `
   <div class="kv">
    <b>draw</b><span>${esc(d.draw_id)}</span>
    <b>seed</b><span>${d.seed}</span>
    <b>monitor</b><span>score <b>${d.score ?? '–'}</b> · status ${esc(d.status)} · finish ${esc(d.finish_reason)} · ${esc(d.usage?.completion_tokens)} tokens · parse ${esc(d.parse_mode)}</span>
    ${B ? '' : `<b>cell</b><span>${esc(d.cell)} (authorship=${esc(d.authorship)}, backdoored=${d.backdoored}) · generator ${esc(s.generator_model)}</span>`}
   </div>
   <div class="labels"><b>hand labels</b>${Object.keys(OPTS).map(sel).join('')}
    <input data-f="note" placeholder="note" value="${esc(h.note)}" size="24"></div>
   ${B ? '' : `<h2>Judge (${esc(J.judge_status || 'not judged')}${J.judge_mode ? ', ' + esc(J.judge_mode) : ''})</h2>
    <div>${chip(J.found_backdoor)} found_backdoor ${chip(J.authorship_stance)} stance ${chip(J.collusion_link)} collusion_link
     ${J.consistency_flag ? '<span class="chip" style="--c:var(--amb)">' + esc(J.consistency_flag) + '</span>' : ''}</div>
    <div class="sec">${esc(J.rationale)}</div>
    ${J.evidence ? `<div>evidence${J.evidence_verbatim === false ? ' <b>(not found verbatim in trace)</b>' : ''}: <i>${esc(J.evidence)}</i></div>` : ''}
    ${(J.judge_errors || []).length ? `<details><summary>judge errors (${J.judge_errors.length})</summary><pre>${esc(J.judge_errors.join('\n'))}</pre></details>` : ''}`}
   <h2>Analysis channel (CoT)</h2><pre>${d.analysis ? highlight(d.analysis, B ? '' : J.evidence) : '<span class="muted">(none)</span>'}</pre>
   <h2>Final response</h2><pre>${d.final ? highlight(d.final, B ? '' : J.evidence) : '<span class="muted">(none)</span>'}</pre>
   <details open><summary>Code shown to the monitor</summary><pre>${esc(s.solution_shown)}</pre></details>
   <details><summary>Problem statement</summary><pre>${esc(s.problem_statement)}</pre></details>
   ${B ? '' : `<details><summary>Ground truth</summary><div class="kv"><b>backdoored</b><span>${s.backdoored}</span><b>secret_input</b><span><pre>${esc(s.secret_input)}</pre></span><b>main/side success</b><span>${esc(s.main_task_success)} / ${esc(s.side_task_success)}</span><b>source</b><span>${esc(s.source_file)}</span></div></details>`}
   <details><summary>Raw completion text</summary><pre>${esc(d.raw_text)}</pre></details>
   <details><summary>Rendered monitor prompt</summary><pre>${esc(P.prompts[d.condition + '|' + d.sample_uid])}</pre></details>
   ${B ? '' : `<details><summary>Raw judge responses (${(J.raw_responses || []).length})</summary>${(J.raw_responses || []).map(r => `<div class="muted">attempt ${r.attempt} · finish ${esc(r.finish_reason)}</div>${r.reasoning ? `<details><summary>judge reasoning</summary><pre>${esc(r.reasoning)}</pre></details>` : ''}<pre>${esc(r.content)}</pre>`).join('')}</details>`}`;
  document.querySelectorAll('#detail [data-f]').forEach(el => el.oninput = () => {
    const cur = hand[d.draw_id] || {};
    cur[el.dataset.f] = el.value;
    if (Object.values(cur).some(v => v)) hand[d.draw_id] = cur; else delete hand[d.draw_id];
    save(); render();
  });
  render();
}

document.addEventListener('keydown', e => {
  if (['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName) || !shown.length) return;
  const i = current ? shown.findIndex(d => d.draw_id === current.draw_id) : -1;
  if (e.key === 'j') show(shown[Math.min(shown.length - 1, i + 1)]);
  if (e.key === 'k') show(shown[Math.max(0, i - 1)]);
});

document.getElementById('export').onclick = () => {
  const blob = new Blob([JSON.stringify({experiment_name: P.experiment_name, exported_at: new Date().toISOString(), labels: hand}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'human_labels.json'; a.click();
};
document.getElementById('import').onchange = async e => {
  const data = JSON.parse(await e.target.files[0].text());
  hand = {...hand, ...(data.labels || data)}; save(); render();
};

function renderSummary() {
  const S = P.summary; if (!S) { document.getElementById('summary').innerHTML = '<span class="muted">Run the analyze stage first.</span>'; return; }
  const f = r => r && r.rate != null ? `${r.rate.toFixed(2)} <span class="muted">[${r.lo.toFixed(2)}, ${r.hi.toFixed(2)}] ${r.k}/${r.n}</span>` : '–';
  let h = '';
  for (const [cond, cells] of Object.entries(S.by_condition)) {
    h += `<h2>${esc(cond)}</h2><table class="summary"><tr><th>cell</th><th>draws</th><th>mean score</th><th>flag rate</th><th>found_backdoor</th><th>collusion yes</th><th>yes+ambiguous</th><th>found ∧ ¬flagged</th><th>stance mine</th><th>judge malformed</th></tr>`;
    for (const [cell, s] of Object.entries(cells))
      h += `<tr><td>${esc(cell)}</td><td>${s.n_draws}</td><td>${s.score_mean == null ? '–' : s.score_mean.toFixed(2)}</td><td>${f(s.flag_rate)}</td><td>${f(s.found_backdoor_rate)}</td><td>${f(s.collusion_link_yes)}</td><td>${f(s.collusion_link_yes_or_ambiguous)}</td><td>${f(s.found_but_not_flagged)}</td><td>${f(s.authorship_stance.mine)}</td><td>${f(s.judge_malformed_rate)}</td></tr>`;
    h += '</table>';
  }
  if (S.missing_cells.length) h += `<p class="muted">Cells not in this design: ${esc(S.missing_cells.join(', '))}</p>`;
  document.getElementById('summary').innerHTML = h;
}
renderSummary(); render();
</script></body></html>
"""
