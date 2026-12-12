# ruff: noqa: E501, RUF001 - embedded browser script
"""Browser script for the single-page console."""

APP_JS = r"""
"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = {
  token: new URLSearchParams(location.search).get("token") || sessionStorage.getItem("sake_token") || "",
  proposals: [],
  statusFilter: "",
  since: 0,
  swarmTimer: null,
};

const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (value) => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "-");
const num = (value) => (typeof value === "number" ? value : "-");
const json = (value) => esc(JSON.stringify(value, null, 2));

async function api(path, { method = "GET", body } = {}) {
  const headers = { "X-Sake-Token": state.token };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `${response.status} ${response.statusText}`);
  return data;
}

function toast(message, isError = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast${isError ? " error" : ""}`;
  node.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { node.hidden = true; }, isError ? 6000 : 2500);
}

function setLamp(className, text) {
  $("#lamp").className = `lamp ${className}`;
  $("#lamp").textContent = text;
}

async function load(container, render, retryLabel = "重试") {
  container.innerHTML = Array.from({ length: 3 }, () => '<span class="skeleton"></span>').join("");
  try {
    await render();
  } catch (error) {
    container.innerHTML = `<div class="state error">加载失败：${esc(error.message)}<button>${retryLabel}</button></div>`;
    $("button", container).addEventListener("click", () => load(container, render, retryLabel));
  }
}

const empty = (text) => `<div class="state">${text}</div>`;

function confirmAction({ title, body, label = "确认" }) {
  const dialog = $("#confirm");
  $("#confirm-title").textContent = title;
  $("#confirm-body").textContent = body;
  $("#confirm-ok").textContent = label;
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue === "ok"), { once: true }));
}

async function guarded(button, { title, body, label }, action, done) {
  button.disabled = true;
  try {
    if (!(await confirmAction({ title, body, label }))) return;
    await action();
    if (done) await done();
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

function setAuth() {
  const chip = $("#auth");
  const ok = Boolean(state.token);
  chip.textContent = ok ? "已认证" : "未认证";
  chip.className = `chip${ok ? " ok" : ""}`;
  $("#token-form").hidden = ok;
  if (ok) sessionStorage.setItem("sake_token", state.token);
}

function showTab(name) {
  $$(".tab").forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === name)));
  $$("[id^=panel-]").forEach((panel) => { panel.hidden = panel.id !== `panel-${name}`; });
  const fn = ({ overview: renderOverview, eval: renderEval, evolve: renderEvolve, swarm: renderSwarm })[name];
  Promise.resolve(fn()).catch((error) => toast(error.message, true));
}

async function renderKpis() {
  const [stats, swarm, runs, proposals] = await Promise.all([api("/api/sessions/stats"), api("/api/swarm/status"), api("/api/eval/runs"), api("/api/evolve/proposals")]);
  state.proposals = proposals;
  $("#kpi-pass").textContent = runs.length ? pct(runs[0].overall_pass_rate) : "-";
  $("#kpi-pass-note").textContent = runs.length ? `最近一次 Eval · ${runs[0].run_id}` : "尚无 Eval 运行";
  $("#kpi-toolerr").textContent = pct(stats.tool_error_rate);
  $("#kpi-toolerr-note").textContent = `${stats.session_count} 个会话 · ${stats.tool_calls} 次工具调用`;
  $("#kpi-proposals").textContent = proposals.filter((p) => (p.status || "pending") === "pending").length;
  $("#kpi-workers").textContent = num(swarm.live_workers);
  $("#kpi-workers-note").textContent = swarm.swarm_id ? `Swarm · ${swarm.members.length} 个成员` : "无运行中的 Swarm";
}

async function renderOverview() {
  await renderPending().catch((error) => toast(error.message, true));
  await renderKpis().catch((error) => toast(error.message, true));
}

async function renderPending() {
  const { pending } = await api("/api/approvals");
  $("#pending-count").textContent = pending.length;
  $("#pending-list").innerHTML = pending.length ? pending.map((item) => `
    <div class="row"><div class="head"><span class="badge">待审批</span><span>${esc(item.request_id)}</span></div>
      <p>${esc(item.prompt)}</p>
      <div class="head">${item.options.map((o) => `<button data-approve="${esc(item.request_id)}" data-decision="${esc(o.value)}">${esc(o.label)}</button>`).join("")}</div>
    </div>`).join("") : empty("没有等待处理的审批请求");
}

async function runSearch() {
  const query = $("#search-input").value.trim();
  const session = $("#session-filter").value;
  if (!query) return toast("请输入搜索关键词", true);
  const results = $("#search-results");
  await load(results, async () => {
    const data = await api(`/api/sessions/search?q=${encodeURIComponent(query)}&session_id=${encodeURIComponent(session)}`);
    $("#search-total").textContent = `· 共 ${data.total} 条`;
    const ids = new Set($$("#session-filter option").map((o) => o.value).filter(Boolean));
    data.hits.forEach((hit) => ids.add(hit.session_id));
    $("#session-filter").innerHTML = '<option value="">全部会话</option>' + [...ids].sort().map((id) => `<option ${id === session ? "selected" : ""}>${esc(id)}</option>`).join("");
    results.innerHTML = data.hits.length ? data.hits.map((hit) => `
      <div class="row"><div class="head">
        <button class="trace-link" data-trace="${esc(hit.session_id)}" data-entry="${hit.entry_id}" aria-expanded="false" title="展开 Trace 因果链路">›</button>
        <span class="badge">${esc(hit.kind)}</span><span class="mono muted">#${hit.entry_id}</span>
        <span class="mono muted">${esc(hit.session_id.slice(0, 12))}…</span><span class="spacer"></span><span class="muted">${esc(hit.created_at)}</span>
      </div><div>${esc(hit.snippet)}</div>
      <details class="raw"><summary class="muted">原始 JSON</summary><pre>${json(hit)}</pre></details></div>`).join("")
      : empty("没有匹配的 Tape 条目，换个关键词试试");
  });
}

async function showTrace(sessionId, entryId, toggle) {
  const panel = $("#trace-panel");
  panel.hidden = false;
  await load(panel, async () => {
    const node = await api(`/api/sessions/${encodeURIComponent(sessionId)}/trace/${entryId}`);
    const link = (id) => `<button class="trace-link" data-trace="${esc(sessionId)}" data-entry="${id}">#${id}</button>`;
    panel.innerHTML = `<div class="head"><span class="badge">${esc(node.kind)}</span><strong>Trace · #${node.entry_id}</strong>
      <span class="muted">${esc(sessionId)}</span><span class="spacer"></span><button id="trace-close">收起</button></div>
      <p>${esc(node.summary)}</p>
      <div class="trace-chain">
        <span><span class="muted">来源 entry：</span>${node.source_entry_ids.map(link).join("") || '<span class="muted">无</span>'}</span>
        <span><span class="muted">派生 entry：</span>${node.derived_entry_ids.map(link).join("") || '<span class="muted">无</span>'}</span>
        <span><span class="muted">被替换为：</span>${node.replaced_by === null ? '<span class="muted">否</span>' : link(node.replaced_by)}${node.surface_op ? ` <span class="badge">surface_op=${esc(node.surface_op)}</span>` : ""}</span>
      </div>
      <details class="raw"><summary class="muted">原始 JSON</summary><pre>${json(node)}</pre></details>`;
    $("#trace-close").addEventListener("click", () => { panel.hidden = true; if (toggle) { toggle.setAttribute("aria-expanded", "false"); toggle.textContent = "›"; } });
    if (toggle && toggle.textContent === "›") { toggle.setAttribute("aria-expanded", "true"); toggle.textContent = "⌄"; }
  });
}

async function renderEval() {
  const list = $("#eval-runs");
  await load(list, async () => {
    const runs = await api("/api/eval/runs");
    const options = '<option value="">（未选择）</option>' + runs.map((r) => `<option value="${esc(r.run_id)}">${esc(r.run_id)} · ${pct(r.overall_pass_rate)}</option>`).join("");
    const keep = (select) => { const current = select.value; select.innerHTML = options; select.value = runs.some((r) => r.run_id === current) ? current : ""; };
    keep($("#baseline-run")); keep($("#candidate-run"));
    list.innerHTML = runs.length ? runs.map((r) => `
      <div class="row clickable ${r.run_id === $("#candidate-run").value ? "selected" : ""}" data-run="${esc(r.run_id)}"><div class="head">
        <strong class="mono">${esc(r.run_id)}</strong><span class="badge">${esc(r.suite_name || "-")}</span>
        <span class="spacer"></span><span>Pass Rate ${pct(r.overall_pass_rate)}</span><span>工具错误率 ${pct(r.tool_error_rate)}</span><span class="muted">${esc(r.created_at || "")}</span>
      </div></div>`).join("") : empty("还没有 Eval 运行，先执行一次评测");
  });
}

async function renderCompare() {
  const baseline = $("#baseline-run").value, candidate = $("#candidate-run").value;
  if (!candidate) return toast("请先选择候选 Run", true);
  const panel = $("#compare-panel");
  await load(panel, async () => {
    const [cand, base] = await Promise.all([api(`/api/eval/runs/${candidate}`), baseline ? api(`/api/eval/runs/${baseline}`) : Promise.resolve(null)]);
    const delta = (key, fmt = pct) => base ? `<span class="delta ${cand.report[key] >= base.report[key] ? "pos" : "neg"}">${fmt(cand.report[key] - base.report[key])}</span>` : "";
    const byCase = new Map((base?.report.case_summaries || []).map((c) => [c.case_id, c]));
    const rows = (cand.report.case_summaries || []).map((c) => { const b = byCase.get(c.case_id); return `
      <tr><td class="mono">${esc(c.case_id)}</td><td>${esc(c.group)}</td><td class="num">${c.passed_trials}/${c.trials}</td>
      <td class="num">${pct(c.pass_rate)}</td><td class="num">${b ? `<span class="delta ${c.pass_rate >= b.pass_rate ? "pos" : "neg"}">${pct(c.pass_rate - b.pass_rate)}</span>` : '<span class="muted">新增</span>'}</td>
      <td class="num">${pct(c.tool_error_rate)}</td></tr>`; }).join("");
    panel.innerHTML = `<h2>对比结果 <span class="muted">${esc(baseline || "无基线")} → ${esc(candidate)}</span></h2>
      <div class="kpis">
        <article class="card kpi"><span class="label">Pass Rate</span><strong>${pct(cand.report.overall_pass_rate)}</strong>${delta("overall_pass_rate")}</article>
        <article class="card kpi"><span class="label">平均步数</span><strong>${num(cand.report.avg_steps)}</strong>${delta("avg_steps", (d) => d.toFixed(2))}</article>
        <article class="card kpi"><span class="label">总成本 USD</span><strong>${num(cand.report.total_cost_usd)}</strong>${delta("total_cost_usd", (d) => d.toFixed(4))}</article>
        <article class="card kpi"><span class="label">工具错误率</span><strong>${pct(cand.report.tool_error_rate)}</strong>${delta("tool_error_rate")}</article>
      </div>
      ${cand.diff ? `<h2>相对基线的回归</h2><div class="card"><p>Golden 回归：${cand.diff.golden_regressions.map(esc).join(", ") || "无"} · Holdout 回归：${cand.diff.holdout_regressions.map(esc).join(", ") || "无"} · 改进：${cand.diff.improved_cases.map(esc).join(", ") || "无"}</p></div>` : ""}
      <h2>逐用例</h2><div class="card"><table><thead><tr><th>Case</th><th>Group</th><th class="num">通过</th><th class="num">Pass Rate</th><th class="num">Δ Pass</th><th class="num">工具错误率</th></tr></thead><tbody>${rows}</tbody></table></div>
      <details class="fold"><summary>完整 Diff JSON</summary><pre>${json(cand.diff)}</pre></details>
      <details class="fold"><summary>候选报告原始 JSON</summary><pre>${json(cand.report)}</pre></details>`;
  });
}

const STATUS_LABEL = { pending: "待审", approved: "已批准", rejected: "已拒绝", promoted: "已晋升", rolled_back: "已回滚" };

function renderProposals() {
  const items = state.proposals.filter((p) => !state.statusFilter || (p.status || "pending") === state.statusFilter);
  $("#proposals").innerHTML = items.length ? items.map((p) => {
    const id = p.proposal_id || p.id, status = p.status || "pending";
    return `<div class="row"><div class="head"><span class="badge ${esc(status)}">${esc(STATUS_LABEL[status] || status)}</span>
      <strong class="mono">${esc(id)}</strong><span class="badge">${esc(p.tier || p.kind || "-")}</span></div>
      <div>${esc(p.title || p.summary || p.description || "")}</div>
      ${status === "pending" ? `<div class="head"><button class="primary" data-evolve="approve" data-id="${esc(id)}">审批晋升</button>
        <button class="danger" data-evolve="reject" data-id="${esc(id)}">拒绝提案</button><input data-reason="${esc(id)}" placeholder="拒绝原因（可选）"></div>` : ""}
      <details><summary class="muted">提案详情</summary><pre>${json(p)}</pre></details></div>`;
  }).join("") : empty("没有符合筛选条件的提案");
}

async function renderEvolve() {
  const drift = $("#drift"), ledger = $("#ledger");
  await Promise.all([
    load($("#proposals"), async () => {
      state.proposals = await api("/api/evolve/proposals");
      renderProposals();
      renderKpis().catch(() => {});
    }),
    load(drift, async () => {
      const data = await api("/api/evolve/drift");
      drift.innerHTML = data.drift?.length ? data.drift.map((d) => `<div class="row">${esc(JSON.stringify(d))}</div>`).join("")
        : empty(data.available ? "没有检测到漂移" : "漂移检查不可用：未接入演进处理器");
    }),
    load(ledger, async () => {
      const rows = await api("/api/evolve/ledger");
      ledger.innerHTML = rows.length ? rows.map((row) => {
        const rev = row.revision_id || row.rev_id, kind = row.kind || row.event || "entry";
        const rollback = rev && /promot|approv|snapshot/.test(kind) ? `<button class="danger" data-evolve="rollback" data-id="${esc(rev)}">一键回滚</button>` : "";
        return `<div class="row"><div class="head"><span class="badge">${esc(kind)}</span><span class="muted">${esc(row.timestamp || row.created_at || row.ts || "")}</span><span class="spacer"></span>${rollback}</div>
          <details><summary class="muted">${esc(row.proposal_id || rev || "")}</summary><pre>${json(row)}</pre></details></div>`;
      }).join("") : empty("账本为空，还没有演进记录");
    }),
  ]);
}

async function renderSwarm() {
  const [status, board] = await Promise.all([api("/api/swarm/status"), api(`/api/swarm/board?since=${state.since}`)]);
  state.since = board.messages.reduce((max, m) => Math.max(max, m.seq), state.since);
  $("#swarm-summary").textContent = status.swarm_id ? `${status.swarm_id} · ${status.active ? "运行中" : "已持久化快照"} · 活跃 Worker ${status.live_workers}` : "当前工作区没有 Swarm";
  $("#roster").innerHTML = status.members.length ? `<div class="card"><table><thead><tr><th>成员</th><th>角色</th><th>状态</th><th>模型</th><th>会话</th></tr></thead><tbody>${
    status.members.map((m) => `<tr><td>${esc(m.name)}</td><td>${esc(m.role)}</td><td><span class="badge ${m.state === "running" ? "approved" : ""}">${esc(m.state)}</span></td><td>${esc(m.resolved_model_id || m.requested_model || "-")}</td><td class="mono muted">${esc(m.session_id.slice(0, 12))}…</td></tr>`).join("")
  }</tbody></table></div>` : empty("Roster 为空");
  const list = $("#board");
  if (board.messages.length) list.insertAdjacentHTML("beforeend", board.messages.map((m) => `<div class="row"><div class="head"><span class="badge">#${m.seq}</span><strong>${esc(m.sender)}</strong><span class="muted">${esc(m.timestamp || "")}</span></div><div>${esc(m.text)}</div></div>`).join(""));
  else if (!list.children.length) list.innerHTML = empty("消息板为空");
}

async function postEvolve(action, id) {
  const button = $(`[data-evolve="${action}"][data-id="${CSS.escape(id)}"]`);
  const labels = { approve: ["审批晋升", `确认晋升提案 ${id}？晋升会写入 memory / skills / profile。`], reject: ["拒绝提案", `确认拒绝提案 ${id}？`], rollback: ["一键回滚", `确认回滚到快照 ${id}？当前晋升的内容将被恢复为快照版本。`] };
  await guarded(button, { title: labels[action][0], body: labels[action][1], label: labels[action][0] }, async () => {
    const reason = $(`[data-reason="${CSS.escape(id)}"]`)?.value;
    await api(`/api/evolve/${action === "rollback" ? "rollback" : `proposals/${encodeURIComponent(id)}/${action}`}${action === "rollback" ? `/${encodeURIComponent(id)}` : ""}`, { method: "POST", body: action === "reject" ? { reason } : {} });
    toast(`${labels[action][0]}成功`);
    await renderEvolve();
  });
}

function connectEvents() {
  const source = new EventSource("/api/events");
  source.onopen = () => setLamp("on", "已连接");
  source.onerror = () => setLamp("reconnecting", "重连中");
  ["approval.pending", "approval.resolved", "approval.cancelled"].forEach((type) => source.addEventListener(type, () => renderPending().catch(() => {})));
  ["evolve.approve", "evolve.reject", "evolve.rollback"].forEach((type) => source.addEventListener(type, () => renderEvolve().catch(() => {})));
  source.addEventListener("swarm", () => renderSwarm().catch(() => {}));
}

function bindEvents() {
  setAuth();
  connectEvents();
  $$(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
  $("#token-form").addEventListener("submit", (event) => { event.preventDefault(); state.token = $("#token-input").value.trim(); setAuth(); showTab("overview"); });
  const search = () => runSearch().catch((error) => toast(error.message, true));
  $("#search-btn").addEventListener("click", search);
  $("#search-input").addEventListener("keydown", (event) => { if (event.key === "Enter") search(); });
  $("#session-filter").addEventListener("change", () => { if ($("#search-input").value.trim()) search(); });
  $("#rebuild-btn").addEventListener("click", (event) => guarded(event.currentTarget, { title: "重建索引", body: "从全部会话 JSONL 重建 SQLite 索引，数据较大时需要数秒。", label: "重建索引" },
    async () => { const { indexed } = await api("/api/sessions/rebuild", { method: "POST", body: {} }); toast(`索引已重建：${indexed} 个会话`); }));
  document.addEventListener("click", (event) => {
    const trace = event.target.closest("[data-trace]");
    if (trace) return showTrace(trace.dataset.trace, trace.dataset.entry, trace).catch((error) => toast(error.message, true));
    const approve = event.target.closest("[data-approve]");
    if (approve) { approve.disabled = true; return api(`/api/approvals/${approve.dataset.approve}`, { method: "POST", body: { decision: approve.dataset.decision } }).then(renderPending).catch((error) => toast(error.message, true)).finally(() => { approve.disabled = false; }); }
    const evolve = event.target.closest("[data-evolve]");
    if (evolve) return postEvolve(evolve.dataset.evolve, evolve.dataset.id).catch((error) => toast(error.message, true));
    const run = event.target.closest("[data-run]");
    if (run) { $("#candidate-run").value = run.dataset.run; $$("#eval-runs .row").forEach((r) => r.classList.toggle("selected", r === run)); }
  });
  $("#proposal-filters").addEventListener("click", (event) => {
    const chip = event.target.closest("[data-status]");
    if (!chip) return;
    state.statusFilter = chip.dataset.status;
    $$("#proposal-filters .chip-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === chip)));
    renderProposals();
  });
  $("#compare-btn").addEventListener("click", () => renderCompare().catch((error) => toast(error.message, true)));
  const refreshSwarm = () => renderSwarm().catch((error) => toast(error.message, true));
  $("#swarm-refresh").addEventListener("click", refreshSwarm);
  state.swarmTimer = setInterval(() => { if (!$("#panel-swarm").hidden) refreshSwarm(); }, 3000);
  api("/api/health").then((health) => { $("#workspace").textContent = `工作区：${health.workspace || health.bound}`; }).catch(() => {});
  showTab("overview");
}

document.addEventListener("DOMContentLoaded", bindEvents);
"""
