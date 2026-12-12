# ruff: noqa: E501, RUF001 - embedded markup and stylesheet
"""Static single-page console: markup, stylesheet, and asset routes."""

from __future__ import annotations

from sake.server.web_ui.gateway import HttpRequest, Response
from sake.server.web_ui.static_assets import APP_JS

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sake · 本地控制台</title>
<link rel="stylesheet" href="/static/style.css">
</head>
<body>
<header class="topbar">
  <strong class="brand">sake</strong>
  <span class="muted">本地控制台</span>
  <span id="workspace" class="chip mono" title="当前绑定的工作区">工作区：…</span>
  <span class="spacer"></span>
  <span id="auth" class="chip" title="写操作鉴权状态">未认证</span>
  <span id="lamp" class="lamp off" title="实时事件流状态">断开</span>
</header>
<form id="token-form" class="token-form" hidden>
  <label for="token-input">访问令牌（见终端打印的 URL）</label>
  <input id="token-input" type="password" autocomplete="off" placeholder="粘贴 token">
  <button type="submit">认证</button>
</form>
<nav class="tabs" role="tablist">
  <button class="tab" data-tab="overview" role="tab">总览 &amp; Trace</button>
  <button class="tab" data-tab="eval" role="tab">Eval 对比</button>
  <button class="tab" data-tab="evolve" role="tab">Evolve 提案</button>
  <button class="tab" data-tab="swarm" role="tab">Swarm 看板</button>
</nav>
<main>
  <section id="panel-overview" class="panel" role="tabpanel">
    <div class="kpis">
      <article class="card kpi"><span class="label">Pass Rate</span><strong id="kpi-pass">-</strong><span class="muted" id="kpi-pass-note">最近一次 Eval</span></article>
      <article class="card kpi"><span class="label">工具错误率</span><strong id="kpi-toolerr">-</strong><span class="muted" id="kpi-toolerr-note">全部会话</span></article>
      <article class="card kpi"><span class="label">待审提案</span><strong id="kpi-proposals">-</strong><span class="muted">Evolve</span></article>
      <article class="card kpi"><span class="label">活跃 Worker</span><strong id="kpi-workers">-</strong><span class="muted" id="kpi-workers-note">Swarm</span></article>
    </div>
    <details class="fold" id="pending-approvals" open>
      <summary>待处理审批 <span id="pending-count" class="badge">0</span></summary>
      <div id="pending-list" class="list"></div>
    </details>
    <div class="toolbar">
      <input id="search-input" type="search" placeholder="全文搜索会话 Tape（回车搜索）" aria-label="搜索会话">
      <button id="search-btn" class="primary">搜索会话</button>
      <select id="session-filter" aria-label="按会话筛选"><option value="">全部会话</option></select>
      <button id="rebuild-btn" title="从 JSONL 重建 SQLite 索引">重建索引</button>
    </div>
    <h2>搜索结果 <span id="search-total" class="muted"></span></h2>
    <div id="search-results" class="list"></div>
    <div id="trace-panel" class="card" hidden></div>
  </section>
  <section id="panel-eval" class="panel" role="tabpanel" hidden>
    <div class="toolbar">
      <label>基线 <select id="baseline-run"></select></label>
      <label>候选 <select id="candidate-run"></select></label>
      <button id="compare-btn" class="primary">对比运行</button>
    </div>
    <h2>Eval Runs <span class="muted">点击设为候选</span></h2>
    <div id="eval-runs" class="list clickable"></div>
    <div id="compare-panel"></div>
  </section>
  <section id="panel-evolve" class="panel" role="tabpanel" hidden>
    <div class="filters" id="proposal-filters">
      <button class="chip-btn" data-status="" aria-pressed="true">全部</button>
      <button class="chip-btn" data-status="pending">待审</button>
      <button class="chip-btn" data-status="approved">已批准</button>
      <button class="chip-btn" data-status="rejected">已拒绝</button>
      <button class="chip-btn" data-status="promoted">已晋升</button>
    </div>
    <div id="proposals" class="list"></div>
    <details class="fold"><summary>漂移告警</summary><div id="drift" class="list"></div></details>
    <details class="fold"><summary>演进账本 Ledger</summary><div id="ledger" class="list"></div></details>
  </section>
  <section id="panel-swarm" class="panel" role="tabpanel" hidden>
    <div class="toolbar">
      <span id="swarm-summary" class="chip"></span>
      <button id="swarm-refresh">刷新看板</button>
    </div>
    <h2>Roster</h2><div id="roster"></div>
    <h2>消息板</h2><div id="board" class="list"></div>
  </section>
</main>
<div id="toast" class="toast" hidden></div>
<dialog id="confirm">
  <form method="dialog">
    <h3 id="confirm-title"></h3>
    <p id="confirm-body"></p>
    <menu><button value="cancel">取消</button><button value="ok" class="danger" id="confirm-ok">确认</button></menu>
  </form>
</dialog>
<script src="/static/app.js"></script>
</body>
</html>
"""

STYLE_CSS = """
:root{color-scheme:dark;--bg:#0f1216;--surface:#171b21;--border:#2a3038;--fg:#e6e9ee;--muted:#8b95a5;--accent:#5aa9e6;--ok:#4cc38a;--warn:#e0a64b;--err:#e5604c;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.topbar{display:flex;align-items:center;gap:12px;padding:10px 20px;border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--surface);z-index:2}
.spacer{flex:1}.muted{color:var(--muted);font-weight:400;font-size:12px}
.chip{border:1px solid var(--border);border-radius:999px;padding:2px 10px;font-size:12px;background:var(--bg)}
.chip.ok{border-color:var(--ok);color:var(--ok)}
.mono{font-family:var(--mono)}
.lamp{display:inline-flex;align-items:center;gap:6px;font-size:12px}
.lamp::before{content:"";width:8px;height:8px;border-radius:50%;background:var(--err)}
.lamp.on::before{background:var(--ok)}.lamp.reconnecting::before{background:var(--warn)}
.token-form{display:flex;gap:8px;align-items:center;padding:10px 20px;border-bottom:1px solid var(--border);background:var(--bg)}
.tabs{display:flex;gap:4px;padding:0 20px;border-bottom:1px solid var(--border)}
.tab{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:10px 14px;font:inherit;cursor:pointer}
.tab:hover,.tab:focus-visible{color:var(--fg);background:var(--surface);outline:none}
.tab[aria-selected="true"]{color:var(--fg);border-bottom-color:var(--accent)}
main{padding:16px 20px 40px;max-width:1200px;margin:0 auto}
h2{font-size:15px;margin:20px 0 8px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 14px}
.kpi{display:flex;flex-direction:column;gap:4px}.kpi strong{font-size:26px;font-variant-numeric:tabular-nums}
.label{font-size:12px;color:var(--muted)}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:16px 0 8px}
input,select,button{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:6px 10px}
input[type=search]{flex:1;min-width:240px}
button{cursor:pointer;transition:border-color .12s,background .12s}
button:hover:not(:disabled){border-color:var(--accent);background:var(--surface)}
button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
button:disabled{opacity:.5;cursor:not-allowed}
button.primary{border-color:var(--accent);color:var(--accent)}
button.danger{border-color:var(--err);color:var(--err)}
.list{display:flex;flex-direction:column;gap:6px}
.row{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:8px 12px}
.row.clickable{cursor:pointer}.row.clickable:hover,.row.selected{border-color:var(--accent)}
.row .head{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.row .head .spacer{flex:1}
.row pre{margin:8px 0 0;padding:10px;background:var(--bg);border-radius:6px;overflow:auto;max-height:360px;font-size:12px}
.badge{border:1px solid var(--border);border-radius:999px;padding:0 8px;font-size:11px;color:var(--muted)}
.badge.pending{border-color:var(--warn);color:var(--warn)}.badge.approved,.badge.promoted{border-color:var(--ok);color:var(--ok)}.badge.rejected{border-color:var(--err);color:var(--err)}
.fold{margin:12px 0;border:1px solid var(--border);border-radius:8px;background:var(--surface)}
details>summary{padding:6px 8px;cursor:pointer;list-style:none}
.fold>summary{padding:8px 12px}
details>summary::before{content:"›";display:inline-block;width:14px;transition:transform .12s;color:var(--muted)}
details[open]>summary::before{content:"⌄"}
.fold>*:not(summary){margin:0 12px 12px}
.filters{display:flex;gap:6px;margin:12px 0}
.chip-btn{border-radius:999px;padding:4px 12px}
.chip-btn[aria-pressed="true"]{border-color:var(--accent);color:var(--accent)}
.skeleton{display:block;height:14px;margin:8px 0;border-radius:4px;background:linear-gradient(90deg,var(--border),var(--surface),var(--border));background-size:200% 100%;animation:shimmer 1.2s infinite}
@keyframes shimmer{to{background-position:-200% 0}}
.state{padding:16px;text-align:center;color:var(--muted);border:1px dashed var(--border);border-radius:8px;margin:8px 0}
.state.error{color:var(--err);border-color:var(--err)}
.state button{margin-left:8px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--border)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.delta.pos{color:var(--ok)}.delta.neg{color:var(--err)}
.trace-chain{display:flex;flex-direction:column;gap:6px;margin-top:8px}
.trace-chain button{font-family:var(--mono);font-size:12px}
.toast{position:fixed;bottom:20px;right:20px;background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:10px 14px;max-width:420px}
.toast.error{border-color:var(--err)}
dialog{background:var(--surface);color:var(--fg);border:1px solid var(--border);border-radius:10px;max-width:440px}
dialog::backdrop{background:rgba(0,0,0,.55)}
dialog menu{display:flex;justify-content:flex-end;gap:8px;padding:0;margin:12px 0 0}
.trace-link{margin-right:6px}
[hidden]{display:none!important}
"""


async def style(request: HttpRequest, **_: object) -> Response:
    return Response(body=STYLE_CSS.encode(), content_type="text/css")


async def script(request: HttpRequest, **_: object) -> Response:
    return Response(body=APP_JS.encode(), content_type="text/javascript")


async def index(request: HttpRequest, **_: object) -> Response:
    return Response(body=INDEX_HTML.encode(), content_type="text/html")


ROUTES = [
    ("GET", "/", index),
    ("GET", "/static/style.css", style),
    ("GET", "/static/app.js", script),
]
