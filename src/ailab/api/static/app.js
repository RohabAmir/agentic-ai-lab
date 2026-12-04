// agentic-ai-lab web UI. Plain JS, no build step.
// Every server-provided string is inserted with textContent, never innerHTML, so document
// text can't inject markup into the page.
"use strict";

const $ = (sel) => document.querySelector(sel);
const KEY_STORAGE = "ailab.apiKey";

// --- API helpers -------------------------------------------------------------------
function apiKey() {
  return $("#api-key").value.trim();
}

function headers(extra = {}) {
  const h = { "content-type": "application/json", ...extra };
  if (apiKey()) h["X-API-Key"] = apiKey();
  return h;
}

async function api(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: headers(),
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await errorText(res));
  return res.status === 204 ? null : res.json();
}

async function errorText(res) {
  try {
    const data = await res.json();
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) return data.detail.map((d) => d.msg).join("; ");
  } catch { /* not JSON */ }
  return `${res.status} ${res.statusText}`;
}

// Parse a server-sent-event stream from a fetch() response (EventSource can't POST).
async function* readSSE(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data.push(line.slice(6));
      }
      yield { event, data: JSON.parse(data.join("\n")) };
    }
  }
}

function toast(message, kind = "error") {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("ok", kind === "ok");
  el.setAttribute("role", kind === "ok" ? "status" : "alert");
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 6000);
}

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  for (const child of children) node.append(child);
  return node;
}

// --- tabs --------------------------------------------------------------------------
const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab) {
  for (const t of tabs) {
    const selected = t === tab;
    t.setAttribute("aria-selected", String(selected));
    t.tabIndex = selected ? 0 : -1;
    document.getElementById(t.getAttribute("aria-controls")).hidden = !selected;
  }
  if (tab.id === "tab-docs") loadDocuments();
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (e) => {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    selectTab(next);
  });
});

// --- status ------------------------------------------------------------------------
async function refreshStatus() {
  try {
    const h = await (await fetch("/health")).json();
    $("#status").textContent = `${h.llm} · ${h.documents} documents · ${h.chunks} chunks`;
    $("#offline-banner").hidden = h.llm !== "offline-extractive";
  } catch {
    $("#status").textContent = "server unreachable";
  }
}

// --- ask: a conversation thread with streaming answers ---------------------------------
// The server keeps no conversation state: each request carries the recent turns.
const MAX_HISTORY = 6;
let controller = null;
let history = []; // completed turns: { question, answer }

function newTurn(question) {
  const node = $("#turn-template").content.firstElementChild.cloneNode(true);
  node.querySelector(".q").textContent = question;
  // Collapse the sources of earlier turns so the thread stays readable.
  for (const box of document.querySelectorAll("#thread .sources-box")) box.open = false;
  $("#thread").append(node);
  return {
    root: node,
    answer: node.querySelector(".answer"),
    badge: node.querySelector(".grounded"),
    notice: node.querySelector(".notice"),
    rewrite: node.querySelector(".rewrite"),
    sources: node.querySelector(".sources"),
    sourcesBox: node.querySelector(".sources-box"),
  };
}

function renderSources(turn, sources) {
  turn.sources.replaceChildren(
    ...sources.map((s) => {
      const li = el("li", {},
        el("div", { className: "source-head" },
          el("strong", { textContent: `[${s.n}]` }),
          el("span", { textContent: s.doc_id })),
        el("p", { className: "source-text", textContent: s.text }));
      li.dataset.n = String(s.n); // dataset is read-only: Object.assign can't set it
      return li;
    }),
  );
  turn.sourcesBox.hidden = sources.length === 0;
  turn.sourcesBox.open = true;
}

// Replace "[n]" markers in the final answer with buttons that highlight source n of this turn.
function renderCitations(turn, text, sourceCount) {
  const out = turn.answer;
  out.replaceChildren();
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    const n = Number(m[1]);
    out.append(text.slice(last, m.index));
    if (n >= 1 && n <= sourceCount) {
      const btn = el("button", { type: "button", className: "cite", textContent: String(n) });
      btn.setAttribute("aria-label", `Show source ${n}`);
      btn.addEventListener("click", () => highlightSource(turn, n));
      out.append(btn);
    } else {
      out.append(m[0]); // a citation to a source that doesn't exist stays visible as text
    }
    last = m.index + m[0].length;
  }
  out.append(text.slice(last));
}

function highlightSource(turn, n) {
  turn.sourcesBox.open = true;
  for (const li of turn.sources.children) li.classList.toggle("highlight", li.dataset.n === String(n));
  turn.sources.querySelector(`[data-n="${n}"]`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function setGrounded(turn, grounded) {
  // "grounded" means every citation points at a retrieved source - not that the answer is
  // correct - so the label says exactly that.
  turn.badge.hidden = false;
  turn.badge.classList.add(grounded ? "ok" : "warn");
  turn.badge.textContent = grounded ? "Cites retrieved sources" : "No valid citations";
  turn.badge.title = "Checks that the answer cites real retrieved sources; it does not verify the answer itself.";
}

function setNotice(turn, text, isError = false) {
  turn.notice.hidden = !text;
  turn.notice.textContent = text || "";
  turn.notice.classList.toggle("error", isError);
}

function setAsking(asking, turn) {
  $("#ask-btn").disabled = asking;
  $("#stop-btn").hidden = !asking;
  turn?.answer.classList.toggle("streaming", asking);
}

function updateThreadChrome() {
  const started = $("#thread").children.length > 0;
  $("#examples").hidden = started;
  $("#thread-tools").hidden = !started;
  $("#question-label").textContent = started ? "Ask a follow-up" : "Ask the knowledge base";
  $("#question").placeholder = started ? "e.g. Does it work without internet?" : "How long do I have to request a refund?";
}

async function ask(question) {
  controller?.abort();
  controller = new AbortController();
  const turn = newTurn(question);
  updateThreadChrome();
  turn.root.scrollIntoView({ behavior: "smooth", block: "start" });
  setAsking(true, turn);
  let sourceCount = 0;
  let finalAnswer = null;
  try {
    const res = await fetch("/ask/stream", {
      method: "POST",
      headers: headers({ accept: "text/event-stream" }),
      body: JSON.stringify({ question, history: history.slice(-MAX_HISTORY) }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(await errorText(res));
    for await (const { event, data } of readSSE(res)) {
      if (event === "sources") {
        sourceCount = data.sources.length;
        renderSources(turn, data.sources);
        if (data.search_query && data.search_query !== question) {
          turn.rewrite.hidden = false;
          turn.rewrite.textContent = `Searched for: "${data.search_query}"`;
        }
      } else if (event === "token") {
        turn.answer.append(data.text);
      } else if (event === "fallback") {
        setNotice(turn, `The first model declined part of this answer; ${data.model || "a fallback model"} continued it.`);
      } else if (event === "done") {
        finalAnswer = data.answer;
        renderCitations(turn, data.answer, sourceCount);
        setGrounded(turn, data.grounded);
      } else if (event === "error") {
        if (data.discard_partial) turn.answer.classList.add("discarded");
        setNotice(turn, data.detail, true);
      }
    }
  } catch (err) {
    if (err.name === "AbortError") setNotice(turn, "Stopped.");
    else setNotice(turn, err.message, true);
  } finally {
    setAsking(false, turn);
    controller = null;
  }
  // Only completed answers become context; stopped or failed turns stay visible but aren't sent.
  if (finalAnswer !== null) history.push({ question, answer: finalAnswer });
  else turn.root.classList.add("incomplete");
}

$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (!q) return;
  $("#question").value = "";
  ask(q);
});
$("#stop-btn").addEventListener("click", () => controller?.abort());
$("#new-chat-btn").addEventListener("click", () => {
  controller?.abort();
  history = [];
  $("#thread").replaceChildren();
  updateThreadChrome();
  $("#question").focus();
});
for (const chip of document.querySelectorAll(".chip")) {
  // data-q holds the question when the button's text also carries a label ("Hard case: ...").
  chip.addEventListener("click", () => ask(chip.dataset.q || chip.textContent));
}

// --- search ------------------------------------------------------------------------
$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const hits = await api("POST", "/search", {
      query: $("#search-query").value.trim(),
      mode: $("#search-mode").value,
      k: 5,
    });
    $("#search-results").replaceChildren(
      ...(hits.length ? hits : [null]).map((h) =>
        h
          ? el("li", {},
              el("div", { className: "source-head" },
                el("strong", { textContent: h.doc_id }),
                el("span", { textContent: `score ${h.score.toFixed(3)}` })),
              el("p", { className: "source-text", textContent: h.text }))
          : el("li", { className: "muted", textContent: "No matches." })),
    );
  } catch (err) {
    toast(err.message);
  }
});

// --- documents ---------------------------------------------------------------------
async function loadDocuments() {
  try {
    const { documents } = await api("GET", "/documents");
    $("#doc-count").textContent = `(${documents.length})`;
    $("#doc-list").replaceChildren(
      ...documents.map((id) => {
        const del = el("button", { type: "button", className: "secondary", textContent: "Delete" });
        del.setAttribute("aria-label", `Delete ${id}`);
        del.addEventListener("click", async () => {
          if (!confirm(`Delete "${id}" from the index?`)) return;
          try {
            await api("DELETE", `/documents/${encodeURIComponent(id)}`);
            await Promise.all([loadDocuments(), refreshStatus()]);
          } catch (err) {
            toast(err.message);
          }
        });
        return el("li", {}, el("span", { textContent: id }), del);
      }),
    );
  } catch (err) {
    toast(err.message);
  }
}

$("#doc-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const res = await api("POST", "/documents", { doc_id: $("#doc-id").value.trim(), text: $("#doc-text").value });
    toast(`${res.replaced ? "Replaced" : "Added"} "${res.doc_id}" (${res.chunks} chunks).`, "ok");
    e.target.reset();
    await Promise.all([loadDocuments(), refreshStatus()]);
  } catch (err) {
    toast(err.message);
  }
});

// --- triage ------------------------------------------------------------------------
let currentRun = null;

function renderTriage(run) {
  currentRun = run;
  $("#triage-card").hidden = false;
  const status = $("#triage-status");
  const waiting = run.status === "needs_review";
  status.className = `badge ${waiting ? "warn" : "ok"}`;
  status.textContent = waiting ? "Needs review" : "Done";
  const d = run.decision;
  const rows = [
    ["Category", d.category],
    ["Priority", d.priority],
    ["Confidence", `${Math.round(d.confidence * 100)}%`],
    ["Summary", d.summary],
    ["Path", run.path.join(" → ")],
  ];
  if (run.action) rows.push(["Action", run.action === "reply" ? "Reply sent" : "Engineering issue opened"]);
  if (run.reply) rows.push(["Reply", run.reply]);
  if (run.issue_title) rows.push(["Issue", run.issue_title]);
  $("#triage-details").replaceChildren(
    ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })]),
  );
  $("#review").hidden = !waiting;
}

$("#triage-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    renderTriage(await api("POST", "/triage", { subject: $("#ticket-subject").value.trim(), body: $("#ticket-body").value }));
  } catch (err) {
    toast(err.message);
  }
});

async function review(approved) {
  if (!currentRun) return;
  try {
    renderTriage(await api("POST", `/triage/${currentRun.run_id}/review`, { approved }));
  } catch (err) {
    toast(err.message);
  }
}
$("#approve-btn").addEventListener("click", () => review(true));
$("#reject-btn").addEventListener("click", () => review(false));

// --- settings ----------------------------------------------------------------------
try { $("#api-key").value = localStorage.getItem(KEY_STORAGE) || ""; } catch { /* storage blocked */ }
$("#api-key").addEventListener("change", () => {
  try { localStorage.setItem(KEY_STORAGE, apiKey()); } catch { /* storage blocked */ }
});

selectTab(tabs[0]);
refreshStatus();
