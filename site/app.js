// Live demo: POST /api/ask/stream and render its server-sent events into the app frame.
const $ = (s) => document.querySelector(s);
const form = $("#ask"), trace = $("#trace"), statusEl = $("#status"), body = $("#answer-body");
const crumb = $("#trace-crumb b"), meta = $("#trace-meta");
const API = window.CODEAGENT_API || "";
const TONE = { search_code: 1, grep: 2, read_file: 3, find_symbol: 5, find_references: 5, list_dir: 2, repo_overview: 4 };

const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function setStatus(text, error = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("is-error", error);
}

function row(name, sub, state) {
  const li = document.createElement("li");
  li.className = "ui-win__row is-new";
  li.innerHTML = `<span class="ui-avatar" data-tone="${TONE[name] || 4}">${esc(name[0].toUpperCase())}</span>` +
    `<span class="ui-win__who">${esc(name)}</span><span class="ui-win__sub">${esc(sub)}</span>` +
    `<span class="ui-win__st${state === "done" ? " is-done" : ""}">${state === "done" ? "Done" : "Running"}</span>`;
  trace.append(li);
  li.scrollIntoView({ block: "nearest" });
  return li;
}

function argText(args) {
  if (!args) return "";
  return args.query || args.pattern || args.path || args.name || args.symbol || JSON.stringify(args).slice(0, 60);
}

// Small, safe markdown: code fences, inline code, bold, bullets, paragraphs; citations become links.
function render(md, citations) {
  const byKey = new Map(citations.map((c) => [`${c.path}:${c.start}`, c]));
  const cite = (txt) => txt.replace(/([\w][\w./-]*):(\d+)(?:-(\d+))?/g, (m, p, a, b) => {
    const c = byKey.get(`${p}:${a}`) || [...byKey.values()].find((x) => x.path.endsWith("/" + p) && x.start === +a);
    if (!c) return m;
    const label = esc(m);
    if (!c.valid) return `<span class="cite is-bad" title="Not found in the repo">${label}</span>`;
    return c.url ? `<a class="cite" href="${esc(c.url)}" target="_blank" rel="noopener">${label}</a>` : `<span class="cite">${label}</span>`;
  });
  const inline = (t) => cite(esc(t))
    .replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`)
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  const out = [];
  const blocks = md.replace(/\r/g, "").split(/```/);
  blocks.forEach((blk, i) => {
    if (i % 2) { out.push(`<pre><code>${esc(blk.replace(/^\w*\n/, ""))}</code></pre>`); return; }
    for (const para of blk.split(/\n{2,}/)) {
      const lines = para.trim().split("\n").filter(Boolean);
      if (!lines.length) continue;
      if (lines.every((l) => /^\s*([-*]|\d+\.)\s/.test(l))) {
        out.push("<ul>" + lines.map((l) => `<li>${inline(l.replace(/^\s*([-*]|\d+\.)\s/, ""))}</li>`).join("") + "</ul>");
      } else {
        out.push(`<p>${lines.map((l) => inline(l.replace(/^#+\s*/, ""))).join("<br>")}</p>`);
      }
    }
  });
  return out.join("");
}

// The sample question is about cobra: once the repo changes, clear it so it isn't asked of the wrong repo.
const repoIn = form.elements.repo, qIn = form.elements.q, sampleQ = qIn.defaultValue;
repoIn.addEventListener("input", () => {
  if (qIn.value === sampleQ) { qIn.value = ""; qIn.placeholder = "What would you like to know about this repo?"; }
});

let controller;
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  controller?.abort();
  controller = new AbortController();
  const fd = new FormData(form);
  const repo = fd.get("repo").trim(), question = fd.get("q").trim();
  if (!repo || !question) return;
  const headers = { "Content-Type": "application/json" };
  if (fd.get("provider") && fd.get("key")) { headers["X-LLM-Provider"] = fd.get("provider"); headers["X-LLM-Key"] = fd.get("key"); }

  trace.replaceChildren();
  crumb.textContent = repo;
  meta.textContent = "Starting";
  body.replaceChildren();
  setStatus("Fetching and indexing the repo. A first run on a large repo takes a while.");
  const pending = new Map();
  let calls = 0;
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;

  try {
    const res = await fetch(`${API}/api/ask/stream`, { method: "POST", headers, signal: controller.signal,
      body: JSON.stringify({ source: repo, question, max_steps: 8 }) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail?.[0]?.msg || err.detail || `The server answered ${res.status}`);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, cut).trim(); buf = buf.slice(cut + 2);
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "status") setStatus(ev.text);
        else if (ev.type === "repo") { const r = ev.repo; setStatus(`Indexed ${r.files} files and ${r.symbols} symbols. Thinking.`); }
        else if (ev.type === "tool_call") { calls++; meta.textContent = `${calls} tool call${calls > 1 ? "s" : ""}`; pending.set(ev.id, row(ev.name, argText(ev.args), "run")); }
        else if (ev.type === "tool_result") {
          const li = pending.get(ev.id);
          if (li) { li.querySelector(".ui-win__sub").textContent = ev.summary || ""; const st = li.querySelector(".ui-win__st"); st.textContent = ev.ok ? "Done" : "Failed"; st.classList.toggle("is-done", ev.ok); }
        } else if (ev.type === "answer") {
          body.innerHTML = render(ev.text || "", ev.citations || []);
        } else if (ev.type === "done") {
          const cs = ev.citations || [], ok = cs.filter((c) => c.valid).length;
          row("verify", `${cs.length} citation${cs.length === 1 ? "" : "s"}, ${ok} found in the files`, "done");
          body.innerHTML = render(ev.answer || "", cs);
          setStatus(`${calls} tool calls, ${ev.llm_calls} LLM calls, ${(ev.latency_ms / 1000).toFixed(1)} s, ${ev.model}`);
          meta.textContent = `${calls} tool calls`;
        } else if (ev.type === "error") throw new Error(ev.message);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") setStatus(`${err.message}. Check the repo name, or add your own model key below the question.`, true);
  } finally {
    button.disabled = false;
  }
});
