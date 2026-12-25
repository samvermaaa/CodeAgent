// Live demo: POST /api/verify/stream or /api/ask/stream and render its server-sent events into the app frame.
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

function finish(li, sub) {
  if (!li) return;
  li.querySelector(".ui-win__sub").textContent = sub;
  const st = li.querySelector(".ui-win__st");
  st.textContent = "Done";
  st.classList.add("is-done");
}

function argText(args) {
  if (!args) return "";
  return args.query || args.pattern || args.path || args.name || args.symbol || JSON.stringify(args).slice(0, 60);
}

// Escaped text with `code` and **bold**; the stars in `f(**kwargs)` are code, not bold.
const marks = (t, more = (x) => x) => {
  const code = [];
  const held = t.replace(/\x00/g, "").replace(/`([^`]+)`/g, (_, c) => `\x00${code.push(c) - 1}\x00`);
  const back = (s) => s.replace(/\x00(\d+)\x00/g, (_, n) => code[n]);
  const linked = held.replace(/\[([^\[\]\n]+)\]\(([^()\s]+:\d+(?:-\d+)?)\)/g, (_, label, to) => back(label) === to ? label : `${label} (${to})`); // [src/a.py:3](src/a.py:3)
  return more(esc(linked)).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\x00(\d+)\x00/g, (_, n) => `<code>${more(esc(code[n]))}</code>`);
};

const table = (rows, cell) => {
  const cells = (r) => r.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((x) => x.trim().replace(/\\\|/g, "|"));
  const isRule = (r) => /^[|\s:-]+$/.test(r);
  const head = isRule(rows[1] || "") ? cells(rows[0]) : null;
  const tr = (r, tag) => `<tr>${r.map((x) => `<${tag}>${cell(x)}</${tag}>`).join("")}</tr>`;
  return `<table>${head ? `<thead>${tr(head, "th")}</thead>` : ""}<tbody>${rows.slice(head ? 2 : 0).map((r) => tr(cells(r), "td")).join("")}</tbody></table>`;
};

// Small, safe markdown: code fences, inline code, bold, bullets, paragraphs; citations become links.
function render(md, citations) {
  const byKey = new Map(citations.map((c) => [`${c.path}:${c.start}`, c]));
  const find = (p, a) => byKey.get(`${p}:${a}`) || citations.find((x) => x.path.endsWith("/" + p) && x.start === +a);
  const cite = (txt) => txt.replace(/([^\s`"':,;&]{1,300}):(\d+)(?:-(\d+))?/g, (m, path, a) => {
    for (let k = 0; k < path.length; k++) { // "(src/a.py:3" and "see—src/a.py:3", but also "[slug]/page.tsx:3"
      const c = !(k && /[\w./@-]/.test(path[k - 1])) && find(path.slice(k), a);
      if (c) return m.slice(0, k) + chip(c, m.slice(k));
    }
    return m;
  });
  const chip = (c, label) => {
    if (!c.valid) return `<span class="cite is-bad" title="Not found in the repo">${label}</span>`;
    return c.url ? `<a class="cite" href="${esc(c.url)}" target="_blank" rel="noopener">${label}</a>` : `<span class="cite">${label}</span>`;
  };
  const inline = (t) => marks(t, cite);
  const out = [];
  const blocks = md.replace(/\r/g, "").split(/```/);
  blocks.forEach((blk, i) => {
    if (i % 2) { out.push(`<pre><code>${esc(blk.replace(/^\w*\n/, ""))}</code></pre>`); return; }
    const isRow = (l) => l !== undefined && l.trim().startsWith("|");
    const apart = blk.split("\n").map((l, n, all) => l.trim() && !isRow(l) && isRow(all[n + 1]) && isRow(all[n + 2]) ? l + "\n" : l).join("\n"); // a table right under its lead-in
    for (const para of apart.split(/\n{2,}/)) {
      const lines = para.replace(/\s+$/, "").split("\n").filter((l) => l.trim());
      if (!lines.length) continue;
      if (lines.length > 1 && lines.every((l) => l.trim().startsWith("|"))) out.push(table(lines, inline));
      else if (lines.every((l) => /^\s*([-*]|\d+\.)\s/.test(l))) {
        out.push("<ul>" + lines.map((l) => {
          const [, pad, mark] = l.match(/^(\s*)([-*]|\d+\.)\s/);
          return `<li${pad.length > 1 ? ' class="is-sub"' : ""}><i>${/\d/.test(mark) ? mark : "•"}</i><span>${inline(l.replace(/^\s*([-*]|\d+\.)\s/, ""))}</span></li>`;
        }).join("") + "</ul>");
      } else {
        out.push(`<p>${lines.map((l) => inline(l.replace(/^#+\s*/, ""))).join("<br>")}</p>`);
      }
    }
  });
  return out.join("");
}

// The samples are about cobra: once the repo changes, clear them so they aren't used on the wrong repo.
const repoIn = form.elements.repo, qIn = form.elements.q, textIn = form.elements.text;
repoIn.addEventListener("input", () => {
  if (textIn.value === textIn.defaultValue) { textIn.value = ""; textIn.placeholder = "Paste what an AI said about this repo"; }
  if (qIn.value === qIn.defaultValue) { qIn.value = ""; qIn.placeholder = "What would you like to know about this repo?"; }
});

// Verdicts: one row per statement, with the deciding code. A later verdict for the same id replaces the first.
const WORD = { supported: "Shown by the code", contradicted: "Contradicted by the code", miscited: "True, wrong lines cited",
  unproven: "Not settled by the code found", unchecked: "Not checked", pending: "Checking" };
const RANK = ["contradicted", "miscited", "unproven", "unchecked", "pending", "supported"];
const plain = (t) => marks(t.replace(/\s+/g, " "));

function claimRow(c) {
  const ev = c.evidence, at = ev && `${ev.path}:${ev.start}${ev.end > ev.start ? "-" + ev.end : ""}`;
  const link = !ev ? "" : ev.url ? `<a class="cite" href="${esc(ev.url)}" target="_blank" rel="noopener">${esc(at)}</a>` : `<span class="cite">${esc(at)}</span>`;
  const why = c.verdict === "supported" ? "" : plain(c.correction || c.reason || "");
  return `<li class="claim is-${esc(c.verdict)}"><b class="claim__v">${WORD[c.verdict] || esc(c.verdict)}</b>` +
    `${/^\s*\|/.test(c.text) ? table(c.text.trim().split("\n"), plain) : `<p>${plain(c.text)}</p>`}${why || link ? `<p class="claim__why">${why} ${link}</p>` : ""}</li>`;
}

function claimList(claims) {
  const sorted = [...claims].sort((a, b) => RANK.indexOf(a.verdict) - RANK.indexOf(b.verdict) || a.id - b.id);
  return `<ul class="claims">${sorted.map(claimRow).join("")}</ul>`;
}

const tally = (counts) => Object.entries(counts).filter(([, n]) => n).map(([v, n]) => `${n} ${v}`).join(", ") || "nothing to check";

const goBtn = form.querySelector(".ask__go");
function syncMode() {
  const mode = form.elements.mode.value;
  form.querySelectorAll("[data-for]").forEach((el) => {
    el.hidden = el.dataset.for !== mode;
    el.querySelector("input, textarea").required = !el.hidden;
  });
  goBtn.textContent = mode === "ask" ? "Ask" : "Check";
}
form.querySelectorAll("[name=mode]").forEach((r) => r.addEventListener("change", syncMode));
syncMode(); // the browser may restore the choice after a reload

let controller;
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  controller?.abort();
  const mine = controller = new AbortController();
  const fd = new FormData(form);
  const checking = fd.get("mode") === "verify";
  const repo = fd.get("repo").trim(), question = fd.get("q").trim(), text = fd.get("text").trim();
  if (!repo || !(checking ? text : question)) return;
  const claims = new Map();
  let answerHtml = "", verifyRow = null;
  const paint = () => { body.innerHTML = answerHtml + (claims.size ? (checking ? "" : "<h3>Checked against the code</h3>") + claimList(claims.values()) : ""); };
  const headers = { "Content-Type": "application/json" };
  if (fd.get("key") && !fd.get("provider")) { setStatus("Choose the provider your key belongs to.", true); return; }
  if (fd.get("provider") && !fd.get("key")) { setStatus("Paste the key for the provider you chose, or set it back.", true); return; }
  if (fd.get("provider") && fd.get("key")) { headers["X-LLM-Provider"] = fd.get("provider"); headers["X-LLM-Key"] = fd.get("key"); }

  trace.replaceChildren();
  crumb.textContent = repo;
  meta.textContent = "Starting";
  body.replaceChildren();
  setStatus("Fetching and indexing the repo. A first run on a large repo takes a while.");
  const pending = new Map();
  let calls = 0, finished = false;
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;

  try {
    const res = await fetch(`${API}/api/${checking ? "verify" : "ask"}/stream`, { method: "POST", headers, signal: controller.signal,
      body: JSON.stringify(checking ? { source: repo, text } : { source: repo, question, max_steps: 8 }) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail?.[0]?.msg || err.detail || `The server answered ${res.status}`);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    while (!finished) {
      // the server says something every 10 seconds, so two minutes of silence mean the line is dead
      let quiet;
      const { value, done } = await Promise.race([reader.read(), new Promise((_, no) => { quiet = setTimeout(() => no(new TypeError("silent")), 120000); })])
        .finally(() => clearTimeout(quiet));
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, cut).trim(); buf = buf.slice(cut + 2);
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "done") finished = true;
        if (ev.type === "status") setStatus(ev.text);
        else if (ev.type === "repo") { const r = ev.repo; setStatus(`Indexed ${r.files} files and ${r.symbols} symbols. ${checking ? "Finding the code behind each statement" : "Thinking"}.`); }
        else if (ev.type === "tool_call") { calls++; meta.textContent = `${calls} tool call${calls > 1 ? "s" : ""}`; pending.set(ev.id, row(ev.name, argText(ev.args), "run")); }
        else if (ev.type === "tool_result") {
          const li = pending.get(ev.id);
          if (li) { li.querySelector(".ui-win__sub").textContent = ev.summary || ""; const st = li.querySelector(".ui-win__st"); st.textContent = ev.ok ? "Done" : "Failed"; st.classList.toggle("is-done", ev.ok); }
        } else if (ev.type === "answer") {
          answerHtml = render(ev.text || "", ev.citations || []);
          claims.clear();
          paint();
          if (ev.repaired) row("repair", "rewrote the statements the code contradicts", "done");
        } else if (ev.type === "claims") {
          claims.clear();
          finish(verifyRow, "checked the draft"); // a corrected answer is checked again
          ev.claims.forEach((c) => claims.set(c.id, { ...c, verdict: "pending" }));
          verifyRow = row("verify", `${ev.claims.length} statement${ev.claims.length === 1 ? "" : "s"} against the code`, "run");
          if (!checking) setStatus("Draft answer. Checking each statement against the code.");
          paint();
        } else if (ev.type === "verdict") {
          claims.set(ev.claim.id, ev.claim);
          paint();
        } else if (ev.type === "dropped") {
          claims.delete(ev.id);
          paint();
        } else if (ev.type === "report") {
          const r = ev.report;
          claims.clear();
          r.claims.forEach((c) => claims.set(c.id, c));
          paint();
          finish(verifyRow, tally(r.counts));
          meta.textContent = `${r.claims.length} statements`;
          setStatus(r.claims.length ? `${tally(r.counts)}. ${(r.latency_ms / 1000).toFixed(1)} s, ${r.model}` : "No statements about code found in this text.");
        } else if (ev.type === "done" && !checking) {
          const cs = ev.citations || [];
          answerHtml = render(ev.answer || "", cs);
          claims.clear();
          (ev.check?.claims || []).forEach((c) => claims.set(c.id, c));
          paint();
          if (ev.check) finish(verifyRow, tally(ev.check.counts));
          setStatus(`${ev.repaired ? "Corrected after the check. " : ""}${calls} tool calls, ${ev.llm_calls} LLM calls, ${(ev.latency_ms / 1000).toFixed(1)} s, ${ev.model}`);
          meta.textContent = `${calls} tool calls`;
        } else if (ev.type === "error") throw new Error(ev.message);
      }
    }
    if (!finished) throw new Error("The connection closed before the answer was complete");
  } catch (err) {
    if (err.name !== "AbortError") {
      if (err instanceof TypeError) err = new Error("The connection dropped before the check finished. Try again"); // fetch says only "network error"
      const hint = /not found|private/i.test(err.message) ? " Check the repo name." : /quota|LLM|model|429/i.test(err.message) ? " You can add your own model key." : "";
      setStatus(`${String(err.message).replace(/[.\s]+$/, "")}.${hint}`, true);
    }
  } finally {
    if (!finished && !mine.signal.aborted) {
      mine.abort(); // stop a reader that still waits
      trace.querySelectorAll(".ui-win__st:not(.is-done)").forEach((st) => { if (st.textContent === "Running") st.textContent = "Stopped"; });
      claims.forEach((c) => { if (c.verdict === "pending") c.verdict = "unchecked"; });
      if (claims.size) paint();
      meta.textContent = "Stopped";
    }
    button.disabled = false;
  }
});
