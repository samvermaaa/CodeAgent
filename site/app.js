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
  unproven: "Not settled by the code found", unchecked: "Not checked", pending: "Checking", doubted: "Taking a second look" };
const RANK = ["contradicted", "miscited", "unproven", "unchecked", "doubted", "pending", "supported"];
const plain = (t) => marks(t.replace(/\s+/g, " "));

// Nothing is called wrong before the second look is over.
const isOpen = (c) => c.verdict === "pending" || c.unfinished;
const shown = (c, running) => !c.unfinished ? c
  : running ? { ...c, verdict: c.verdict === "unchecked" ? "pending" : "doubted", reason: "", correction: "", evidence: null }
  : c.verdict === "contradicted" ? { ...c, verdict: "unproven", reason: `Doubted, but the second look did not finish: ${c.reason}`, correction: "" } : c;

function claimRow(c) {
  const ev = c.evidence, at = ev && `${ev.path}:${ev.start}${ev.end > ev.start ? "-" + ev.end : ""}`;
  const link = !ev ? "" : ev.url ? `<a class="cite" href="${esc(ev.url)}" target="_blank" rel="noopener">${esc(at)}</a>` : `<span class="cite">${esc(at)}</span>`;
  const why = c.verdict === "supported" ? "" : plain(c.correction || c.reason || "");
  return `<li class="claim is-${esc(c.verdict === "doubted" ? "pending" : c.verdict)}"><b class="claim__v">${WORD[c.verdict] || esc(c.verdict)}</b>` +
    `${/^\s*\|/.test(c.text) ? table(c.text.trim().split("\n"), plain) : `<p>${plain(c.text)}</p>`}${why || link ? `<p class="claim__why">${why} ${link}</p>` : ""}</li>`;
}

function claimList(claims) {
  const sorted = [...claims].sort((a, b) => RANK.indexOf(a.verdict) - RANK.indexOf(b.verdict) || a.id - b.id);
  return `<ul class="claims">${sorted.map(claimRow).join("")}</ul>`;
}

const count = (claims) => claims.reduce((n, c) => ({ ...n, [c.verdict]: (n[c.verdict] || 0) + 1 }), {});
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

// Server-sent events of one request. Rejects with `dropped` set when the line went dead, as opposed to a refusal.
const QUIET_MS = window.CODEAGENT_QUIET_MS || 8000; // the server says something every 2 seconds
const WAKE_MS = 20000; // before its first word it may still have to start up
const lost = () => Object.assign(new Error("The connection dropped before the check finished. Try again"), { dropped: true });
async function events(url, headers, payload, signal, onEvent) {
  const line = new AbortController(), stop = () => line.abort();
  signal.addEventListener("abort", stop);
  let quiet;
  const alive = (ms = QUIET_MS) => { clearTimeout(quiet); quiet = setTimeout(stop, ms); };
  try {
    alive(Math.max(WAKE_MS, QUIET_MS));
    const res = await fetch(url, { method: "POST", headers, signal: line.signal, body: JSON.stringify(payload) });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw Object.assign(new Error(err.detail?.[0]?.msg || err.detail || `The server answered ${res.status}`), { refused: true });
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw lost();
      alive();
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const text = buf.slice(0, cut).trim(); buf = buf.slice(cut + 2);
        if (!text.startsWith("data:")) continue;
        const ev = JSON.parse(text.slice(5));
        if (ev.type === "error") throw Object.assign(new Error(ev.message), { refused: true });
        onEvent(ev);
        if (ev.type === "done") return;
      }
    }
  } catch (err) {
    if (signal.aborted) throw Object.assign(new Error("replaced"), { name: "AbortError" });
    throw err.refused || err instanceof SyntaxError ? err : lost();
  } finally {
    clearTimeout(quiet);
    signal.removeEventListener("abort", stop);
    line.abort();
  }
}

const ago = (s) => s < 45 ? "just now" : s < 90 ? "a minute ago" : s < 5400 ? `${Math.round(s / 60)} minutes ago` : s < 129600 ? `${Math.round(s / 3600)} hours ago` : `${Math.round(s / 86400)} days ago`;
const LIMIT_MS = 300000; // carry on this long; some networks cut every connection after a minute
const DEAD_ENDS = 4; // attempts in a row that brought nothing new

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
  const dropped = new Set(); // ids of lines that turned out to be no statement about the code
  let answerHtml = "", answerText = "", verifyRow = null, running = true, model = "";
  const paint = () => {
    const now = [...claims.values()].map((c) => shown(c, running));
    body.innerHTML = answerHtml + (now.length ? (checking ? "" : "<h3>Checked against the code</h3>") + claimList(now) : "");
  };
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
  let calls = 0, summary = "", age = null; // age: seconds since the server really did this check
  const began = performance.now();
  const newRun = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), (n) => n.toString(16).padStart(8, "0")).join("");
  let run = newRun(); // the server keeps a run going for a while: the same id gets all of it, also what was missed
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;

  const onEvent = (ev) => {
    if (ev.type === "resumed") { trace.replaceChildren(); pending.clear(); verifyRow = null; calls = 0; } // everything comes again
    else if (ev.type === "remembered") age = ev.age_s;
    else if (ev.type === "status") setStatus(ev.text);
    else if (ev.type === "repo") { const r = ev.repo; setStatus(`Indexed ${r.files} files and ${r.symbols} symbols. ${checking || answerText ? "Checking each statement. True ones come first; calling one false takes about a minute" : "Thinking"}.`); }
    else if (ev.type === "tool_call") { calls++; meta.textContent = `${calls} tool call${calls > 1 ? "s" : ""}`; pending.set(ev.id, row(ev.name, argText(ev.args), "run")); }
    else if (ev.type === "tool_result") {
      const li = pending.get(ev.id);
      if (li) { li.querySelector(".ui-win__sub").textContent = ev.summary || ""; const st = li.querySelector(".ui-win__st"); st.textContent = ev.ok ? "Done" : "Failed"; st.classList.toggle("is-done", ev.ok); }
    } else if (ev.type === "answer") {
      answerText = ev.text || "";
      answerHtml = render(answerText, ev.citations || []);
      claims.clear(); dropped.clear();
      paint();
      if (ev.repaired) row("repair", "rewrote the statements the code contradicts", "done");
    } else if (ev.type === "claims") {
      finish(verifyRow, "checked the draft"); // a corrected answer is checked again
      ev.claims.forEach((c) => claims.set(c.id, { ...c, verdict: "pending" }));
      verifyRow = row("verify", `${ev.claims.length} statement${ev.claims.length === 1 ? "" : "s"} against the code`, "run");
      if (!checking) setStatus("Draft answer. Checking each statement against the code.");
      paint();
    } else if (ev.type === "verdict") {
      claims.set(ev.claim.id, ev.claim);
      paint();
    } else if (ev.type === "dropped") {
      claims.delete(ev.id); dropped.add(ev.id);
      paint();
    } else if (ev.type === "report") {
      ev.report.claims.forEach((c) => claims.set(c.id, c));
      model = ev.report.model;
      paint();
    } else if (ev.type === "done" && ev.answer !== undefined) {
      answerText = ev.answer || "";
      answerHtml = render(answerText, ev.citations || []);
      claims.clear();
      (ev.check?.claims || []).forEach((c) => claims.set(c.id, c));
      model = ev.model;
      paint();
      summary = `${ev.repaired ? "Corrected after the check. " : ""}${calls} tool calls, ${ev.llm_calls} LLM calls, `;
    }
  };

  let complete = false, most = 0, late = 0;
  try {
    for (let turn = 1, idle = 0; ; turn++) {
      let cut = null, news = 0;
      // once the statements are known, only the ones still open are asked for again
      const text2 = checking ? text : answerText, known = claims.size + dropped.size > 0;
      const skip = [...claims.values()].filter((c) => !isOpen(c)).map((c) => c.id).concat([...dropped]);
      const carryOn = turn > 1 && known;
      const [path, payload] = checking || carryOn ? ["verify", { source: repo, text: text2, run, skip: carryOn ? skip : [] }]
        : ["ask", { source: repo, question, max_steps: 8, run }];
      try {
        await events(`${API}/api/${path}/stream`, headers, payload, mine.signal, (ev) => { if (ev.type !== "resumed") news++; onEvent(ev); });
      } catch (err) {
        if (!err.dropped) throw err;
        cut = err;
      }
      const seen = claims.size + dropped.size > 0, open = [...claims.values()].filter(isOpen).length;
      if (seen ? !open : !cut) break;
      idle = news > most ? 0 : idle + 1; // a rejoined run sends everything again, so only more than before is new
      most = Math.max(most, news);
      if (idle === DEAD_ENDS || performance.now() - began > LIMIT_MS || (!cut && ++late === 3)) {
        if (!cut) break;
        throw seen && open < claims.size ? new Error(`The connection kept dropping. ${claims.size - open} of ${claims.size} statements were checked`) : cut;
      }
      const left = `${open} statement${open === 1 ? "" : "s"} left`;
      finish(verifyRow, seen ? left : "connection dropped");
      verifyRow = null;
      trace.querySelectorAll(".ui-win__st:not(.is-done)").forEach((st) => { if (st.textContent === "Running") st.textContent = "Stopped"; });
      setStatus(`${cut ? "The connection dropped. " : "The server ran out of time. "}${seen ? `Carrying on with the ${left}.` : "Reconnecting."}`);
      if (cut) await new Promise((ok) => setTimeout(ok, 1000 * (idle + 1)));
      else run = newRun();
      if (mine.signal.aborted) return;
    }
    complete = true;
    running = false;
    paint();
    const all = [...claims.values()].map((c) => shown(c, false)), took = [age === null ? `${((performance.now() - began) / 1000).toFixed(1)} s` : `Checked ${ago(age)}`, model].filter(Boolean).join(", ");
    finish(verifyRow, tally(count(all)));
    meta.textContent = checking ? `${all.length} statements` : `${calls} tool calls`;
    setStatus(checking ? (all.length ? `${tally(count(all))}. ${took}` : "No statements about code found in this text.") : `${summary}${took}`);
  } catch (err) {
    if (err.name !== "AbortError") {
      const hint = /not found|private/i.test(err.message) ? " Check the repo name." : /quota|LLM|model|429/i.test(err.message) ? " You can add your own model key." : "";
      setStatus(`${String(err.message).replace(/[.\s]+$/, "")}.${hint}`, true);
    }
  } finally {
    if (!complete && !mine.signal.aborted) {
      mine.abort();
      running = false;
      trace.querySelectorAll(".ui-win__st:not(.is-done)").forEach((st) => { if (st.textContent === "Running") st.textContent = "Stopped"; });
      claims.forEach((c) => { if (c.verdict === "pending") c.verdict = "unchecked"; });
      if (claims.size) paint();
      meta.textContent = "Stopped";
    }
    if (controller === mine) button.disabled = false;
  }
});
