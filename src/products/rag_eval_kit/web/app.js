import { $, action, api as call, busy, el, say, showUser } from "/static/common.js";

const api = (path, ...rest) => call("/rag-eval-kit" + path, ...rest);
const POLL_MS = 1500, PAGE = 50, ITEMS = 25, MAX_BYTES = 5_000_000;
const MEASURES = {
  recall: ["Relevant passages found", "recall@k"], precision: ["Found passages that are relevant", "precision@k"], mrr: ["How early the first relevant one comes", "MRR"],
  ndcg: ["Quality of the order", "nDCG@k"], word_overlap: ["Answer words that are in the context", "a screen, not a proof"], faithfulness: ["Claims that the context supports", "judged by the AI, quotes checked"],
};
const percent = (value) => `${value < 1 ? Math.min(99, Math.round(value * 100)) : 100}%`; // Never 100% for less.
const interval = (s) => `${percent(s.low)} to ${percent(s.high)}`;
let run = null, timer = 0;

const cell = (c) => (c instanceof HTMLTableCellElement ? c : el("td", {}, c));
const row = (...cells) => el("tr", {}, ...cells.map(cell));
function table(heads, rows) {
  return el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...heads.map((textContent) => el("th", { scope: "col", textContent })))), el("tbody", {}, ...rows)));
}
function share(value) {
  const bar = el("span", { className: "bar" });
  bar.style.width = percent(value);
  return el("td", { className: "share" }, bar, percent(value));
}

// Starting a run
async function text(files) {
  const total = [...files].reduce((sum, f) => sum + f.size, 0);
  if (total > MAX_BYTES) throw new Error("The files are larger than 5 MB together. Use a sample.");
  const decoder = new TextDecoder("utf-8", { fatal: true });
  return Promise.all([...files].map(async (f) => { try { return [f.name, decoder.decode(await f.arrayBuffer())]; } catch { throw new Error(`${f.name} is not UTF-8 text.`); } }));
}
const open = async (path, body) => { location.hash = `#run/${(await api(path, "POST", body)).id}`; };
$("score-form").onsubmit = (e) => {
  e.preventDefault();
  const form = e.target.elements;
  busy(e.submitter, "Uploading…", async () => { const [[name, rows]] = await text(form.file.files); await open("/scores", { name: form.name.value || name, rows_jsonl: rows, k: Number(form.k.value) }); });
};
$("compare-form").onsubmit = (e) => {
  e.preventDefault();
  const form = e.target.elements;
  busy(e.submitter, "Uploading…", async () => {
    const [[name, questions]] = await text(form.questions.files), names = [...form.docs.files].map((f) => f.name), twice = names.find((n, i) => names.indexOf(n) !== i);
    if (twice) throw new Error(`Two documents are called ${twice}. Rename one.`);
    await open("/comparisons", { name: form.name.value || name, docs: Object.fromEntries(await text(form.docs.files)), questions_jsonl: questions, k: Number(form.k.value), budget: Number(form.budget.value), strategies: form.strategies.value.split("\n").map((s) => s.trim()).filter(Boolean) });
  });
};
$("score-sample").onclick = (e) => busy(e.target, "Adding…", () => open("/scores/sample"));
$("compare-sample").onclick = (e) => busy(e.target, "Adding…", () => open("/comparisons/sample"));

// Runs
let oldest = null;
async function loadRuns(older = false) {
  const list = await api(`/runs?limit=${PAGE}` + (older && oldest ? `&before=${oldest}` : ""));
  oldest = list.at(-1)?.id ?? oldest;
  $("older").hidden = list.length < PAGE;
  if (!older) $("run-list").replaceChildren();
  $("run-list").append(...list.map((r) => row(el("a", { href: `#run/${r.id}`, textContent: r.name }), { working: "Calculating", failed: "Not calculated" }[r.status] ?? r.headline, `${new Date(r.created_at).toLocaleString()} by ${r.created_by}`)));
  if (!older && !list.length) $("run-list").append(row(el("td", { colSpan: 3, textContent: "No runs yet." })));
}
$("older").onclick = (e) => busy(e.target, "Loading…", () => loadRuns(true));

// One run
async function openRun(id) { $("run-view").replaceChildren(); await show(await api(`/runs/${id}`)); }
const waiting = (r) => r.status === "working" || r.judge_status === "working";
// Runs and judgements are made in the background, so look again until they are done.
function follow() {
  clearTimeout(timer);
  if (!run || !waiting(run)) return;
  const id = run.id;
  timer = setTimeout(async () => {
    try {
      const fresh = await api(`/runs/${id}`);
      if (run?.id !== id) return;
      if (!waiting(fresh)) { await show(fresh); return say(""); }
      run = fresh; if ($("progress")) $("progress").textContent = progress(fresh);
    } catch (e) { if (run?.id === id) say(e.message, true); }
    follow();
  }, POLL_MS);
}
async function show(fresh) {
  run = fresh;
  const r = run, remove = action("Delete run", (e) => { if (confirm(`Delete “${r.name}”?`)) busy(e.target, "Deleting…", async () => { await api(`/runs/${r.id}`, "DELETE"); location.hash = "#runs"; }); });
  const parts = [el("h1", { textContent: r.name }), el("small", { textContent: `Added ${new Date(r.created_at).toLocaleString()} by ${r.created_by}` })];
  if (r.status === "working") parts.push(el("p", { className: "note", textContent: "Calculating. A large set can take a few minutes." }));
  if (r.status === "failed") parts.push(el("p", { className: "note", textContent: `This run was not calculated. ${r.error}` }));
  if (r.status === "ready") {
    const first = await api(`/runs/${r.id}/items?limit=${ITEMS}`);
    if (run !== r) return;
    parts.push(...(r.comparison ? comparison(r, first) : scores(r, first)));
  }
  $("run-view").replaceChildren(...parts.filter(Boolean), el("div", { className: "row" }, remove));
  follow();
}
// Shows items a page at a time: `add` puts a list of them on the page.
function pages(r, first, add) {
  let last = first.at(-1)?.id;
  const more = action("Show more", (e) => busy(e.target, "Loading…", async () => {
    const next = await api(`/runs/${r.id}/items?limit=${ITEMS}&after=${last}`);
    last = next.at(-1)?.id ?? last; more.hidden = next.length < ITEMS; add(next);
  }));
  more.hidden = first.length < ITEMS; add(first);
  return el("div", { className: "row" }, more);
}

function comparison(r, first) {
  const { strategies, clear_winner: clear } = r.comparison, [best] = strategies, one = strategies.length === 1;
  const tied = strategies.filter((s) => s === best || s.gap_to_best.mean === 0).map((s) => s.name);
  const verdict = one ? "One way was tested." : tied.length > 1 ? `These find the same share of the evidence: ${tied.join(", ")}. Allow fewer words of context, or add questions, to tell them apart.` : clear ? `${best.name} finds the most evidence, and on these questions it is clearly ahead of every other way.` : `${best.name} scores highest, but it is not a clear winner. Add questions before you choose on this result.`;
  const body = el("tbody"), names = strategies.map((s) => s.name);
  const more = pages(r, first, (items) => body.append(...items.map(({ question: q }) => row(el("td", {}, el("details", {}, el("summary", { textContent: `${q.id}: ${q.question}` }), el("small", { textContent: `What ${best.name} found first:` }), ...q.top.map((t) => el("pre", { textContent: `${t.id}\n${t.text}` })), !q.top.length && el("p", { textContent: "Nothing matched." }))),
    ...names.map((n) => { const v = q.scores[n].recall_budget; return el("td", { className: v === 0 ? "none" : v === 1 ? "all" : "part", textContent: percent(v) }); })))));
  return [el("p", {}, el("strong", { textContent: verdict })), el("p", { className: "soft", textContent: `${r.items} questions. Each way may use ${r.settings.budget} words of context. k is ${r.settings.k}. The interval shows how much the result could change with other questions.${r.items < 10 ? " With so few questions, treat it as a first impression." : ""}` }),
    table(["Way to split", "Evidence found", "95% interval", "Behind the best", "In first k chunks", "MRR", "nDCG@k", "Words in first k", "Chunks"], strategies.map((s) => row(s.name, share(s.summary.recall_budget.mean), interval(s.summary.recall_budget), s.gap_to_best ? `${Math.round(s.gap_to_best.mean * 100)} points (${Math.round(s.gap_to_best.low * 100)} to ${Math.round(s.gap_to_best.high * 100)})` : "", percent(s.summary.recall_k.mean), s.summary.mrr.mean.toFixed(2), s.summary.ndcg.mean.toFixed(2), Math.round(s.summary.words_k.mean), s.chunks.toLocaleString()))),
    el("section", { className: "block" }, el("h2", { textContent: "Evidence found for each question, weakest first" }), el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...["Question", ...names].map((textContent) => el("th", { scope: "col", textContent })))), body)), more)];
}

function scores(r, first) {
  const list = el("div"), more = pages(r, first, (items) => list.append(...items.map(answer)));
  return [el("p", { className: "soft", textContent: `${r.items} rows. k is ${r.settings.k}. The interval shows how much a mean could change with other questions.` }),
    r.below_minimum.length > 0 && el("p", { className: "flag", textContent: `Below the minimum, or not measured: ${r.below_minimum.map((m) => MEASURES[m][0].toLowerCase()).join(", ")}.` }),
    table(["Measure", "Mean", "95% interval", "Rows"], Object.keys(MEASURES).filter((m) => r.summary[m]).map((m) => row(el("td", {}, MEASURES[m][0], el("br"), el("small", { textContent: MEASURES[m][1] })), share(r.summary[m].mean), interval(r.summary[m]), r.summary[m].n))),
    r.answers > 0 && judging(r), el("section", { className: "block" }, el("h2", { textContent: "Rows, weakest first" }), list, more)];
}
const progress = (r) => `The AI has judged ${r.judged} of ${r.answers} answers. You can leave this page.`;
function judging(r) {
  const working = r.judge_status === "working", left = r.answers - r.judged;
  const ask = action(r.judged ? `Judge the other ${left}` : `Judge ${r.answers} answers with AI`, (e) => busy(e.target, "Starting…", async () => show(await api(`/runs/${r.id}/judge`, "POST"))), "main");
  return el("section", { className: "block" }, el("h2", { textContent: "Do the answers stick to their context?" }), el("p", { textContent: "Shared words cannot prove it. The AI can judge each claim. Questions, answers and contexts are sent to Anthropic, and a judgement whose quotes do not exist is left out of the score." }),
    working && el("p", { id: "progress", className: "note", textContent: progress(r) }), r.judge_error && el("p", { className: "note", textContent: `Not all answers were judged: ${r.judge_error}` }), !working && left > 0 && el("div", { className: "row" }, ask), !working && !left && el("p", { className: "soft", textContent: `All ${r.answers} answers were judged. Read a sample yourself: the check proves that a quote exists, not that the AI understood it.` }));
}
const VERDICTS = { supported: ["good", "Supported"], contradicted: ["flag", "Contradicted"], not_in_context: ["doubt", "Not in the context"] };
function answer({ answer: a, judgement: j, judge_error: failed }) {
  const values = ["recall", "mrr", "ndcg", "word_overlap"].filter((m) => a[m] !== null).map((m) => `${{ recall: "recall", mrr: "MRR", ndcg: "nDCG", word_overlap: "word overlap" }[m]} ${percent(a[m])}`);
  const point = (kind, label, ...rest) => el("li", {}, el("span", { className: kind, textContent: label }), ...rest);
  const found = a.sentences.flatMap((s) => (s.missing_numbers.length ? [point("flag", `Not in the context: ${s.missing_numbers.join(", ")}`, ` in “${s.sentence}”`)] : s.overlap < 0.5 ? [point("doubt", "Few shared words: ", `“${s.sentence}”`)] : []));
  const claims = j ? j.claims.map((c) => { const [kind, label] = c.problem ? ["soft", `Judgement left out, ${c.problem}`] : VERDICTS[c.verdict]; return point(kind, `${label}: `, `“${c.answer_quote}”`, c.context_quote && ` Evidence: “${c.context_quote}”`); }) : [];
  return el("article", { className: "answer" }, el("h3", { textContent: `${a.id}: ${a.question || "(no question)"}` }), el("small", { textContent: values.join(", ") + (j ? `, supported claims ${j.faithfulness === null ? "unknown" : percent(j.faithfulness)}` : "") }),
    a.answer !== null && el("p", { textContent: a.answer || "(empty answer)" }), a.missed.length > 0 && el("p", { textContent: `Relevant but not found: ${a.missed.slice(0, 20).join(", ")}${a.missed.length > 20 ? ` and ${a.missed.length - 20} more` : ""}` }),
    found.length > 0 && el("ul", { className: "checks" }, ...found), claims.length > 0 && el("strong", { textContent: "AI judgement" }), claims.length > 0 && el("ul", { className: "checks" }, ...claims, ...j.unjudged.map((s) => point("doubt", "Not judged: ", `“${s}”`))), failed && !j && el("p", { className: "soft", textContent: `Not judged: ${failed}` }),
    a.contexts?.length > 0 && el("details", {}, el("summary", { textContent: `Context (${a.contexts.length})` }), ...a.contexts.map((textContent) => el("pre", { textContent }))));
}

const VIEWS = { runs: () => loadRuns(), score: () => {}, compare: () => {}, run: openRun };
async function route() {
  const [name, id] = location.hash.slice(1).split("/"), view = VIEWS[name] && (name !== "run" || id) ? name : "runs";
  clearTimeout(timer); run = null;
  for (const v of Object.keys(VIEWS)) $(`${v}-view`).hidden = v !== view;
  document.querySelectorAll("nav a").forEach((a) => (a.hash === `#${view === "run" ? "runs" : view}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  say("Loading…");
  try { await VIEWS[view](id); say(""); } catch (e) { say(e.message, true); }
}
addEventListener("hashchange", route);
showUser().then(route, (e) => say(e.message, true));
