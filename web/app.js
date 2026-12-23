"use strict";

const $ = (id) => document.getElementById(id);
const saved = Boolean(window.SAVED_COPY); // True in the online copy, which has no server behind it.
let patients = [];
let current = null;
let marked = null; // The passage shown in yellow.
let status = { ready: false, model: "", hint: "" };

/** Build an element. Text is always set as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "class") n.className = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  n.append(...children.flat().filter((c) => c != null && c !== false));
  return n;
}

async function get(path, body) {
  const url = saved ? `data/${path}.json` : `api/${path}`;
  let r;
  try {
    r = await fetch(url, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("The app is not responding. Check that it is still running, then try again.");
  }
  if (!r.ok) {
    const d = await r.json().catch(() => ({}));
    throw new Error(typeof d.detail === "string" ? d.detail : "The request could not be completed.");
  }
  return r.json();
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const who = (p) => [capital(p.sex), p.age].filter(Boolean).join(", ") || "Patient";
const modelName = (m) => (/^gemma3:4b/.test(m) ? "Gemma 3 (4B)" : m);

/* ---------------------------------------------------------- the list */

function drawList() {
  const words = $("find").value.toLowerCase().split(/\s+/).filter(Boolean);
  const hits = patients.filter((p) => words.every((w) => `${p.id} ${p.sex} ${p.age} ${p.reason}`.toLowerCase().includes(w)));
  $("names").replaceChildren(...hits.map((p) => el("li", {}, el("a", { href: `#/patient/${p.id}`, "aria-current": current && current.id === p.id ? "true" : null }, el("b", {}, who(p)), el("span", {}, p.reason)))));
  $("none").hidden = hits.length > 0;
}

/* ------------------------------------------------------- the summary */

function cite(id) {
  const name = id[0] === "N" ? `Note ${id.slice(1)}` : `Conversation ${id.slice(1)}`;
  return el("button", { class: "cite", type: "button", "data-id": id, "aria-pressed": "false", title: `Show ${name.toLowerCase()} in the record`, onclick: () => show(id) }, name);
}

function statements(list) {
  return el("ul", { class: "statements" }, list.map((s) => el("li", {}, s.text, " ", s.sources.map(cite))));
}

function removedList(removed) {
  return el("details", {}, el("summary", {}, `${plural(removed.length, "statement")} removed by the check`),
    el("ul", {}, removed.map((r) => el("li", {}, r.text, el("span", {}, r.explanation)))));
}

function reportView(r) {
  const out = [];
  if (r.written_by === "record") {
    out.push(el("p", { class: "made" }, "These sentences are quoted from the record. ", status.hint && !saved ? `To have a summary written, start the language model. ${status.hint}` : ""));
  } else {
    const c = r.counts;
    out.push(el("p", { class: "made" }, `Written by ${modelName(r.written_by)} running locally, then checked against the record. ${plural(c.kept, "statement")} kept, ${c.removed} removed.`));
  }
  for (const s of r.sections) {
    out.push(el("h3", {}, s.title));
    out.push(s.statements.length ? statements(s.statements) : el("p", { class: "quiet" }, "The summary has nothing for this part."));
  }
  if (r.removed.length) out.push(removedList(r.removed));
  return out;
}

function replyView(a) {
  const box = el("div", { class: "reply" }, el("p", {}, a.question));
  if (a.found) {
    if (a.written_by === "record") box.append(el("p", { class: "quiet small" }, "Closest sentences in the record:"));
    box.append(statements(a.statements));
  } else {
    box.append(el("p", {}, "The record does not answer this. Closest passages: ", a.closest.map(cite)));
  }
  if (a.removed.length) box.append(removedList(a.removed));
  return box;
}

function passagesView(question, hits) {
  return el("div", { class: "reply" }, el("p", {}, question),
    hits.length ? el("p", { class: "quiet small" }, "Best matching passages in the record:") : el("p", {}, "No passage in this record uses the words of this question."),
    hits.length ? el("ul", { class: "statements" }, hits.map((h) => el("li", {}, h.text, " ", cite(h.id)))) : null);
}

function askView(p) {
  const replies = el("div", { "aria-live": "polite" });
  const put = (node) => { replies.prepend(node); };
  const parts = [el("h3", {}, "Ask about this patient")];
  const input = el("input", { type: "text", "aria-label": "Question", placeholder: "What did the MRI show?", maxlength: 300, required: true, minlength: 3 });
  const button = el("button", { class: "main", type: "submit" }, "Ask");
  parts.push(el("form", {
    onsubmit: async (e) => {
      e.preventDefault();
      const question = input.value.trim();
      if (question.length < 3) return;
      button.disabled = true;
      button.textContent = "Asking";
      try {
        put(saved ? passagesView(question, await findPassages(p, question)) : replyView(await get(`patients/${p.id}/ask`, { question })));
        input.value = "";
      } catch (err) {
        put(el("p", { class: "error" }, err.message));
      }
      button.disabled = false;
      button.textContent = "Ask";
    },
  }, input, button));
  if (saved) parts.push(el("p", { class: "quiet small" }, "Online, your question finds the passages that match its words. The version you run yourself also writes the answer."));
  if (p.answers.length) {
    parts.push(el("ul", { class: "asked" }, p.answers.map((a) => el("li", {}, el("button", {
      class: "plain", type: "button",
      onclick: () => { const v = replyView(a); put(v); v.scrollIntoView({ block: "nearest" }); },
    }, a.question)))));
  }
  return el("div", { class: "ask" }, parts, replies);
}

function drawSummary(p) {
  const box = $("summary");
  const body = el("div", {});
  const fill = (r) => body.replaceChildren(...reportView(r));
  const write = el("button", { class: p.report ? "plain" : "main", type: "button" }, p.report ? "Write it again" : "Write the summary");
  write.addEventListener("click", async () => {
    const label = write.textContent;
    write.disabled = true;
    write.textContent = status.ready ? "Writing, this takes about 20 seconds" : "Reading the record";
    try {
      const r = await get(`patients/${p.id}/report`, {});
      if (current !== p) return;
      p.report = r;
      fill(r);
      write.className = "plain";
      write.textContent = "Write it again";
    } catch (err) {
      body.replaceChildren(el("p", { class: "error" }, err.message));
      write.textContent = label;
    }
    write.disabled = false;
  });
  box.replaceChildren(...[el("h2", {}, who(p)), el("p", { class: "reason" }, p.reason), p.report ? null : el("p", { class: "made" }, "No summary has been written for this patient yet."), body,
    saved ? null : el("p", { style: "margin-top:1.25rem" }, write), askView(p)].filter(Boolean));
  if (p.report) fill(p.report);
  box.scrollTop = 0;
}

/* -------------------------------------------------------- the record */

function textView(p, letter) {
  const whole = letter === "N" ? p.note : p.conversation;
  const box = el("div", { class: letter === "N" ? "text" : "text talk", id: `text-${letter}`, role: "tabpanel" });
  let at = 0;
  for (const s of p.passages.filter((x) => x.id[0] === letter)) {
    if (letter === "N" && s.start > at) box.append(whole.slice(at, s.start));
    box.append(el("span", { class: "p", id: `p-${s.id}` }, el("span", { class: "no", "aria-hidden": "true" }, s.id.slice(1)), whole.slice(s.start, s.end)));
    at = s.end;
  }
  return box;
}

function drawRecord(p) {
  const views = { N: textView(p, "N"), C: textView(p, "C") };
  const tab = (letter, name) => el("button", { type: "button", role: "tab", id: `tab-${letter}`, "aria-controls": `text-${letter}`, onclick: () => pickTab(letter) }, name);
  $("record").replaceChildren(el("div", { class: "tabs", role: "tablist", "aria-label": "Parts of the record" }, tab("N", "Clinical note"), tab("C", "Conversation")), views.N, views.C);
  $("record").scrollTop = 0;
  pickTab("N");
}

function pickTab(letter) {
  for (const l of ["N", "C"]) {
    $(`text-${l}`).hidden = l !== letter;
    $(`tab-${l}`).setAttribute("aria-selected", String(l === letter));
  }
}

/** Mark a passage in yellow and bring it into view. */
function show(id) {
  if (marked) marked.classList.remove("on");
  pickTab(id[0]);
  marked = $(`p-${id}`);
  marked.classList.add("on");
  marked.scrollIntoView({ block: "center" });
  document.querySelectorAll(".cite").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.id === id)));
}

/* ----------------------------------------------------- the benchmark */

const pct = (x) => `${(100 * x).toFixed(1)}%`;
const cell = (v, f = pct) => (typeof v === "object" ? el("td", {}, f(v.mean), el("small", {}, `${f(v.low)} to ${f(v.high)}`)) : el("td", {}, f(v)));

function table(caption, head, rows) {
  return el("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": caption }, el("table", {}, el("caption", {}, caption),
    el("thead", {}, el("tr", {}, head.map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, rows.map((r) => el("tr", { class: r.ours ? "ours" : null }, el("th", { scope: "row" }, r.name), r.cells)))));
}

function benchmarkView(b) {
  const out = [el("h2", {}, "Benchmark"), el("p", {}, "Every number below was measured by running this code on the 80 patient records. The settings were chosen on 28 of these patients, and only the other 52 count here. The scripts are in the project's benchmarks folder, so the results can be repeated.")];
  const { retrieval: r, reports: w, checker: c, questions: q } = b;
  if (r) {
    const names = { first_version: "Search method of the first version", words: "Word search only", meaning: "Meaning search only", combined: "This version" };
    out.push(el("section", {}, el("h2", {}, "Finding the right passage"),
      el("p", {}, `${r.questions} questions about ${r.patients} patients, each with a known answer. The table shows how often the passage holding the answer is among the first ${r.k} results.`),
      table("Range in small print: 95% confidence interval", ["Search", `Answer in the first ${r.k}`, "Share of all matching passages", "Rank score (nDCG)"],
        Object.entries(names).map(([k, name]) => ({ name, ours: k === "combined", cells: [cell(r.methods[k].hit), cell(r.methods[k].recall), cell(r.methods[k].ndcg, (x) => x.toFixed(3))] }))),
      el("ul", { class: "notes" },
        el("li", {}, `The first version searched all patients together and then dropped other people's passages. For ${pct(r.methods.first_version.nothing_found)} of the questions nothing was left.`),
        el("li", {}, `One search takes ${Math.round(r.ms_per_search)} milliseconds on a laptop.`))));
  }
  if (w) {
    const names = { alone: "Language model alone, no search or check", quoted: "Quoted sentences, no language model", unchecked: "This version, before the check", ours: "This version" };
    out.push(el("section", {}, el("h2", {}, "Quality of the summaries"),
      el("p", {}, `Summaries of ${w.patients} patients compared with the reference summaries that come with the dataset. The references are never shown to the system.`),
      table("Range in small print: 95% confidence interval", ["Method", "Statements supported by the record", "Reference facts covered", "ROUGE-1", "Similarity in meaning"],
        Object.entries(names).filter(([k]) => w.methods[k]).map(([k, name]) => ({ name, ours: k === "ours", cells: [cell(w.methods[k].supported), cell(w.methods[k].coverage), cell(w.methods[k].rouge1, (x) => x.toFixed(3)), cell(w.methods[k].similarity, (x) => x.toFixed(3))] }))),
      el("ul", { class: "notes" },
        el("li", {}, `Whether the record supports a statement was judged by a separate model that is not part of this project. It is not perfect either: it accepted ${pct(w.judge_check.reference_statements_accepted)} of the reference statements, and ${pct(w.judge_check.other_patients_accepted)} of statements about a different patient.`),
        el("li", {}, `The model wrote ${w.written.toLocaleString("en")} statements. The check kept ${w.kept.toLocaleString("en")} and removed ${w.removed.toLocaleString("en")}. For ${w.corrected.toLocaleString("en")} of the kept ones it corrected the source.`),
        el("li", {}, `Writing and checking one summary took ${w.seconds.toFixed(0)} seconds on average on a laptop with a 4 GB graphics card.`))));
  }
  if (c) {
    out.push(el("section", {}, el("h2", {}, "Catching mistakes"),
      el("p", {}, "Mistakes were planted in correct statements to see whether the check removes them. The last row shows how often it wrongly removes a statement that is true."),
      table("Share of statements removed", ["Planted mistake", "Removed", "Tested"], c.rows.map((x) => ({ name: x.name, ours: x.correct === true, cells: [cell(x.removed), el("td", {}, String(x.tested))] })))));
  }
  if (q) {
    out.push(el("section", {}, el("h2", {}, "Answering questions"),
      el("p", {}, `${q.answerable.tested} questions that the record answers, and ${q.unanswerable.tested} that it does not, taken from other patients.`),
      table("Results with the language model", ["Measure", "Result", "Tested"], [
        { name: "Gives an answer when there is one", cells: [cell(q.answerable.answered), el("td", {}, String(q.answerable.tested))] },
        { name: "Answer matches the reference", cells: [cell(q.answerable.correct), el("td", {}, String(q.answerable.tested))] },
        { name: "Says the record does not answer, when it does not", cells: [cell(q.unanswerable.declined), el("td", {}, String(q.unanswerable.tested))] },
      ]),
      el("ul", { class: "notes" }, el("li", {}, `The comparison with the reference is strict: an answer with only part of the facts counts as wrong. An answer takes ${q.seconds.toFixed(1)} seconds on average.`))));
  }
  out.push(el("section", {}, el("h2", {}, "What these numbers do not show"), el("ul", { class: "notes" },
    el("li", {}, "The reference summaries and answers were written by GPT-4 from the same notes, not by a clinician."),
    el("li", {}, "The check compares words, numbers, sides of the body and yes or no. It does not understand medicine, so a statement can pass and still be misleading."),
    el("li", {}, "The notes are published case reports, which are tidier than everyday hospital notes."),
    el("li", {}, "Some mistakes in the code were found by reading summaries of the 52 test patients, so results on completely new patients may be a little lower."))));
  $("benchmark").replaceChildren(...out);
}

/* ----------------------------------------------------------- pages */

async function openPatient(id) {
  try {
    const p = await get(`patients/${id}`);
    current = p;
    marked = null;
    document.title = `${who(p)} | Clinical RAG`;
    drawSummary(p);
    drawRecord(p);
    drawList();
    const row = document.querySelector('#names a[aria-current="true"]');
    if (row) { const list = $("names"); const y = row.offsetTop - list.offsetTop; if (y < list.scrollTop || y > list.scrollTop + list.clientHeight - row.offsetHeight) list.scrollTop = y; }
  } catch (err) {
    $("summary").replaceChildren(el("p", { class: "error" }, err.message));
    $("record").replaceChildren();
  }
}

async function route() {
  const [page, id] = location.hash.replace(/^#\/?/, "").split("/");
  const onBenchmark = page === "benchmark";
  $("patients").hidden = onBenchmark;
  $("benchmark").hidden = !onBenchmark;
  document.querySelectorAll("nav a").forEach((a) => (a.dataset.page === "benchmark") === onBenchmark ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (onBenchmark) {
    document.title = "Benchmark | Clinical RAG";
    window.scrollTo(0, 0);
    if (!$("benchmark").childElementCount) {
      try { benchmarkView(await get("benchmark")); } catch (err) { $("benchmark").replaceChildren(el("p", { class: "error" }, err.message)); }
    }
    return;
  }
  const first = patients[0];
  const wanted = page === "patient" && id ? id : first && first.id;
  if (wanted && (!current || current.id !== wanted)) {
    const picked = page === "patient";
    await openPatient(wanted);
    if (picked && matchMedia("(max-width: 46rem)").matches) $("summary").scrollIntoView();
  }
}

async function start() {
  try {
    const [list, s] = await Promise.all([get("patients"), saved ? status : get("status")]);
    patients = list.patients;
    status = s;
  } catch (err) {
    $("patients").hidden = false;
    $("summary").replaceChildren(el("p", { class: "error" }, err.message));
    return;
  }
  drawList();
  $("find").addEventListener("input", drawList);
  window.addEventListener("hashchange", route);
  route();
}

start();
