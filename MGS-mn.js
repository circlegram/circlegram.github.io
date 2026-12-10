"use strict";
/* ---------- Config ---------- */
const CONFIG = {
  WEBGPU_MODEL: "SmolLM2-360M-Instruct-q4f16_1-MLC",
  WEBLLM_URL: "https://esm.run/@mlc-ai/web-llm",
  WASM_MODEL: "HuggingFaceTB/SmolLM2-360M-Instruct",
  WASM_DTYPE: "q4",
  TJS_URL: "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1",
  NORMAL: { maxTokens: 220, ctxChars: 1600, pages: 3, sentences: 4 },
  LEGACY: { maxTokens: 96, ctxChars: 700, pages: 2, sentences: 2 },
  WIKI_API: "https://en.wikipedia.org/w/api.php",
  HISTORY_KEY: "pcs.history.v1",
  LOWMEM_KEY: "pcs.lowmem",
  MAX_SAVED_TURNS: 40,
};

const STOP = new Set(
  "a an and are as at be but by can could did do does for from had has have how i if in into is it its me my of on or our so than that the their them then there these they this to us was we were what when where which who whom why will with would you your tell about explain give please know much many some any".split(" ")
);

const $ = (id) => document.getElementById(id);
const el = { body: document.body, log: $("log"), q: $("q"), send: $("send"), stop: $("stop"),
  msg: $("msg"), legacy: $("legacy"), form: $("f"), dock: $("dock") };

const state = {
  engine: null, kind: "search", plan: "search", canModel: false, gpu: false,
  loading: false, busy: false, stopReq: false, crit: null, ctl: null,
  turns: [], lastKw: [], cache: new Map(),
};

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};
const setStatus = (t) => { el.msg.textContent = t; };
const budget = () => (el.legacy.checked ? CONFIG.LEGACY : CONFIG.NORMAL);
const activeKind = () => (state.engine && !el.legacy.checked ? state.kind : "search");

/* ---------- Capability probe ---------- */
async function detect() {
  const mem = navigator.deviceMemory;
  if (navigator.gpu) { try { state.gpu = !!(await navigator.gpu.requestAdapter()); } catch {} }
  let hasDyn = false;
  try { new Function('return import("data:text/javascript,")'); hasDyn = true; } catch {}
  state.canModel = typeof WebAssembly === "object" && hasDyn && (mem === undefined || mem >= 2);
  state.plan = !state.canModel ? "search" : state.gpu ? "webgpu" : "wasm";

  const saved = store.get(CONFIG.LOWMEM_KEY);
  const saveData = !!navigator.connection?.saveData;
  el.legacy.checked = !state.canModel || (saved !== null ? saved === "1" : (mem !== undefined && mem <= 2) || saveData);
  el.legacy.disabled = !state.canModel;
}

/* ---------- Model loading (starts automatically on first question) ---------- */
function showProgress(frac, text) {
  setStatus(`${text} (${Math.max(0, Math.min(100, Math.round(frac * 100)))}%)`);
}

async function loadWebGPU() {
  const { CreateMLCEngine } = await import(CONFIG.WEBLLM_URL);
  return CreateMLCEngine(CONFIG.WEBGPU_MODEL, {
    initProgressCallback: (r) => showProgress(r.progress || 0, (r.text || "Loading model").slice(0, 60)),
  });
}

async function loadWasm() {
  const tjs = await import(CONFIG.TJS_URL);
  tjs.env.useBrowserCache = true;
  if (state.mirror) tjs.env.remoteHost = "https://hf-mirror.com/";
  const files = new Map();
  const gen = await tjs.pipeline("text-generation", CONFIG.WASM_MODEL, {
    device: "wasm", dtype: CONFIG.WASM_DTYPE,
    progress_callback: (p) => {
      if (p.status === "progress" && p.total) {
        files.set(p.file, { l: p.loaded, t: p.total });
        let l = 0, t = 0;
        for (const v of files.values()) { l += v.l; t += v.t; }
        showProgress(l / t, `Downloading model ${Math.round(l / 1048576)}/${Math.round(t / 1048576)} MB`);
      }
    },
  });
  gen.__tjs = tjs;
  return gen;
}

async function loadModel() {
  if (state.loading || state.engine || !state.canModel || el.legacy.checked) return;
  state.loading = true;
  navigator.storage?.persist?.().catch?.(() => {});
  try {
    state.engine = await (state.plan === "webgpu" ? loadWebGPU : loadWasm)();
    state.kind = state.plan;
    setStatus(`Model ready (${state.kind.toUpperCase()}).`);
  } catch (err) {
    state.engine = null;
    if (state.plan === "webgpu") {
      state.plan = "wasm"; state.loading = false;
      setStatus("WebGPU failed, trying WASM…");
      return loadModel();
    }
    if (!state.mirror) {
      state.mirror = true; state.loading = false;
      setStatus("Download blocked, trying a mirror…");
      return loadModel();
    }
    setStatus("Model download is blocked on this network (huggingface.co unreachable). Using search answers.");
  } finally {
    state.loading = false;
  }
}

/* ---------- Keywords & Wikipedia ---------- */
function extractKeywords(text) {
  const words = text.replace(/[^\p{L}\p{N}\s'-]/gu, " ").split(/\s+/).filter(Boolean);
  const scored = new Map();
  words.forEach((w, i) => {
    const lw = w.toLowerCase();
    if (lw.length < 3 || STOP.has(lw) || scored.has(lw)) return;
    scored.set(lw, w.length + (i > 0 && w[0] !== lw[0] ? 4 : 0));
  });
  return [...scored.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([w]) => w);
}

async function wikiQuery(params, signal, retries = 1) {
  const qs = new URLSearchParams({ format: "json", origin: "*", formatversion: "2", ...params });
  let res;
  try { res = await fetch(`${CONFIG.WIKI_API}?${qs}`, { signal }); }
  catch (e) { if (e.name === "AbortError") throw e; throw new Error("Network error. Check your connection."); }
  if (res.status === 429 && retries > 0) {
    await new Promise((r) => setTimeout(r, 1500));
    return wikiQuery(params, signal, retries - 1);
  }
  if (res.status === 429) throw new Error("Wikipedia rate limit hit. Wait a few seconds and retry.");
  if (!res.ok) throw new Error(`Wikipedia returned HTTP ${res.status}.`);
  const data = await res.json();
  if (data.error) throw new Error(`Wikipedia API: ${data.error.info}`);
  return data;
}

async function searchWikipedia(keywords, limit, signal) {
  const key = `${keywords.join(" ")}|${limit}`;
  if (state.cache.has(key)) return state.cache.get(key);
  const sd = await wikiQuery({ action: "query", list: "search", srsearch: keywords.join(" "), srlimit: String(limit), srprop: "" }, signal);
  const hits = sd.query?.search ?? [];
  if (!hits.length) return [];
  const ed = await wikiQuery({
    action: "query", prop: "extracts", exintro: "1", explaintext: "1", exchars: "900",
    exlimit: String(limit), pageids: hits.map((h) => h.pageid).join("|"),
  }, signal);
  const pages = new Map((ed.query?.pages ?? []).map((p) => [p.pageid, p.extract?.trim() || ""]));
  const results = hits
    .map((h) => ({ title: h.title, text: pages.get(h.pageid) || "", url: `https://en.wikipedia.org/?curid=${h.pageid}` }))
    .filter((r) => r.text);
  state.cache.set(key, results);
  if (state.cache.size > 30) state.cache.delete(state.cache.keys().next().value);
  return results;
}

/* ---------- Small talk (no search needed) ---------- */
const SMALL = [
  [/\b(hi+|hello+|hey+|hola|namaste|good (morning|afternoon|evening))\b/g, "Hello!"],
  [/\bhow (are|r) (you|u)( doing)?\b|\bhow'?s it going\b|\bwhat'?s up\b|\bhow do you do\b/g, "I'm doing well, thanks for asking."],
  [/\b(thanks|thank you|thx|ty)\b/g, "You're welcome!"],
  [/\b(bye|goodbye|see you|good night)\b/g, "Goodbye! Come back any time."],
  [/\bwho are you\b|\bwhat are you\b|\bwhat can you do\b|\bwhat'?s your name\b|\bwhat is your name\b|\bhelp\b/g,
    "I'm Circlegram. I answer questions using Wikipedia, with a small on-device model when it's loaded."],
];
function smallTalk(text) {
  let rest = ` ${text.toLowerCase().replace(/[^a-z' ]/g, " ")} `;
  const parts = [];
  for (const [re, reply] of SMALL) {
    let hit = false;
    rest = rest.replace(re, () => { hit = true; return " "; });
    if (hit) parts.push(reply);
  }
  const left = rest.replace(/\b(there|circlegram|bro|buddy|friend|again|so|and|please|doing|today|you|u|a|lot|very|much)\b/g, "").trim();
  if (!parts.length || left) return "";
  const last = parts[parts.length - 1];
  const closing = /Goodbye|welcome/.test(last) ? "" : " Ask me anything and I'll look it up.";
  return parts.join(" ") + closing;
}

/* ---------- Answering ---------- */
const buildContext = (results, limit) => {
  const per = Math.floor(limit / Math.max(results.length, 1));
  return results.map((r, i) => `[${i + 1}] ${r.title}: ${r.text.slice(0, per)}`).join("\n");
};

const splitSentences = (t) => (t.match(/[^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$/g) || [t]).map((x) => x.trim());

function extractiveAnswer(results, keywords, question, maxSent) {
  const terms = new Set(`${keywords.join(" ")} ${question}`.toLowerCase().split(/\W+/).filter((w) => w.length > 2 && !STOP.has(w)));
  const cands = [];
  results.forEach((r, ri) => splitSentences(r.text).forEach((s, si) => {
    if (s.length <= 30) return;
    const lower = s.toLowerCase();
    let hits = 0;
    for (const t of terms) if (lower.includes(t)) hits++;
    cands.push({ s, ri, si, score: hits - si * 0.3 - ri * 0.2 });
  }));
  return cands.sort((a, b) => b.score - a.score).slice(0, maxSent)
    .sort((a, b) => a.ri - b.ri || a.si - b.si)
    .map((c) => `${c.s} [${c.ri + 1}]`).join(" ");
}

async function generateWithLLM(kind, outEl, results, question, B, onFirstToken) {
  outEl.textContent = "";
  const messages = [
    { role: "system", content: "Answer briefly using only the numbered notes and cite them like [1]. If the notes do not answer, say so. Earlier turns are context for follow-up questions." },
    ...state.turns.filter((t) => t.a).slice(-2).flatMap((t) => [
      { role: "user", content: t.q.slice(0, 200) },
      { role: "assistant", content: t.a.slice(0, 300) },
    ]),
    { role: "user", content: `Notes:\n${buildContext(results, B.ctxChars)}\n\nQuestion: ${question}` },
  ];
  const push = (chunk) => {
    if (!chunk) return;
    onFirstToken();
    outEl.textContent += chunk;
    scrollEnd();
  };
  if (kind === "webgpu") {
    const stream = await state.engine.chat.completions.create({ messages, stream: true, max_tokens: B.maxTokens, temperature: 0.2 });
    for await (const part of stream) {
      if (state.stopReq) break;
      push(part.choices?.[0]?.delta?.content);
    }
  } else {
    const tjs = state.engine.__tjs;
    const streamer = new tjs.TextStreamer(state.engine.tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: push });
    state.crit = new tjs.InterruptableStoppingCriteria();
    await state.engine(messages, { max_new_tokens: B.maxTokens, do_sample: false, streamer, stopping_criteria: state.crit });
  }
}

/* ---------- Rendering ---------- */
function scrollEnd(force) {
  const near = el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight < 140;
  if (force || near) el.log.scrollTop = el.log.scrollHeight;
}

function appendMsg(cls, text) {
  const div = document.createElement("div");
  div.className = `m ${cls}`.trim();
  div.textContent = text;
  el.log.append(div);
  scrollEnd(true);
  return div;
}

function appendMeta(node, sources, diagText) {
  if (sources.length) {
    const src = document.createElement("div");
    src.className = "src";
    src.append("Sources: ");
    sources.forEach((r, i) => {
      const a = document.createElement("a");
      a.href = r.url; a.target = "_blank"; a.rel = "noopener";
      a.textContent = `[${i + 1}] ${r.title}`;
      src.append(a);
    });
    node.append(src);
  }
  const diag = document.createElement("div");
  diag.className = "diag";
  diag.textContent = diagText;
  node.append(diag);
}

function addTools(node, turn) {
  const bar = document.createElement("div");
  bar.className = "tools";
  const mk = (label, fn) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn ghost sm"; b.textContent = label; b.onclick = () => fn(b);
    return b;
  };
  const copy = mk("Copy", async (b) => {
    try { await navigator.clipboard.writeText(turn.a); b.textContent = "Copied"; } catch { b.textContent = "Copy failed"; }
    setTimeout(() => (b.textContent = "Copy"), 1500);
  });
  const regen = mk("Regenerate", () => {
    if (state.busy || state.turns[state.turns.length - 1] !== turn) return;
    state.turns.pop(); turn.qnode.remove(); turn.node.remove(); saveTurns();
    ask(turn.q);
  });
  regen.dataset.regen = "1";
  el.log.querySelectorAll("[data-regen]").forEach((b) => { b.hidden = true; });
  bar.append(copy, regen);
  node.append(bar);
}

function saveTurns() {
  store.set(CONFIG.HISTORY_KEY, JSON.stringify(state.turns.slice(-CONFIG.MAX_SAVED_TURNS).map(({ q, a, src }) => ({ q, a, src }))));
}

function restoreTurns() {
  let saved = [];
  try { saved = JSON.parse(store.get(CONFIG.HISTORY_KEY) || "[]"); } catch {}
  if (!Array.isArray(saved) || !saved.length) return;
  el.body.className = "chatting";
  for (const t of saved) {
    const turn = { q: t.q, a: t.a, src: t.src || [] };
    turn.qnode = appendMsg("you", t.q);
    turn.node = appendMsg("", t.a);
    appendMeta(turn.node, turn.src, "restored from previous session");
    addTools(turn.node, turn);
    state.turns.push(turn);
  }
}

function clearChat() {
  if (state.busy) return;
  state.turns = []; saveTurns();
  el.log.replaceChildren();
  el.body.className = "landing";
  el.q.focus();
}

/* Landing -> chat: slide the input box down to the bottom (FLIP animation). */
function enterChat() {
  if (el.body.classList.contains("chatting")) return;
  const first = el.dock.getBoundingClientRect();
  el.body.className = "chatting";
  const last = el.dock.getBoundingClientRect();
  const dy = first.top - last.top;
  if (!dy || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  el.dock.style.transition = "none";
  el.dock.style.transform = `translateY(${dy}px)`;
  el.dock.getBoundingClientRect(); // force reflow
  el.dock.style.transition = "transform 650ms cubic-bezier(.2,.8,.2,1)";
  el.dock.style.transform = "";
  el.dock.addEventListener("transitionend", () => { el.dock.style.transition = ""; }, { once: true });
}

/* ---------- Ask ---------- */
async function ask(question) {
  if (state.busy || !question) return;
  state.busy = true; state.stopReq = false;
  state.ctl = new AbortController();
  el.send.disabled = true; el.stop.hidden = false;

  enterChat();
  ensureModelSoon();
  const qnode = appendMsg("you", question);
  const chat = smallTalk(question);
  let kws = chat ? [] : extractKeywords(question);
  if (!chat) {
    if (kws.length < 2 && state.lastKw.length) kws = [...new Set([...kws, ...state.lastKw])].slice(0, 4);
    state.lastKw = kws;
  }
  const out = appendMsg(chat ? "" : "live", chat || `Searching Wikipedia for: ${kws.join(", ") || question}…`);
  const t0 = performance.now();
  let tFirst = 0;
  const markFirst = () => { if (!tFirst) tFirst = performance.now(); };
  const B = budget();

  try {
    if (chat) {
      const turn = { q: question, a: chat, src: [], qnode, node: out };
      state.turns.push(turn); saveTurns();
      appendMeta(out, [], "Chat");
      addTools(out, turn);
      return;
    }
    const results = await searchWikipedia(kws.length ? kws : [question], B.pages, state.ctl.signal);
    if (!results.length) {
      out.textContent = `No Wikipedia matches for “${kws.join(" ")}”. Try rephrasing your question.`;
      return;
    }
    const kind = activeKind();
    const turn = { q: question, a: "", src: results.map(({ title, url }) => ({ title, url })), qnode, node: out };
    if (kind === "search") {
      out.textContent = extractiveAnswer(results, kws, question, B.sentences) || results[0].text.slice(0, 300);
      markFirst();
    } else {
      await generateWithLLM(kind, out, results, question, B, markFirst);
      if (!out.textContent.trim()) out.textContent = extractiveAnswer(results, kws, question, 3);
    }
    turn.a = out.textContent.trim();
    state.turns.push(turn); saveTurns();
    const total = Math.round(performance.now() - t0);
    const label = { webgpu: "WebGPU", wasm: "WASM", search: "Search" }[kind];
    appendMeta(out, turn.src, `${label} · first output ${Math.round((tFirst || performance.now()) - t0)} ms · total ${total} ms${state.stopReq ? " · stopped" : ""}`);
    addTools(out, turn);
  } catch (err) {
    if (err.name === "AbortError") out.textContent = "Stopped.";
    else { out.textContent = err.message; out.classList.add("err"); }
  } finally {
    out.classList.remove("live");
    state.busy = false; state.ctl = null;
    el.send.disabled = false; el.stop.hidden = true;
    el.q.focus();
  }
}

function ensureModelSoon() {
  if (!state.engine && !state.loading && state.canModel && !el.legacy.checked) loadModel();
}

/* ---------- Events & boot ---------- */
el.legacy.addEventListener("change", () => {
  store.set(CONFIG.LOWMEM_KEY, el.legacy.checked ? "1" : "0");
  if (el.legacy.checked) setStatus("Low-memory mode: fast search answers only.");
  else if (state.busy || el.body.classList.contains("chatting")) ensureModelSoon();
  else setStatus("");
});
el.stop.addEventListener("click", () => {
  state.stopReq = true;
  state.ctl?.abort();
  try { state.engine?.interruptGenerate?.(); } catch {}
  state.crit?.interrupt();
});
document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); el.q.focus(); }
  else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === "Backspace") { e.preventDefault(); clearChat(); }
  else if (e.key === "Escape" && state.busy) el.stop.click();
});
el.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const val = el.q.value.trim();
  el.q.value = "";
  ask(val);
});
window.addEventListener("error", (e) => setStatus(`Script error: ${e.message}`));
window.addEventListener("unhandledrejection", (e) => setStatus(`Error: ${e.reason?.message || e.reason}`));

restoreTurns();
detect().then(() => { if (state.turns.length) ensureModelSoon(); });
