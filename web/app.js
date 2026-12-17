const TARGET_STEPS = 200;
const CHUNK = 10;
let META = null;
let SNAP = null;
let running = false;

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

const $ = (id) => document.getElementById(id);
const pct = (v) => (100 * v).toFixed(0) + "%";
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const kb = (b) => (b / 1024).toFixed(1) + " KB";

document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "bench") loadBench();
}));

function drawLoss() {
  const svg = $("loss-chart");
  const w = svg.clientWidth || 700, h = 180, pad = 34;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const L = SNAP ? SNAP.losses : [];
  const maxY = Math.max(1, ...L);
  const n = Math.max(TARGET_STEPS, L.length);
  const xs = (i) => pad + (i / Math.max(n - 1, 1)) * (w - pad - 10);
  const ys = (v) => h - 20 - (v / maxY) * (h - 30);
  let out = `<line x1="${pad}" y1="${ys(0)}" x2="${w - 10}" y2="${ys(0)}" stroke="#253040"/>`;
  out += `<text x="4" y="${ys(maxY) + 4}" fill="#8b98a5" font-size="10">${maxY.toFixed(1)}</text>`;
  out += `<text x="4" y="${ys(0) + 4}" fill="#8b98a5" font-size="10">0</text>`;
  if (L.length > 1) {
    out += `<polyline fill="none" stroke="#5fd0a0" stroke-width="1.5" points="${L.map((v, i) => `${xs(i)},${ys(v)}`).join(" ")}"/>`;
  }
  svg.innerHTML = out;
}

function render() {
  const s = SNAP.summary;
  $("m-step").textContent = s.steps;
  $("m-train").textContent = s.trainable_params.toLocaleString() + " (" + (100 * s.trainable_fraction).toFixed(1) + "%)";
  $("m-secs").textContent = s.train_seconds.toFixed(1) + " s";
  const last = SNAP.losses.slice(-10);
  $("m-loss").textContent = last.length ? (last.reduce((a, b) => a + b, 0) / last.length).toFixed(3) : "-";
  $("status").textContent = `${s.mode === "lora" ? `LoRA r=${s.r}, alpha=${s.alpha}` : "full fine-tune"}, lr ${s.lr}`;
  drawLoss();
}

async function init() {
  META = await api("/api/meta");
  const c = META.config;
  $("meta-line").textContent = `Base model: ${c.n_layers} layers x ${c.n_heads} heads, d_model ${c.d_model}, vocab ${c.vocab_size} words, ` +
    `${META.base_params.toLocaleString()} params, pretrained ${META.pretrain.steps || "?"} steps in ${META.pretrain.seconds || "?"} s. No PyTorch: numpy + a hand-written autodiff engine.`;
  $("m-probe").textContent = pct(META.knowledge_probe.accuracy);
  $("m-base").textContent = pct(META.base_held_accuracy);
  $("m-params").textContent = META.base_params.toLocaleString();
  $("held-words").textContent = META.held_examples.map((e) => e.split(" ")[2]).join(", ");
  SNAP = await api("/api/state");
  render();
}

$("btn-reset").addEventListener("click", async () => {
  running = false;
  SNAP = await api("/api/reset", { mode: $("sel-mode").value, targets: $("sel-targets").value, r: +$("sel-r").value, alpha: 2 * +$("sel-r").value });
  $("eval-metrics").innerHTML = ""; $("eval-rows").innerHTML = "";
  render();
});

$("sel-mode").addEventListener("change", () => {
  const lora = $("sel-mode").value === "lora";
  $("sel-targets").disabled = !lora; $("sel-r").disabled = !lora;
});

$("btn-train").addEventListener("click", async () => {
  if (running) return;
  running = true;
  $("btn-train").disabled = true; $("btn-pause").disabled = false;
  const goal = SNAP.summary.steps + TARGET_STEPS;
  try {
    while (running && SNAP.summary.steps < Math.min(goal, META.max_steps)) {
      SNAP = await api("/api/step", { n: CHUNK });
      render();
    }
    if (SNAP.summary.steps >= META.max_steps) $("status").textContent += " (step cap reached; reset to train again)";
  } catch (e) { $("status").textContent = e.message; }
  running = false;
  $("btn-train").disabled = false; $("btn-pause").disabled = true;
  runEval();
});

$("btn-pause").addEventListener("click", () => { running = false; });

async function runEval() {
  $("eval-status").textContent = "evaluating…";
  const ev = await api("/api/eval", {});
  $("eval-status").textContent = `after ${SNAP.summary.steps} steps`;
  const m = (label, v, cls) => `<div class="metric"><div class="label">${label}</div><div class="value ${cls || ""}">${v}</div></div>`;
  $("eval-metrics").innerHTML = m("Held-out accuracy", pct(ev.held_accuracy), "accent") + m("Base model", pct(ev.base_held_accuracy), "accent2") +
    m("Train accuracy", pct(ev.train_accuracy)) + m("Corpus loss", ev.corpus_loss.toFixed(2)) +
    Object.entries(ev.held_by_task).map(([k, v]) => m(k + " (held-out)", pct(v))).join("");
  $("eval-rows").innerHTML = ev.held_rows.map((r) =>
    `<tr><td class="mono-cell">${esc(r.prompt)}</td><td class="mono-cell">${esc(r.target)}</td><td class="mono-cell">${esc(r.got)}</td><td>${r.ok ? '<span class="ok">correct</span>' : '<span class="bad">wrong</span>'}</td></tr>`).join("");
}
$("btn-eval").addEventListener("click", runEval);

$("btn-compare").addEventListener("click", async () => {
  try {
    const c = await api("/api/compare", { prompt: $("prompt").value });
    $("out-base").textContent = c.prompt + c.base;
    $("out-tuned").textContent = c.prompt + c.tuned;
    $("cmp-note").textContent = `Fine-tuned model is the current ${c.mode} run at step ${c.steps}.`;
  } catch (e) { $("cmp-note").textContent = e.message; }
});

$("btn-check").addEventListener("click", async () => {
  try {
    const c = await api("/api/lora-check");
    const m = (label, v, cls) => `<div class="metric"><div class="label">${label}</div><div class="value ${cls || ""}">${v}</div></div>`;
    $("check-metrics").innerHTML = m("Base weight max drift", c.base_weight_max_drift.toExponential(1), "accent") +
      m("Merged vs unmerged max |diff|", c.merge_max_abs_diff.toExponential(1), "accent") +
      m("Max rank of any &Delta;W", Math.max(...c.adapters.map((a) => a.numerical_rank)) + " (r = " + c.adapters[0].r + ")", "accent2");
    $("check-status").textContent = `measured at step ${c.steps}`;
    $("spectra").innerHTML = c.adapters.map((a) => {
      const mx = Math.max(...a.singular_values, 1e-12);
      const bars = a.singular_values.map((v, i) => `<div class="sv" title="${v.toExponential(2)}" style="height:${Math.max(2, 60 * v / mx)}px;background:${i < a.r ? "#5fd0a0" : "#253040"}"></div>`).join("");
      return `<div class="spec-row"><div class="bar-label">${a.name}<br><span class="legend">|&Delta;W| ${a.delta_norm.toFixed(3)} vs |W| ${a.base_norm.toFixed(2)}</span></div><div class="sv-wrap">${bars}</div></div>`;
    }).join("");
  } catch (e) { $("check-status").textContent = e.message; }
});

let BENCH = null;
async function loadBench() {
  if (BENCH) return;
  try { BENCH = await api("/api/bench"); } catch (e) { $("bench-sub").textContent = e.message; return; }
  $("bench-sub").textContent = `Every row: same instruction data, same ${BENCH.steps} steps, mean over seeds ${BENCH.seeds.join(", ")}. ` +
    `Held-out = 17 words never seen in an instruction. Corpus loss = next-word loss on held-out pretraining text (base = lower is better; a rise is forgetting).`;
  $("bench-rows").innerHTML = BENCH.rows.map((r) => `<tr><td>${esc(r.label)}</td><td>${r.trainable_params.toLocaleString()}</td>` +
    `<td>${pct(r.held_accuracy)}${r.held_accuracy_per_seed ? ` <span class="legend">(${r.held_accuracy_per_seed.map(pct).join(" ")})</span>` : ""}</td>` +
    `<td>${pct(r.train_accuracy)}</td><td>${r.corpus_loss.toFixed(2)}</td><td>${kb(r.checkpoint_bytes)}</td><td>${r.train_seconds.toFixed(1)} s</td></tr>`).join("");
  $("bench-bars").innerHTML = BENCH.rows.map((r) => `<div class="bar-row"><div class="bar-label" style="width:260px">${esc(r.label)}</div>` +
    `<div class="bar-track"><div class="bar-fill ${r.trainable_params === 0 ? "pop" : "mf"}" style="width:${100 * r.held_accuracy}%"></div></div><div class="bar-value">${pct(r.held_accuracy)}</div></div>`).join("");
}

init();
