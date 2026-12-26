const $ = (id) => document.getElementById(id);
const state = { models: [], languages: {}, tryUrl: null, compareUrls: [] };

async function synthesize(model, voice, text, speed) {
  const response = await fetch("/api/synthesize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, voice, text, speed }),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
    throw new Error(detail || `HTTP ${response.status}`);
  }
  const header = (name) => Number(response.headers.get(name));
  return {
    url: URL.createObjectURL(await response.blob()),
    latency: header("X-Latency-Seconds"),
    cold: response.headers.get("X-Cold") === "1",
    duration: header("X-Audio-Seconds"),
    rtf: header("X-RTF"),
    sampleRate: header("X-Sample-Rate"),
  };
}

function option(value, label, disabled = false) {
  const el = document.createElement("option");
  el.value = value;
  el.textContent = label;
  el.disabled = disabled;
  return el;
}

function setOptions(select, items, keepValue) {
  select.replaceChildren(...items.map(({ value, label, disabled }) => option(value, label, disabled)));
  const selected =
    items.find((item) => item.value === keepValue && !item.disabled) ??
    items.find((item) => !item.disabled);
  select.value = selected ? selected.value : "";
}

function modelsFor(language) {
  return state.models.filter((m) => m.languages.includes(language));
}

function voicesFor(model, language) {
  return model.voices.filter((v) => v.language === language);
}

function bindSpeed(input, label) {
  const update = () => (label.textContent = `${Number(input.value).toFixed(2)}x`);
  input.addEventListener("input", update);
  update();
}

function selectTab(name) {
  document.querySelectorAll("[role=tab]").forEach((tab) => {
    tab.setAttribute("aria-selected", String(tab.dataset.tab === name));
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.hidden = panel.id !== `tab-${name}`;
  });
  if (name === "benchmark") loadBenchmark();
}

function renderTryModels() {
  const language = $("try-language").value;
  setOptions(
    $("try-model"),
    modelsFor(language).map((m) => ({
      value: m.id,
      label: m.available ? m.name : `${m.name} (not installed)`,
      disabled: !m.available,
    })),
    $("try-model").value,
  );
  renderTryVoices();
}

function renderTryVoices() {
  const language = $("try-language").value;
  const model = state.models.find((m) => m.id === $("try-model").value);
  if (!model) {
    $("try-voice").replaceChildren();
    $("try-model-info").textContent = "No installed model supports this language.";
    $("try-run").disabled = true;
    return;
  }
  setOptions(
    $("try-voice"),
    voicesFor(model, language).map((v) => ({ value: v.id, label: v.name })),
    $("try-voice").value,
  );
  $("try-speed").disabled = !model.speed_control;
  const notes = [model.description, `License: ${model.license}.`];
  if (!model.speed_control) notes.push("This model has no speed control.");
  if (model.online) notes.push("Needs an internet connection.");
  $("try-model-info").textContent = notes.join(" ");
  $("try-run").disabled = false;
}

async function runTry() {
  const button = $("try-run");
  if (button.disabled) return;
  button.disabled = true;
  button.textContent = "Synthesizing...";
  $("try-error").hidden = true;
  try {
    const result = await synthesize(
      $("try-model").value,
      $("try-voice").value,
      $("try-text").value,
      Number($("try-speed").value),
    );
    if (state.tryUrl) URL.revokeObjectURL(state.tryUrl);
    state.tryUrl = result.url;
    $("try-audio").src = result.url;
    $("try-download").href = result.url;
    $("try-download").download = `${$("try-model").value}-${$("try-voice").value}.wav`;
    const metrics = [
      ["Latency", `${result.latency.toFixed(3)} s`],
      ["Audio length", `${result.duration.toFixed(2)} s`],
      ["Real-time factor", result.rtf.toFixed(3)],
      ["Sample rate", `${result.sampleRate} Hz`],
    ];
    if (result.cold) metrics.push(["Note", "Cold start, so latency includes loading the model"]);
    $("try-metrics").replaceChildren(
      ...metrics.flatMap(([term, value]) => {
        const dt = document.createElement("dt");
        const dd = document.createElement("dd");
        dt.textContent = term;
        dd.textContent = value;
        return [dt, dd];
      }),
    );
    $("try-result").hidden = false;
    $("try-audio").play().catch(() => {});
  } catch (error) {
    $("try-error").textContent = error.message;
    $("try-error").hidden = false;
  } finally {
    button.textContent = "Synthesize";
    button.disabled = false;
  }
}

function renderCompareModels() {
  const language = $("compare-language").value;
  $("compare-models").replaceChildren(
    ...modelsFor(language).map((model) => {
      const row = document.createElement("div");
      row.className = "model-row";
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = model.id;
      box.checked = model.available && !model.online;
      box.disabled = !model.available;
      label.append(box, ` ${model.name}`);
      if (!model.available) label.append(` (not installed: ${model.install_hint})`);
      const voice = document.createElement("select");
      voice.dataset.model = model.id;
      voice.setAttribute("aria-label", `${model.name} voice`);
      setOptions(voice, voicesFor(model, language).map((v) => ({ value: v.id, label: v.name })));
      voice.disabled = !model.available;
      row.append(label, voice);
      return row;
    }),
  );
}

async function runComparePick(pick, text, requestedSpeed, cells) {
  cells[2].textContent = "running...";
  try {
    const speed = pick.model.speed_control ? requestedSpeed : 1;
    const result = await synthesize(pick.model.id, pick.voice, text, speed);
    state.compareUrls.push(result.url);
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = result.url;
    cells[2].replaceChildren(audio);
    cells[3].textContent = result.latency.toFixed(3) + (result.cold ? " (includes loading)" : "");
    cells[4].textContent = result.duration.toFixed(2);
    cells[5].textContent = result.rtf.toFixed(3);
  } catch (error) {
    cells[2].textContent = error.message;
    cells[2].className = "error";
  }
}

async function runCompare() {
  const button = $("compare-run");
  const picks = [...$("compare-models").querySelectorAll("input:checked")].map((box) => ({
    model: state.models.find((m) => m.id === box.value),
    voice: $("compare-models").querySelector(`select[data-model="${box.value}"]`).value,
  }));
  if (!picks.length) return;
  button.disabled = true;
  state.compareUrls.forEach((url) => URL.revokeObjectURL(url));
  state.compareUrls = [];
  const text = $("compare-text").value;
  const speed = Number($("compare-speed").value);
  const body = $("compare-table").querySelector("tbody");
  body.replaceChildren();
  $("compare-table").hidden = false;
  try {
    const rows = picks.map((pick) => {
      const row = body.insertRow();
      const cells = Array.from({ length: 6 }, () => row.insertCell());
      cells[0].textContent = pick.model.name;
      cells[1].textContent = pick.model.voices.find((v) => v.id === pick.voice).name;
      cells[2].textContent = "queued";
      return { pick, cells };
    });
    const onlineTasks = rows
      .filter(({ pick }) => pick.model.online)
      .map(({ pick, cells }) => runComparePick(pick, text, speed, cells));
    const localRows = rows.filter(({ pick }) => !pick.model.online);
    for (const { pick, cells } of localRows) {
      await runComparePick(pick, text, speed, cells);
    }
    await Promise.all(onlineTasks);
  } finally {
    button.disabled = false;
  }
}

async function loadBenchmark() {
  const response = await fetch("/api/benchmark");
  if (!response.ok) return;
  const rows = await response.json();
  $("benchmark-empty").hidden = rows.length > 0;
  $("benchmark-table").hidden = rows.length === 0;
  const names = Object.fromEntries(state.models.map((m) => [m.id, m.name]));
  $("benchmark-table").querySelector("tbody").replaceChildren(
    ...rows.map((r) => {
      const tr = document.createElement("tr");
      const name = names[r.model] ?? r.model;
      const values = r.error
        ? [name, "", "", `failed: ${r.error}`, "", "", "", "", ""]
        : [
            name,
            state.languages[r.language]?.name ?? r.language,
            r.voice,
            r.first_call_s.toFixed(2),
            r.latency_median_s.toFixed(3),
            `${r.latency_min_s.toFixed(3)} to ${r.latency_max_s.toFixed(3)}`,
            r.rtf == null ? "n/a" : r.rtf.toFixed(3),
            r.peak_rss_mb.toFixed(0),
            r.error_rate == null ? "not scored" : `${(r.error_rate * 100).toFixed(1)}% ${r.metric}`,
          ];
      tr.replaceChildren(
        ...values.map((v) => {
          const td = document.createElement("td");
          td.textContent = v;
          return td;
        }),
      );
      return tr;
    }),
  );
}

async function refreshSystem() {
  if (document.hidden) return;
  const response = await fetch("/api/system").catch(() => null);
  if (!response?.ok) return;
  const info = await response.json();
  const loaded = info.loaded_models.length ? info.loaded_models.join(", ") : "none";
  $("system").textContent =
    `Server RAM ${Math.round(info.process_rss_mb)} MB, system RAM ${Math.round(info.ram_used_mb / 1000)} of ` +
    `${Math.round(info.ram_total_mb / 1000)} GB, CPU ${Math.round(info.cpu_percent)}%. Loaded models: ${loaded}.`;
}

async function init() {
  const fetchJson = async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} from ${url}`);
    return response.json();
  };
  const [languages, models] = await Promise.all([
    fetchJson("/api/languages"),
    fetchJson("/api/models"),
  ]);
  state.languages = languages;
  state.models = models;
  const languageOptions = Object.entries(languages).map(([code, lang]) => ({
    value: code,
    label: lang.name,
  }));
  for (const prefix of ["try", "compare"]) {
    setOptions($(`${prefix}-language`), languageOptions);
    bindSpeed($(`${prefix}-speed`), $(`${prefix}-speed-value`));
    $(`${prefix}-text`).value = languages[$(`${prefix}-language`).value].sample;
    $(`${prefix}-language`).addEventListener("change", (event) => {
      $(`${prefix}-text`).value = languages[event.target.value].sample;
      if (prefix === "try") {
        renderTryModels();
      } else {
        renderCompareModels();
      }
    });
  }
  document.querySelectorAll("[role=tab]").forEach((tab) => {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab));
  });
  document.addEventListener("visibilitychange", refreshSystem);
  $("try-model").addEventListener("change", renderTryVoices);
  $("try-run").addEventListener("click", runTry);
  $("try-text").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) runTry();
  });
  $("compare-run").addEventListener("click", runCompare);
  renderTryModels();
  renderCompareModels();
  refreshSystem();
  setInterval(refreshSystem, 5000);
}

init();
