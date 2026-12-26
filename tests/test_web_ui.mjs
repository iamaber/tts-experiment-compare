import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

class FakeElement {
  constructor(tag, id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.children = [];
    this.dataset = {};
    this.attributes = {};
    this.listeners = new Map();
    this.value = "";
    this.textContent = "";
    this.disabled = false;
    this.hidden = false;
    this.checked = false;
    this.type = "";
    this.className = "";
    this.src = "";
    this.href = "";
    this.download = "";
  }
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = [...nodes];
  }
  setAttribute(k, v) {
    this.attributes[k] = v;
  }
  addEventListener(type, fn) {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }
  play() {
    return Promise.resolve();
  }
  insertRow() {
    const tr = new FakeElement("tr");
    tr.insertCell = () => {
      const td = new FakeElement("td");
      tr.children.push(td);
      return td;
    };
    this.children.push(tr);
    return tr;
  }
  querySelector(selector) {
    if (selector === "tbody") {
      return this.children.find((c) => c.tagName === "TBODY");
    }
    const modelMatch = selector.match(/^select\[data-model="(.+)"\]$/);
    if (modelMatch) {
      return this._walk().find(
        (c) => c.tagName === "SELECT" && c.dataset.model === modelMatch[1],
      );
    }
    return null;
  }
  querySelectorAll(selector) {
    if (selector === "input:checked") {
      return this._walk().filter((c) => c.tagName === "INPUT" && c.checked);
    }
    return [];
  }
  _walk() {
    const out = [];
    for (const child of this.children) {
      if (child instanceof FakeElement) {
        out.push(child, ...child._walk());
      }
    }
    return out;
  }
}

function makeHarness(models, benchmarkRows = []) {
  const elements = new Map();
  const add = (tag, id) => {
    const el = new FakeElement(tag, id);
    elements.set(id, el);
    return el;
  };
  add("div", "system");
  add("select", "try-language");
  add("select", "try-model");
  add("select", "try-voice");
  add("span", "try-speed-value");
  const trySpeed = add("input", "try-speed");
  trySpeed.value = "1";
  add("p", "try-model-info");
  add("textarea", "try-text");
  add("button", "try-run");
  add("p", "try-error");
  add("div", "try-result");
  add("audio", "try-audio");
  add("dl", "try-metrics");
  add("a", "try-download");
  add("select", "compare-language");
  add("span", "compare-speed-value");
  const cmpSpeed = add("input", "compare-speed");
  cmpSpeed.value = "1";
  add("textarea", "compare-text");
  add("div", "compare-models");
  add("button", "compare-run");
  const cmpTable = add("table", "compare-table");
  cmpTable.append(new FakeElement("tbody"));
  add("p", "benchmark-empty");
  const benchTable = add("table", "benchmark-table");
  benchTable.append(new FakeElement("tbody"));

  const tabs = ["try", "compare", "benchmark"].map((name) => {
    const btn = new FakeElement("button");
    btn.dataset.tab = name;
    return btn;
  });
  const panels = ["try", "compare", "benchmark"].map((name) => {
    const panel = new FakeElement("section", `tab-${name}`);
    return panel;
  });

  const docListeners = new Map();
  const document = {
    hidden: false,
    getElementById: (id) => elements.get(id),
    createElement: (tag) => new FakeElement(tag),
    querySelectorAll: (sel) => (sel === "[role=tab]" ? tabs : sel === ".panel" ? panels : []),
    addEventListener: (type, fn) => {
      const list = docListeners.get(type) ?? [];
      list.push(fn);
      docListeners.set(type, list);
    },
  };

  let blobSeq = 0;
  const revoked = [];
  const URL = {
    createObjectURL: () => `blob:test-${++blobSeq}`,
    revokeObjectURL: (u) => revoked.push(u),
  };

  const fetchLog = [];
  const inFlight = new Set();
  let maxEdgeOverlap = 0;
  let synthCalls = [];

  const fetch = async (url, opts) => {
    fetchLog.push(url);
    if (url === "/api/languages") {
      return {
        ok: true,
        json: async () => ({
          en: { name: "English", sample: "Hello world." },
          bn: { name: "Bangla", sample: "আমার বাংলা।" },
        }),
      };
    }
    if (url === "/api/models") {
      return { ok: true, json: async () => models };
    }
    if (url === "/api/benchmark") {
      return { ok: true, json: async () => benchmarkRows };
    }
    if (url === "/api/system") {
      return {
        ok: true,
        json: async () => ({
          process_rss_mb: 120,
          ram_used_mb: 8000,
          ram_total_mb: 24000,
          cpu_percent: 12,
          loaded_models: ["piper"],
        }),
      };
    }
    if (url === "/api/synthesize") {
      const body = JSON.parse(opts.body);
      synthCalls.push(body.model);
      inFlight.add(body.model);
      if (inFlight.has("edge") && inFlight.size > 1) {
        maxEdgeOverlap = Math.max(maxEdgeOverlap, inFlight.size);
      }
      await new Promise((r) => setTimeout(r, body.model === "edge" ? 30 : 10));
      inFlight.delete(body.model);
      const headers = new Map([
        ["X-Latency-Seconds", "0.05"],
        ["X-Cold", "0"],
        ["X-Audio-Seconds", "2.0"],
        ["X-RTF", "0.025"],
        ["X-Sample-Rate", "22050"],
      ]);
      return {
        ok: true,
        headers: { get: (k) => headers.get(k) ?? null },
        blob: async () => ({}),
      };
    }
    throw new Error(`unexpected fetch ${url}`);
  };

  const source = fs.readFileSync(
    path.resolve("src/ttsbench/web/app.js"),
    "utf8",
  );
  const context = vm.createContext({
    document,
    fetch,
    URL,
    setInterval: () => 1,
    console,
    Promise,
    Number,
    Math,
    Array,
    Object,
    String,
    Error,
  });
  vm.runInContext(source, context);
  return {
    context,
    elements,
    document,
    fetchLog,
    revoked,
    getMaxEdgeOverlap: () => maxEdgeOverlap,
    getSynthCalls: () => synthCalls,
  };
}

async function testDisabledModelsDisableTryRun() {
  const disabledHarness = makeHarness([
    {
      id: "piper",
      name: "Piper",
      description: "Fast",
      languages: ["en"],
      voices: [{ id: "v1", name: "V1", language: "en" }],
      online: false,
      speed_control: true,
      license: "MIT",
      available: false,
      install_hint: "uv sync --extra piper",
    },
  ]);
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(disabledHarness.elements.get("try-model").value, "");
  assert.equal(disabledHarness.elements.get("try-run").disabled, true);
}

async function testCompareHiddenPollingAndBenchmarkFallback() {
  const models = [
    {
      id: "piper",
      name: "Piper",
      description: "Fast",
      languages: ["en"],
      voices: [{ id: "en1", name: "Lessac", language: "en" }],
      online: false,
      speed_control: true,
      license: "MIT",
      available: true,
      install_hint: "uv sync --extra piper",
    },
    {
      id: "kokoro",
      name: "Kokoro 82M",
      description: "StyleTTS2",
      languages: ["en"],
      voices: [{ id: "af_heart", name: "Heart", language: "en" }],
      online: false,
      speed_control: true,
      license: "Apache-2.0",
      available: true,
      install_hint: "uv sync --extra kokoro",
    },
    {
      id: "edge",
      name: "Edge TTS",
      description: "Cloud",
      languages: ["en"],
      voices: [{ id: "aria", name: "Aria", language: "en" }],
      online: true,
      speed_control: true,
      license: "Microsoft",
      available: true,
      install_hint: "uv sync --extra edge",
    },
  ];
  const benchRows = [
    {
      model: "retired-model",
      language: "en",
      voice: "v",
      first_call_s: 1.0,
      latency_median_s: 0.1,
      latency_min_s: 0.1,
      latency_max_s: 0.2,
      rtf: null,
      peak_rss_mb: 100,
      error_rate: null,
      metric: "WER",
    },
  ];
  const h = makeHarness(models, benchRows);
  await new Promise((r) => setTimeout(r, 20));

  const sysCountBefore = h.fetchLog.filter((u) => u === "/api/system").length;
  h.document.hidden = true;
  await h.context.refreshSystem();
  assert.equal(
    h.fetchLog.filter((u) => u === "/api/system").length,
    sysCountBefore,
  );
  h.document.hidden = false;

  for (const box of h.elements.get("compare-models")._walk()) {
    if (box.tagName === "INPUT") box.checked = true;
  }
  await h.context.runCompare();
  assert.ok(h.getMaxEdgeOverlap() >= 2, "Edge should overlap with local Compare calls");
  assert.equal(h.elements.get("compare-run").disabled, false);
  assert.equal(h.revoked.length, 0);

  await h.context.runCompare();
  assert.equal(h.revoked.length, 3, "Second Compare run must revoke previous 3 blob URLs");

  await h.context.loadBenchmark();
  const tbody = h.elements.get("benchmark-table").querySelector("tbody");
  assert.equal(tbody.children.length, 1);
  const cells = tbody.children[0].children.map((td) => td.textContent);
  assert.equal(cells[0], "retired-model");
  assert.equal(cells[6], "n/a");
}

async function runTests() {
  await testDisabledModelsDisableTryRun();
  await testCompareHiddenPollingAndBenchmarkFallback();
  console.log("All web UI unit tests passed!");
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
