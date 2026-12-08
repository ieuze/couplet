const HF_SPACE_BASE = (window.COUPLET_HF_SPACE_URL || "https://ieuze-couplet.hf.space").replace(
  /\/$/,
  "",
);

const form = document.getElementById("couplet-form");
const upperInput = document.getElementById("upper-input");
const submitBtn = document.getElementById("submit-btn");
const rerollBtn = document.getElementById("reroll-btn");
const copyBtn = document.getElementById("copy-btn");
const layoutBtn = document.getElementById("layout-btn");
const hourToggle = document.getElementById("hour-toggle");
const infoWrap = document.getElementById("info-wrap");
const infoTrigger = document.getElementById("info-trigger");
const statusMsg = document.getElementById("status-msg");
const resultArea = document.getElementById("result-area");
const scrollsEl = document.getElementById("scrolls");
const upperDisplay = document.getElementById("upper-display");
const lowerDisplay = document.getElementById("lower-display");
const checksBar = document.getElementById("checks-bar");
const metaLine = document.getElementById("meta-line");

let currentUpper = "";
let seenLowers = [];
let manualLayout = null; // null = auto (vertical for <=14 chars, horizontal for longer)

/* --- Day / Candlelit-Night theme matching ieuze.com data-hour --- */
function applyHour(hour) {
  document.body.setAttribute("data-hour", hour);
  hourToggle.textContent = hour === "night" ? "白昼" : "烛夜";
  try {
    localStorage.setItem("couplet_hour", hour);
  } catch {
    // ignore storage errors
  }
}

(function initHour() {
  let saved = null;
  try {
    saved = localStorage.getItem("couplet_hour");
  } catch {
    // ignore
  }
  if (saved === "afternoon" || saved === "night") {
    applyHour(saved);
  } else {
    const h = new Date().getHours();
    applyHour(h >= 20 || h < 6 ? "night" : "afternoon");
  }
})();

hourToggle.addEventListener("click", () => {
  const cur = document.body.getAttribute("data-hour");
  applyHour(cur === "night" ? "afternoon" : "night");
});

/* --- Tap toggle for mobile/touch users (hover works automatically on desktop) --- */
if (infoWrap && infoTrigger) {
  const closeInfo = () => {
    infoWrap.classList.remove("open");
    infoTrigger.setAttribute("aria-expanded", "false");
  };
  infoTrigger.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpen = infoWrap.classList.toggle("open");
    infoTrigger.setAttribute("aria-expanded", String(isOpen));
    if (!isOpen) infoTrigger.blur();
  });
  document.addEventListener("click", (e) => {
    if (!infoWrap.contains(e.target)) closeInfo();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeInfo();
  });
  upperInput.addEventListener("focus", closeInfo);
}

/* --- Vertical / Horizontal scroll layout --- */
function applyLayout(mode) {
  scrollsEl.classList.toggle("vertical", mode === "vertical");
  scrollsEl.classList.toggle("horizontal", mode === "horizontal");
  layoutBtn.textContent = mode === "vertical" ? "横排手卷" : "竖排春联";
}

layoutBtn.addEventListener("click", () => {
  const isVertical = scrollsEl.classList.contains("vertical");
  manualLayout = isVertical ? "horizontal" : "vertical";
  applyLayout(manualLayout);
});

function setStatus(text, isVisible = true) {
  statusMsg.textContent = text;
  statusMsg.classList.toggle("hidden", !isVisible);
}

function renderChecks(checks) {
  checksBar.innerHTML = "";
  const items = [
    ["字数对齐", checks.length_ok],
    ["标点对齐", checks.punct_ok],
    ["同位不重字", checks.no_same_pos_char],
    ["联脚平仄", checks.end_tone_ok],
  ];
  if (checks.has_upper_repeat) {
    items.splice(2, 0, ["重字镜像", checks.repeat_mirror_ok]);
  }
  for (const [label, ok] of items) {
    const span = document.createElement("span");
    span.className = `pill ${ok ? "ok" : "warn"}`;
    span.textContent = `${label} ${ok ? "✓" : "△"}`;
    checksBar.appendChild(span);
  }
  const meter = document.createElement("span");
  meter.className = "pill";
  meter.textContent = `偶位平仄 ${Math.round((checks.meter_score || 0) * 100)}%`;
  checksBar.appendChild(meter);
}

/* --- Direct HF ZeroGPU Gradio API (visitor's own IP quota) + local /api/couplet fallback --- */
function shouldUseLocalApi() {
  if (window.COUPLET_API_MODE === "local") return true;
  if (window.COUPLET_API_MODE === "hf") return false;
  const host = location.hostname;
  return host === "localhost" || host === "127.0.0.1";
}

async function callLocalApi(upper, reroll) {
  const res = await fetch("/api/couplet", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ upper, reroll, avoid: reroll ? seenLowers : [] }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || data.detail || `请求失败 (${res.status})`);
  }
  return { ...data, via: "Local API" };
}

async function callHfZeroGpu(upper, reroll) {
  const headers = { "Content-Type": "application/json" };
  const params = new URLSearchParams(location.search);
  const hfToken = params.get("hf_token");
  if (hfToken) {
    headers.Authorization = `Bearer ${hfToken}`;
  }

  const start = await fetch(`${HF_SPACE_BASE}/gradio_api/call/couplet`, {
    method: "POST",
    headers,
    body: JSON.stringify({ data: [upper, Boolean(reroll)] }),
  });
  if (start.status === 401 || start.status === 404) {
    throw new Error("HF Space 当前仍为私有状态（公开后即可直接匿名访问，或在链接附 ?hf_token= 测试）。");
  }
  if (!start.ok) {
    throw new Error(`ZeroGPU 后端暂不可用 (${start.status})，请稍后重试。`);
  }
  const { event_id: eventId } = await start.json();

  const streamRes = await fetch(`${HF_SPACE_BASE}/gradio_api/call/couplet/${eventId}`, {
    headers: hfToken ? { Authorization: `Bearer ${hfToken}` } : {},
  });
  if (!streamRes.ok) {
    throw new Error(`等待结果失败 (${streamRes.status})`);
  }
  const sseText = await streamRes.text();
  if (sseText.includes("event: error")) {
    throw new Error("推理服务暂时繁忙，请稍候重试。");
  }
  const dataLines = sseText
    .split("\n")
    .filter((ln) => ln.startsWith("data:"))
    .map((ln) => ln.slice(5).trim())
    .filter((s) => s && s !== "null");

  if (!dataLines.length) {
    throw new Error("未收到有效返回，请稍候重试。");
  }
  const parsed = JSON.parse(dataLines[dataLines.length - 1]);
  const payload = Array.isArray(parsed) ? parsed[0] : parsed;
  if (!payload || typeof payload !== "object") {
    throw new Error("服务返回格式异常，请稍候重试。");
  }
  if (payload.error) {
    throw new Error(payload.error);
  }
  return { ...payload, via: payload.via || "ZeroGPU" };
}

async function fetchCouplet(upper, reroll = false) {
  submitBtn.disabled = true;
  rerollBtn.disabled = true;
  setStatus(reroll ? "正在另觅佳句…" : "研墨对句中…", true);

  try {
    const data = shouldUseLocalApi()
      ? await callLocalApi(upper, reroll)
      : await callHfZeroGpu(upper, reroll);

    currentUpper = data.upper;
    if (!reroll) {
      seenLowers = [data.lower];
    } else if (!seenLowers.includes(data.lower)) {
      seenLowers.push(data.lower);
    }

    upperDisplay.textContent = data.upper;
    lowerDisplay.textContent = data.lower;

    const autoMode = data.upper.length > 14 ? "horizontal" : "vertical";
    applyLayout(manualLayout || autoMode);

    renderChecks(data.checks);
    const fb = data.fallback_used ? " · 规则兜底" : "";
    metaLine.textContent = `${data.model} · ${data.latency_ms} ms · ${data.via}${fb}`;
    resultArea.classList.remove("hidden");
    setStatus("", false);
  } catch (err) {
    setStatus(err.message || "网络异常，请稍后重试。", true);
  } finally {
    submitBtn.disabled = false;
    rerollBtn.disabled = false;
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const upper = upperInput.value.trim();
  if (!upper) return;
  fetchCouplet(upper, false);
});

rerollBtn.addEventListener("click", () => {
  if (!currentUpper) return;
  fetchCouplet(currentUpper, true);
});

copyBtn.addEventListener("click", async () => {
  if (!currentUpper || !lowerDisplay.textContent) return;
  const text = `上联：${currentUpper}\n下联：${lowerDisplay.textContent}`;
  await navigator.clipboard.writeText(text);
  copyBtn.textContent = "已复制 ✓";
  setTimeout(() => {
    copyBtn.textContent = "复制";
  }, 1500);
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    const text = chip.getAttribute("data-upper") || "";
    upperInput.value = text;
    fetchCouplet(text, false);
  });
}
