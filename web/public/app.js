const form = document.getElementById("couplet-form");
const upperInput = document.getElementById("upper-input");
const submitBtn = document.getElementById("submit-btn");
const rerollBtn = document.getElementById("reroll-btn");
const copyBtn = document.getElementById("copy-btn");
const statusMsg = document.getElementById("status-msg");
const resultArea = document.getElementById("result-area");
const upperDisplay = document.getElementById("upper-display");
const lowerDisplay = document.getElementById("lower-display");
const checksBar = document.getElementById("checks-bar");
const metaLine = document.getElementById("meta-line");

let currentUpper = "";
let seenLowers = [];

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

async function fetchCouplet(upper, reroll = false, attempt = 0) {
  submitBtn.disabled = true;
  rerollBtn.disabled = true;
  setStatus(reroll ? "正在另觅佳句…" : "正在对下联…", true);

  try {
    const res = await fetch("/api/couplet", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upper,
        reroll,
        avoid: reroll ? seenLowers : [],
      }),
    });
    const cacheStatus = res.headers.get("X-Cache") || "MISS";
    let data = {};
    try {
      data = await res.json();
    } catch {
      if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < 4) {
        setStatus(`免费推理容器正在唤醒（约 10–25 秒），请稍候自动重试…（第 ${attempt + 1}/4 次）`, true);
        await new Promise((r) => setTimeout(r, 5000));
        return fetchCouplet(upper, reroll, attempt + 1);
      }
      setStatus(`服务响应异常 (${res.status})`, true);
      return;
    }

    if (res.status === 503 && data.error === "waking_up" && attempt < 4) {
      setStatus(`${data.message}（第 ${attempt + 1}/4 次重试）`, true);
      await new Promise((r) => setTimeout(r, 5000));
      return fetchCouplet(upper, reroll, attempt + 1);
    }

    if (!res.ok) {
      setStatus(data.message || data.detail || `请求失败 (${res.status})`, true);
      return;
    }

    currentUpper = data.upper;
    if (!reroll) {
      seenLowers = [data.lower];
    } else if (!seenLowers.includes(data.lower)) {
      seenLowers.push(data.lower);
    }

    upperDisplay.textContent = data.upper;
    lowerDisplay.textContent = data.lower;
    renderChecks(data.checks);
    metaLine.textContent = `${data.model} · ${data.latency_ms} ms · Edge Cache ${cacheStatus}`;
    resultArea.classList.remove("hidden");
    setStatus("", false);
  } catch (err) {
    setStatus(`网络请求异常：${err.message}`, true);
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
    copyBtn.textContent = "复制对联";
  }, 1500);
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => {
    const text = chip.getAttribute("data-upper") || "";
    upperInput.value = text;
    fetchCouplet(text, false);
  });
}
