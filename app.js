/* =========================================================================
   PulmoScan AI — Interactive Frontend Controller
   Connects to Flask REST API (/api/health, /api/metrics, /api/samples,
   /api/predict, /api/predict-sample, /api/reload)
   Author: Hammad Fakhar (hammadfakharkhan@gmail.com)
   ========================================================================= */

(() => {
  "use strict";

  const state = {
    modelLoaded: false,
    metrics: null,
    samples: [],
    currentFile: null,
    currentFilename: null,
    currentOriginalUrl: null,
    currentSampleFilename: null,
    currentResult: null,
    viewMode: "original",
    invert: false,
    history: [],
    batchQueue: [],
    batchRunning: false,
    batchAbort: false,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function formatPct(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return `${(Number(val) * 100).toFixed(digits)}%`;
  }

  function downloadFile(filename, content, mime = "text/plain;charset=utf-8") {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function escapeCsv(val) {
    const s = String(val ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function copyText(text, label = "Copied to clipboard") {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => showToast(label)).catch(() => fallbackCopy(text, label));
    } else {
      fallbackCopy(text, label);
    }
  }

  function fallbackCopy(text, label) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast(label);
  }

  // -----------------------------------------------------------------------
  // Theme & Tabs
  // -----------------------------------------------------------------------
  function initTheme() {
    const saved = localStorage.getItem("pulmoscan-theme") || "dark";
    document.documentElement.setAttribute("data-theme", saved);
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("pulmoscan-theme", next);
      if (state.metrics) renderPcaScreeChart(state.metrics);
      if (state.currentResult) renderDiagnosticCharts(state.currentResult);
    });
  }

  function switchTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "insights" && state.metrics) {
      renderPcaScreeChart(state.metrics);
    }
  }

  function initNavigation() {
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-nav]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab(link.dataset.nav);
      });
    });
  }

  // -----------------------------------------------------------------------
  // Backend Health, Metrics & Samples
  // -----------------------------------------------------------------------
  async function checkHealth() {
    const pill = $("backendStatus");
    const text = $("statusText");
    const banner = $("artifactBanner");
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      const data = await res.json();
      state.modelLoaded = Boolean(data.model_loaded);
      pill.classList.remove("is-ready", "is-error");
      if (data.model_loaded) {
        pill.classList.add("is-ready");
        const nEst = data.runtime?.n_estimators || 100;
        text.textContent = `API Ready · ${nEst} SVCs`;
        banner.classList.add("hidden");
      } else {
        pill.classList.add("is-error");
        text.textContent = "Artifacts Missing";
        banner.classList.remove("hidden");
        if (data.error) $("artifactBannerMsg").textContent = data.error;
      }
      return data;
    } catch (_err) {
      state.modelLoaded = false;
      pill.classList.remove("is-ready");
      pill.classList.add("is-error");
      text.textContent = "Backend Offline";
      banner.classList.remove("hidden");
      $("artifactBannerMsg").textContent = "Could not reach Flask backend. Start it with: python app.py";
      return null;
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics", { cache: "no-store" });
      const data = await res.json();
      state.metrics = data;
      renderMetrics(data);
    } catch (_err) {
      // Leave placeholders if offline
    }
  }

  async function loadSamples() {
    const host = $("sampleChips");
    try {
      const res = await fetch("/api/samples", { cache: "no-store" });
      const data = await res.json();
      state.samples = data.samples || [];
      if (!state.samples.length) {
        host.innerHTML = `<span class="muted small">None bundled</span>`;
        return;
      }
      host.innerHTML = "";
      state.samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-chip";
        btn.innerHTML = `<span class="sample-dot ${s.true_label}"></span><span>${s.display_name}</span>`;
        btn.addEventListener("click", () => runSamplePrediction(s));
        host.appendChild(btn);
      });
    } catch (_err) {
      host.innerHTML = `<span class="muted small">Unavailable</span>`;
    }
  }

  // -----------------------------------------------------------------------
  // Lightbox & File Handling
  // -----------------------------------------------------------------------
  function setActiveImage(dataUrl, filename, { file = null, sampleFilename = null } = {}) {
    state.currentOriginalUrl = dataUrl;
    state.currentFilename = filename;
    state.currentFile = file;
    state.currentSampleFilename = sampleFilename;
    state.currentResult = null;
    state.viewMode = "original";

    $("viewerFilename").textContent = filename;
    $("dropzone").classList.add("hidden");
    $("lightbox").classList.remove("hidden");
    $("clearScanBtn").classList.remove("hidden");
    $("analyzeBtn").disabled = false;
    $("resultEmpty").classList.remove("hidden");
    $("resultBody").classList.add("hidden");
    $("exportActions").classList.add("hidden");
    $("diagnosticsGrid").classList.add("hidden");

    resetFilters();
    updateViewerStage();
  }

  function clearCurrentScan() {
    state.currentFile = null;
    state.currentFilename = null;
    state.currentOriginalUrl = null;
    state.currentSampleFilename = null;
    state.currentResult = null;

    $("viewerFilename").textContent = "No scan loaded — upload PNG, JPG, JPEG or paste (Ctrl+V)";
    $("dropzone").classList.remove("hidden");
    $("lightbox").classList.add("hidden");
    $("clearScanBtn").classList.add("hidden");
    $("analyzeBtn").disabled = true;
    $("fileInput").value = "";
    $("resultEmpty").classList.remove("hidden");
    $("resultBody").classList.add("hidden");
    $("exportActions").classList.add("hidden");
    $("diagnosticsGrid").classList.add("hidden");
  }

  function handleSelectedFile(file) {
    if (!file) return;
    const valid = ["image/png", "image/jpeg", "image/jpg"].includes(file.type) || /\.(png|jpe?g)$/i.test(file.name);
    if (!valid) {
      showToast("Please upload a PNG, JPG, or JPEG X-ray image.");
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      showToast("File is larger than the 12 MB limit.");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      setActiveImage(String(reader.result), file.name, { file });
    };
    reader.readAsDataURL(file);
  }

  function applyImageFilters() {
    const b = $("brightnessRange").value;
    const c = $("contrastRange").value;
    $("brightnessVal").textContent = `${b}%`;
    $("contrastVal").textContent = `${c}%`;
    const filter = `brightness(${b}%) contrast(${c}%) invert(${state.invert ? 1 : 0})`;
    $("viewerImg").style.filter = state.viewMode === "heatmap" ? "none" : filter;
    $("splitLeftImg").style.filter = filter;
    $("splitRightImg").style.filter = filter;
    $("invertBtn").classList.toggle("btn-secondary", state.invert);
    $("invertBtn").classList.toggle("btn-ghost", !state.invert);
  }

  function resetFilters() {
    $("brightnessRange").value = "100";
    $("contrastRange").value = "100";
    state.invert = false;
    applyImageFilters();
  }

  function updateViewerStage() {
    document.querySelectorAll(".mode-pill").forEach((pill) => {
      pill.classList.toggle("is-active", pill.dataset.view === state.viewMode);
    });

    const single = $("stageSingle");
    const split = $("stageSplit");
    const img = $("viewerImg");
    const badge = $("stageBadge");
    const res = state.currentResult;

    if (state.viewMode === "split" && res?.pca_reconstruction_base64) {
      single.classList.add("hidden");
      split.classList.remove("hidden");
      $("splitLeftImg").src = res.grayscale_64_base64 || state.currentOriginalUrl;
      $("splitRightImg").src = res.pca_reconstruction_base64;
      applyImageFilters();
      return;
    }

    split.classList.add("hidden");
    single.classList.remove("hidden");
    img.classList.remove("pixelated");

    if (state.viewMode === "gray64" && res?.grayscale_64_base64) {
      img.src = res.grayscale_64_base64;
      img.classList.add("pixelated");
      badge.textContent = "64×64 Grayscale Model Input";
    } else if (state.viewMode === "pca" && res?.pca_reconstruction_base64) {
      img.src = res.pca_reconstruction_base64;
      img.classList.add("pixelated");
      badge.textContent = `PCA Reconstruction (RMSE ${res.reconstruction_rmse ?? "—"})`;
    } else if (state.viewMode === "heatmap" && res?.residual_heatmap_base64) {
      img.src = res.residual_heatmap_base64;
      img.classList.add("pixelated");
      badge.textContent = "PCA Residual Error Map";
    } else {
      img.src = state.currentOriginalUrl || "";
      badge.textContent = "Original Radiograph";
    }
    applyImageFilters();
  }

  // -----------------------------------------------------------------------
  // Prediction Execution
  // -----------------------------------------------------------------------
  async function runPrediction() {
    if (!state.currentOriginalUrl) return;
    if (state.currentSampleFilename && !state.currentFile) {
      const sample = state.samples.find((s) => s.filename === state.currentSampleFilename);
      if (sample) return runSamplePrediction(sample);
    }

    $("scanOverlay").classList.remove("hidden");
    $("analyzeBtn").disabled = true;

    try {
      let res;
      if (state.currentFile) {
        const fd = new FormData();
        fd.append("file", state.currentFile);
        res = await fetch("/api/predict", { method: "POST", body: fd });
      } else {
        res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: state.currentFilename || "scan.png",
            image_base64: state.currentOriginalUrl,
          }),
        });
      }
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Prediction failed.");
        return;
      }
      displayResult(data, state.currentOriginalUrl);
    } catch (_err) {
      showToast("Network error contacting backend API.");
    } finally {
      $("scanOverlay").classList.add("hidden");
      $("analyzeBtn").disabled = false;
    }
  }

  async function runSamplePrediction(sample) {
    setActiveImage(sample.url, sample.display_name, { sampleFilename: sample.filename });
    $("scanOverlay").classList.remove("hidden");
    $("analyzeBtn").disabled = true;
    try {
      const res = await fetch("/api/predict-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: sample.filename }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Sample inference failed.");
        return;
      }
      displayResult(data, sample.url);
    } catch (_err) {
      showToast("Could not reach backend for sample prediction.");
    } finally {
      $("scanOverlay").classList.add("hidden");
      $("analyzeBtn").disabled = false;
    }
  }

  function displayResult(data, originalUrl, addToHistory = true) {
    state.currentResult = data;
    state.currentOriginalUrl = originalUrl;

    $("resultEmpty").classList.add("hidden");
    $("resultBody").classList.remove("hidden");
    $("exportActions").classList.remove("hidden");
    $("diagnosticsGrid").classList.remove("hidden");

    const isCovid = data.prediction === "covid";
    const box = $("verdictBox");
    box.classList.toggle("is-covid", isCovid);
    box.classList.toggle("is-normal", !isCovid);

    const confPct = Math.round((data.confidence || 0) * 100);
    const circ = 2 * Math.PI * 50; // ~314.16
    const progress = $("gaugeProgress");
    progress.style.stroke = isCovid ? "var(--rose)" : "var(--emerald)";
    progress.style.strokeDashoffset = String(circ * (1 - (data.confidence || 0)));
    $("gaugePct").textContent = `${confPct}%`;

    $("verdictPill").textContent = isCovid ? "Positive Screen" : "Negative Screen";
    $("verdictTitle").textContent = data.label || (isCovid ? "COVID-19 Detected" : "Non-COVID / Normal");
    const winVotes = isCovid ? data.votes?.covid : data.votes?.non_covid;
    const totVotes = data.votes?.total || 100;
    $("verdictMeta").textContent = `${winVotes} of ${totVotes} base RBF SVC estimators agreed on this prediction.`;

    const trueChip = $("trueLabelChip");
    if (data.true_label) {
      const matched = data.true_label === data.prediction;
      trueChip.classList.remove("hidden");
      trueChip.textContent = `Ground truth: ${data.true_label === "covid" ? "COVID-19" : "Non-COVID"} (${matched ? "Correct ✓" : "Misclassified"})`;
    } else {
      trueChip.classList.add("hidden");
    }

    const pCovid = data.probabilities?.covid || 0;
    const pNormal = data.probabilities?.non_covid || 0;
    $("barCovid").style.width = `${(pCovid * 100).toFixed(1)}%`;
    $("barNormal").style.width = `${(pNormal * 100).toFixed(1)}%`;
    $("probCovidText").textContent = `${(pCovid * 100).toFixed(1)}% (${data.votes?.covid ?? 0}/${totVotes})`;
    $("probNormalText").textContent = `${(pNormal * 100).toFixed(1)}% (${data.votes?.non_covid ?? 0}/${totVotes})`;

    $("teleLatency").textContent = `${data.latency_ms ?? "—"} ms`;
    $("teleSize").textContent = data.image_info ? `${data.image_info.width}×${data.image_info.height}` : "—";
    $("teleRmse").textContent = data.reconstruction_rmse !== undefined ? `${data.reconstruction_rmse}` : "—";
    $("teleRisk").textContent = data.risk_level || "—";

    updateViewerStage();
    renderDiagnosticCharts(data);

    if (addToHistory) {
      state.history.unshift({
        id: Date.now() + Math.random(),
        url: originalUrl,
        result: data,
      });
      state.history = state.history.slice(0, 12);
      renderHistory();
    }
  }

  function renderHistory() {
    const card = $("historyCard");
    const strip = $("historyStrip");
    if (!state.history.length) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    strip.innerHTML = "";
    state.history.forEach((item) => {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "history-item";
      const isCovid = item.result.prediction === "covid";
      el.innerHTML = `
        <img src="${item.url}" alt="${item.result.filename}" />
        <div class="history-meta">
          <div class="history-name">${item.result.filename}</div>
          <div class="history-pred ${isCovid ? "covid-text" : "normal-text"}">${isCovid ? "COVID-19" : "Non-COVID"} · ${Math.round(item.result.confidence * 100)}%</div>
        </div>
      `;
      el.addEventListener("click", () => {
        setActiveImage(item.url, item.result.filename);
        displayResult(item.result, item.url, false);
      });
      strip.appendChild(el);
    });
  }

  // -----------------------------------------------------------------------
  // Custom Zero-Dependency SVG Charts
  // -----------------------------------------------------------------------
  function themeColors() {
    const light = document.documentElement.getAttribute("data-theme") === "light";
    return {
      grid: light ? "rgba(15,23,42,0.1)" : "rgba(148,163,184,0.15)",
      axis: light ? "#475569" : "#94a3b8",
      cyan: light ? "#0284c7" : "#22d3ee",
      blue: "#3b82f6",
      rose: "#f43f5e",
      emerald: "#10b981",
      slate: light ? "#64748b" : "#475569",
    };
  }

  function renderDiagnosticCharts(data) {
    renderMarginChart(data.decision_margins);
    renderPixelHistogram(data.pixel_stats);
    renderTopPcaChart(data.top_pca_components);
  }

  function renderMarginChart(dm) {
    const host = $("marginChart");
    if (!dm || !dm.available || !dm.histogram?.length) {
      host.innerHTML = `<span class="muted small">Margin telemetry unavailable</span>`;
      $("marginSummary").textContent = "—";
      return;
    }
    const c = themeColors();
    const bins = dm.histogram;
    const maxCount = Math.max(...bins.map((b) => b.count), 1);
    const W = 380, H = 170, padL = 24, padR = 12, padT = 14, padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const bw = plotW / bins.length;
    const zeroX = padL + plotW / 2;

    const bars = bins.map((b, i) => {
      const h = (b.count / maxCount) * plotH;
      const x = padL + i * bw + 1;
      const y = padT + plotH - h;
      const fill = b.mid >= 0 ? c.rose : c.emerald;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(bw - 2, 2).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${fill}" fill-opacity="0.82"><title>Margin [${b.x0}, ${b.x1}]: ${b.count} SVCs</title></rect>`;
    }).join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="${c.grid}" />
        <line x1="${zeroX}" y1="${padT}" x2="${zeroX}" y2="${padT + plotH}" stroke="${c.axis}" stroke-dasharray="3 3" />
        ${bars}
        <text x="${padL}" y="${H - 7}" font-size="10" fill="${c.emerald}" font-family="monospace">← Non-COVID</text>
        <text x="${zeroX}" y="${H - 7}" text-anchor="middle" font-size="10" fill="${c.axis}" font-family="monospace">0.0</text>
        <text x="${W - padR}" y="${H - 7}" text-anchor="end" font-size="10" fill="${c.rose}" font-family="monospace">COVID-19 →</text>
      </svg>`;
    $("marginSummary").textContent = `μ=${dm.mean.toFixed(2)}  σ=${dm.std.toFixed(2)}`;
  }

  function renderPixelHistogram(ps) {
    const host = $("pixelChart");
    if (!ps || !ps.bins?.length) {
      host.innerHTML = `<span class="muted small">Histogram unavailable</span>`;
      return;
    }
    const c = themeColors();
    const bins = ps.bins;
    const maxVal = Math.max(...bins, 1);
    const W = 380, H = 170, padL = 16, padR = 12, padT = 14, padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const bw = plotW / bins.length;

    const bars = bins.map((count, i) => {
      const h = (count / maxVal) * plotH;
      const x = padL + i * bw + 0.8;
      const y = padT + plotH - h;
      const op = (0.4 + (i / bins.length) * 0.55).toFixed(2);
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(bw - 1.6, 2).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${c.cyan}" fill-opacity="${op}"><title>Bin ${i * 8}–${i * 8 + 7}: ${count} px</title></rect>`;
    }).join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="${c.grid}" />
        ${bars}
        <text x="${padL}" y="${H - 7}" font-size="10" fill="${c.axis}" font-family="monospace">0 (Black)</text>
        <text x="${W / 2}" y="${H - 7}" text-anchor="middle" font-size="10" fill="${c.axis}" font-family="monospace">128</text>
        <text x="${W - padR}" y="${H - 7}" text-anchor="end" font-size="10" fill="${c.axis}" font-family="monospace">255 (White)</text>
      </svg>`;
    $("pixelSummary").textContent = `μ=${ps.mean}  σ=${ps.std}`;
  }

  function renderTopPcaChart(comps) {
    const host = $("pcaTopChart");
    if (!comps || !comps.length) {
      host.innerHTML = `<span class="muted small">PCA data unavailable</span>`;
      return;
    }
    const c = themeColors();
    const maxAbs = Math.max(...comps.map((x) => Math.abs(x.activation)), 1);
    const W = 380, H = 175, padL = 42, padR = 46, padT = 8, padB = 8;
    const rowH = (H - padT - padB) / comps.length;
    const midX = padL + (W - padL - padR) / 2;
    const halfW = (W - padL - padR) / 2;

    const rows = comps.map((item, i) => {
      const y = padT + i * rowH;
      const w = (Math.abs(item.activation) / maxAbs) * halfW;
      const x = item.activation >= 0 ? midX : midX - w;
      const color = item.activation >= 0 ? c.cyan : c.blue;
      return `
        <text x="${padL - 6}" y="${(y + rowH * 0.72).toFixed(1)}" text-anchor="end" font-size="9.5" fill="${c.axis}" font-family="monospace">${item.component}</text>
        <rect x="${x.toFixed(1)}" y="${(y + 2).toFixed(1)}" width="${Math.max(w, 2).toFixed(1)}" height="${Math.max(rowH - 4, 4).toFixed(1)}" rx="2" fill="${color}" fill-opacity="0.88"><title>${item.component}: ${item.activation} (${item.explained_variance_pct}% var)</title></rect>
        <text x="${W - 6}" y="${(y + rowH * 0.72).toFixed(1)}" text-anchor="end" font-size="9.5" fill="${c.axis}" font-family="monospace">${item.activation > 0 ? "+" : ""}${item.activation.toFixed(1)}</text>
      `;
    }).join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <line x1="${midX}" y1="${padT}" x2="${midX}" y2="${H - padB}" stroke="${c.grid}" />
        ${rows}
      </svg>`;
  }

  // -----------------------------------------------------------------------
  // Model Insights Tab
  // -----------------------------------------------------------------------
  function renderMetrics(data) {
    const m = data.metrics;
    const ds = data.dataset;
    const evrTotal = data.pca_explained_variance_total;

    if (m) {
      $("mAccuracy").textContent = formatPct(m.accuracy, 2);
      $("mTestSupport").textContent = `${ds?.test_count || 1259} held-out scans`;
      $("mRocAuc").textContent = Number(m.roc_auc).toFixed(4);
      $("mCovidRecall").textContent = formatPct(m.covid.recall, 1);
      $("mNormalRecall").textContent = formatPct(m.non_covid.recall, 1);
      $("mMacroF1").textContent = formatPct(m.macro_avg.f1_score, 1);

      const cm = m.confusion_matrix; // [[TP, FN], [FP, TN]]
      const [[tp, fn], [fp, tn]] = cm;
      $("cmTP").querySelector(".cm-num").textContent = tp;
      $("cmFN").querySelector(".cm-num").textContent = fn;
      $("cmFP").querySelector(".cm-num").textContent = fp;
      $("cmTN").querySelector(".cm-num").textContent = tn;

      const captions = {
        cmTP: `True Positive (${tp}): COVID-19 radiographs correctly flagged as positive (${formatPct(tp / (tp + fn), 1)} sensitivity).`,
        cmFN: `False Negative (${fn}): COVID-19 radiographs missed by the model — most critical error type in screening.`,
        cmFP: `False Positive (${fp}): Normal radiographs flagged as COVID-19 (would trigger confirmatory testing).`,
        cmTN: `True Negative (${tn}): Normal radiographs correctly cleared (${formatPct(tn / (tn + fp), 1)} specificity).`,
      };
      Object.entries(captions).forEach(([id, msg]) => {
        $(id).onclick = () => { $("cmCaption").textContent = msg; };
      });

      $("reportTableBody").innerHTML = `
        <tr>
          <td><span class="pill pill-covid">COVID-19</span></td>
          <td class="mono">${formatPct(m.covid.precision, 2)}</td>
          <td class="mono">${formatPct(m.covid.recall, 2)}</td>
          <td class="mono">${formatPct(m.covid.f1_score, 2)}</td>
          <td class="mono">${m.covid.support}</td>
        </tr>
        <tr>
          <td><span class="pill pill-normal">Non-COVID</span></td>
          <td class="mono">${formatPct(m.non_covid.precision, 2)}</td>
          <td class="mono">${formatPct(m.non_covid.recall, 2)}</td>
          <td class="mono">${formatPct(m.non_covid.f1_score, 2)}</td>
          <td class="mono">${m.non_covid.support}</td>
        </tr>
        <tr>
          <td><strong>Macro Avg</strong></td>
          <td class="mono">${formatPct(m.macro_avg.precision, 2)}</td>
          <td class="mono">${formatPct(m.macro_avg.recall, 2)}</td>
          <td class="mono">${formatPct(m.macro_avg.f1_score, 2)}</td>
          <td class="mono">${ds?.test_count ?? 1259}</td>
        </tr>
        <tr>
          <td><strong>Weighted Avg</strong></td>
          <td class="mono">${formatPct(m.weighted_avg.precision, 2)}</td>
          <td class="mono">${formatPct(m.weighted_avg.recall, 2)}</td>
          <td class="mono">${formatPct(m.weighted_avg.f1_score, 2)}</td>
          <td class="mono">${ds?.test_count ?? 1259}</td>
        </tr>
      `;
    }

    if (evrTotal !== undefined && evrTotal !== null) {
      $("mPcaVar").textContent = formatPct(evrTotal, 1);
    }

    if (ds) {
      $("datasetSplitBar").innerHTML = `
        <span><strong>Total:</strong> <span class="mono">${ds.total_images.toLocaleString()}</span> images</span>
        <span><strong>COVID-19:</strong> <span class="mono covid-text">${ds.covid_count.toLocaleString()}</span></span>
        <span><strong>Non-COVID:</strong> <span class="mono normal-text">${ds.non_covid_count.toLocaleString()}</span></span>
        <span><strong>Train / Test:</strong> <span class="mono">${ds.train_count.toLocaleString()} / ${ds.test_count.toLocaleString()}</span></span>
      `;
    }

    renderPcaScreeChart(data);
  }

  function renderPcaScreeChart(data) {
    const host = $("pcaScreeChart");
    const evr = data.pca_explained_variance_ratio;
    if (!evr || !evr.length) {
      host.innerHTML = `<span class="muted small">Load pca.pkl to render the live explained variance curve.</span>`;
      return;
    }
    const c = themeColors();
    const cum = [];
    let acc = 0;
    evr.forEach((v) => { acc += v; cum.push(acc); });
    $("pcaCurveSummary").textContent = `PC1=${(evr[0] * 100).toFixed(1)}% · Top 20=${(cum[Math.min(19, cum.length - 1)] * 100).toFixed(1)}% · All ${evr.length}=${(acc * 100).toFixed(2)}%`;

    const W = 900, H = 220, padL = 48, padR = 20, padT = 18, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const stepX = plotW / evr.length;
    const maxSingle = Math.max(...evr, 0.01);

    const bars = evr.map((v, i) => {
      const h = (v / maxSingle) * plotH * 0.72;
      const x = padL + i * stepX + 1;
      const y = padT + plotH - h;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(stepX - 2, 2).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="${c.blue}" fill-opacity="0.45"><title>PC${i + 1}: ${(v * 100).toFixed(2)}% (Cum ${(cum[i] * 100).toFixed(2)}%)</title></rect>`;
    }).join("");

    const pts = cum.map((v, i) => {
      const x = padL + (i + 0.5) * stepX;
      const y = padT + plotH - v * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

    const areaPts = `${padL},${padT + plotH} ${pts} ${padL + plotW},${padT + plotH}`;

    const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((t) => {
      const y = padT + plotH - t * plotH;
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${c.grid}" />
              <text x="${padL - 8}" y="${y + 3}" text-anchor="end" font-size="10" fill="${c.axis}" font-family="monospace">${Math.round(t * 100)}%</text>`;
    }).join("");

    const xTicks = [1, 20, 40, 60, 80, 100].filter((n) => n <= evr.length).map((n) => {
      const x = padL + (n - 0.5) * stepX;
      return `<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="10" fill="${c.axis}" font-family="monospace">PC${n}</text>`;
    }).join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${yTicks}
        ${bars}
        <polygon points="${areaPts}" fill="${c.cyan}" fill-opacity="0.09" />
        <polyline points="${pts}" fill="none" stroke="${c.cyan}" stroke-width="2.4" stroke-linejoin="round" />
        ${xTicks}
      </svg>`;
  }

  // -----------------------------------------------------------------------
  // Batch Screening Tab
  // -----------------------------------------------------------------------
  function updateBatchStats() {
    const q = state.batchQueue;
    const done = q.filter((x) => x.status === "done" && x.result);
    const covids = done.filter((x) => x.result.prediction === "covid").length;
    const normals = done.length - covids;
    const avgConf = done.length ? done.reduce((s, x) => s + (x.result.confidence || 0), 0) / done.length : null;

    $("bStatTotal").textContent = String(q.length);
    $("bStatCovid").textContent = String(covids);
    $("bStatNormal").textContent = String(normals);
    $("bStatConf").textContent = avgConf !== null ? formatPct(avgConf, 1) : "—";
    $("batchRunBtn").disabled = !q.some((x) => x.status === "pending") || state.batchRunning;
    $("batchExportBtn").disabled = !done.length;
  }

  function renderBatchTable() {
    const tbody = $("batchTableBody");
    if (!state.batchQueue.length) {
      tbody.innerHTML = `<tr class="empty-row"><td colspan="9">No radiographs queued yet. Click <strong>Add X-Rays</strong> to load multiple files at once.</td></tr>`;
      updateBatchStats();
      return;
    }
    tbody.innerHTML = "";
    state.batchQueue.forEach((item, idx) => {
      const tr = document.createElement("tr");
      const r = item.result;
      const statusBadge = item.status === "done"
        ? `<span class="pill pill-normal">Done</span>`
        : item.status === "running"
          ? `<span class="pill pill-pending">Running…</span>`
          : item.status === "error"
            ? `<span class="pill pill-error">Error</span>`
            : `<span class="pill pill-pending">Queued</span>`;

      const predCell = r
        ? `<span class="pill ${r.prediction === "covid" ? "pill-covid" : "pill-normal"}">${r.prediction === "covid" ? "COVID-19" : "Non-COVID"}</span>`
        : "—";

      tr.innerHTML = `
        <td class="mono">${idx + 1}</td>
        <td><img class="batch-thumb" src="${item.url}" alt="${item.file.name}" /></td>
        <td>${item.file.name}</td>
        <td>${statusBadge}</td>
        <td>${predCell}</td>
        <td class="mono">${r ? formatPct(r.confidence, 1) : "—"}</td>
        <td class="mono">${r ? `${r.votes?.covid ?? 0} / ${r.votes?.non_covid ?? 0}` : "—"}</td>
        <td class="mono">${r ? `${r.latency_ms} ms` : "—"}</td>
        <td>${r ? `<button class="btn btn-sm btn-ghost" type="button">Inspect</button>` : "—"}</td>
      `;
      if (r) {
        tr.querySelector("button").addEventListener("click", () => {
          switchTab("analyze");
          setActiveImage(item.url, item.file.name, { file: item.file });
          displayResult(r, item.url, true);
        });
      }
      tbody.appendChild(tr);
    });
    updateBatchStats();
  }

  function addBatchFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => /\.(png|jpe?g)$/i.test(f.name));
    if (!files.length) {
      showToast("No valid PNG/JPG/JPEG files selected.");
      return;
    }
    files.forEach((file) => {
      const url = URL.createObjectURL(file);
      state.batchQueue.push({
        id: Date.now() + Math.random(),
        file,
        url,
        status: "pending",
        result: null,
      });
    });
    renderBatchTable();
  }

  async function runBatchQueue() {
    if (state.batchRunning) return;
    state.batchRunning = true;
    state.batchAbort = false;
    $("batchStopBtn").classList.remove("hidden");
    $("batchProgressWrap").classList.remove("hidden");

    const targets = state.batchQueue.filter((x) => x.status === "pending");
    let finished = 0;

    for (const item of targets) {
      if (state.batchAbort) break;
      item.status = "running";
      renderBatchTable();
      try {
        const fd = new FormData();
        fd.append("file", item.file);
        const res = await fetch("/api/predict", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Inference failed");
        item.result = data;
        item.status = "done";
      } catch (_err) {
        item.status = "error";
      }
      finished += 1;
      $("batchProgressFill").style.width = `${(finished / targets.length) * 100}%`;
      $("batchProgressText").textContent = `${finished} / ${targets.length}`;
      renderBatchTable();
    }

    state.batchRunning = false;
    $("batchStopBtn").classList.add("hidden");
    updateBatchStats();
    showToast(state.batchAbort ? "Batch queue stopped." : `Batch complete (${finished} scans).`);
  }

  function exportBatchCsv() {
    const done = state.batchQueue.filter((x) => x.status === "done" && x.result);
    if (!done.length) return;
    const header = ["filename", "prediction", "confidence", "covid_votes", "non_covid_votes", "risk_level", "latency_ms", "rmse"];
    const rows = done.map(({ file, result: r }) => [
      escapeCsv(file.name),
      escapeCsv(r.prediction),
      r.confidence,
      r.votes?.covid ?? "",
      r.votes?.non_covid ?? "",
      escapeCsv(r.risk_level),
      r.latency_ms,
      r.reconstruction_rmse,
    ].join(","));
    downloadFile("pulmoscan_batch_report.csv", [header.join(","), ...rows].join("\n"), "text/csv;charset=utf-8");
    showToast("Exported batch CSV report.");
  }

  // -----------------------------------------------------------------------
  // Event Wiring
  // -----------------------------------------------------------------------
  function bindEvents() {
    const dropzone = $("dropzone");
    const fileInput = $("fileInput");

    dropzone.addEventListener("click", () => fileInput.click());
    $("browseBtn").addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) handleSelectedFile(f);
    });

    // Clipboard paste anywhere on Analyze tab
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          handleSelectedFile(item.getAsFile());
          switchTab("analyze");
          break;
        }
      }
    });

    $("clearScanBtn").addEventListener("click", clearCurrentScan);
    $("analyzeBtn").addEventListener("click", runPrediction);

    document.querySelectorAll(".mode-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.viewMode = pill.dataset.view;
        updateViewerStage();
      });
    });

    $("brightnessRange").addEventListener("input", applyImageFilters);
    $("contrastRange").addEventListener("input", applyImageFilters);
    $("invertBtn").addEventListener("click", () => {
      state.invert = !state.invert;
      applyImageFilters();
    });
    $("resetFiltersBtn").addEventListener("click", resetFilters);

    $("exportJsonBtn").addEventListener("click", () => {
      if (!state.currentResult) return;
      const clean = { ...state.currentResult };
      delete clean.grayscale_64_base64;
      delete clean.pca_reconstruction_base64;
      delete clean.residual_heatmap_base64;
      downloadFile(`${(state.currentResult.filename || "scan").replace(/\W+/g, "_")}_report.json`, JSON.stringify(clean, null, 2), "application/json");
    });
    $("exportCsvBtn").addEventListener("click", () => {
      const r = state.currentResult;
      if (!r) return;
      const csv = [
        "filename,prediction,confidence,covid_votes,non_covid_votes,risk_level,latency_ms,pca_rmse",
        [escapeCsv(r.filename), r.prediction, r.confidence, r.votes?.covid ?? "", r.votes?.non_covid ?? "", r.risk_level, r.latency_ms, r.reconstruction_rmse].join(","),
      ].join("\n");
      downloadFile(`${(r.filename || "scan").replace(/\W+/g, "_")}_report.csv`, csv, "text/csv;charset=utf-8");
    });

    $("clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      renderHistory();
    });

    // Reload model button
    $("reloadModelBtn").addEventListener("click", async () => {
      try {
        await fetch("/api/reload", { method: "POST" });
        const h = await checkHealth();
        await loadMetrics();
        showToast(h?.model_loaded ? "Model reloaded successfully." : "Model artifacts still missing.");
      } catch (_err) {
        showToast("Backend unreachable.");
      }
    });

    // Batch tab events
    $("batchAddBtn").addEventListener("click", () => $("batchFileInput").click());
    $("batchFileInput").addEventListener("change", (e) => {
      addBatchFiles(e.target.files);
      e.target.value = "";
    });
    $("batchRunBtn").addEventListener("click", runBatchQueue);
    $("batchStopBtn").addEventListener("click", () => { state.batchAbort = true; });
    $("batchExportBtn").addEventListener("click", exportBatchCsv);
    $("batchClearBtn").addEventListener("click", () => {
      state.batchQueue.forEach((x) => URL.revokeObjectURL(x.url));
      state.batchQueue = [];
      $("batchProgressWrap").classList.add("hidden");
      $("batchProgressFill").style.width = "0%";
      renderBatchTable();
    });

    // Pipeline tab health tester & copy buttons
    $("testHealthBtn").addEventListener("click", async () => {
      const box = $("healthOutput");
      box.classList.remove("hidden");
      box.textContent = "GET /api/health …";
      const data = await checkHealth();
      box.textContent = JSON.stringify(data || { error: "Unreachable" }, null, 2);
    });

    document.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => copyText(btn.dataset.copy, "Command copied!"));
    });

    $("copyEmailBtn").addEventListener("click", (e) => {
      e.preventDefault();
      copyText($("copyEmailBtn").dataset.email, "Email copied: hammadfakharkhan@gmail.com");
    });
  }

  // -----------------------------------------------------------------------
  // Boot
  // -----------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNavigation();
    bindEvents();
    checkHealth();
    loadMetrics();
    loadSamples();
  });
})();
