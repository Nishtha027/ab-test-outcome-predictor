/* ============================================================
   UI wiring for the A/B Test Outcome Predictor console.
   Reads inputs -> calls ABEngine.analyzeExperiment -> paints the
   readout number, verdict, posterior curves, and credible-interval gauges.
   ============================================================ */

(function () {
  const els = {
    visitorsA: document.getElementById('visitorsA'),
    conversionsA: document.getElementById('conversionsA'),
    visitorsB: document.getElementById('visitorsB'),
    conversionsB: document.getElementById('conversionsB'),
    rateA: document.getElementById('rateA'),
    rateB: document.getElementById('rateB'),
    readoutNumber: document.getElementById('readoutNumber'),
    verdictDot: document.getElementById('verdictDot'),
    verdictText: document.getElementById('verdictText'),
    canvas: document.getElementById('curveCanvas'),
    gaugeFillA: document.getElementById('gaugeFillA'),
    gaugePointA: document.getElementById('gaugePointA'),
    gaugeValueA: document.getElementById('gaugeValueA'),
    gaugeFillB: document.getElementById('gaugeFillB'),
    gaugePointB: document.getElementById('gaugePointB'),
    gaugeValueB: document.getElementById('gaugeValueB'),
  };

  const ctx = els.canvas.getContext('2d');
  const cssVar = (name) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function readInputs() {
    const visitorsA = Math.max(1, parseInt(els.visitorsA.value, 10) || 1);
    let conversionsA = Math.max(0, parseInt(els.conversionsA.value, 10) || 0);
    const visitorsB = Math.max(1, parseInt(els.visitorsB.value, 10) || 1);
    let conversionsB = Math.max(0, parseInt(els.conversionsB.value, 10) || 0);

    conversionsA = Math.min(conversionsA, visitorsA);
    conversionsB = Math.min(conversionsB, visitorsB);

    return { visitorsA, conversionsA, visitorsB, conversionsB };
  }

  /* Build a smoothed density curve from raw MC samples for plotting */
  function buildDensity(samples, nBins, xMin, xMax) {
    const counts = new Float64Array(nBins);
    const width = (xMax - xMin) / nBins;
    for (let i = 0; i < samples.length; i++) {
      const idx = Math.min(nBins - 1, Math.max(0, Math.floor((samples[i] - xMin) / width)));
      counts[idx]++;
    }
    // light 3-point smoothing pass
    const smoothed = new Float64Array(nBins);
    for (let i = 0; i < nBins; i++) {
      const prev = counts[Math.max(0, i - 1)];
      const next = counts[Math.min(nBins - 1, i + 1)];
      smoothed[i] = (prev + counts[i] * 2 + next) / 4;
    }
    const max = Math.max(...smoothed, 1);
    return { values: smoothed, max, xMin, xMax, width };
  }

  function arrayMin(a, b) {
    let m = Infinity;
    for (let i = 0; i < a.length; i++) if (a[i] < m) m = a[i];
    for (let i = 0; i < b.length; i++) if (b[i] < m) m = b[i];
    return m;
  }

  function arrayMax(a, b) {
    let m = -Infinity;
    for (let i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
    for (let i = 0; i < b.length; i++) if (b[i] > m) m = b[i];
    return m;
  }

  function drawCurves(samplesA, samplesB) {
    const w = els.canvas.width, h = els.canvas.height;
    ctx.clearRect(0, 0, w, h);

    const allMin = arrayMin(samplesA, samplesB);
    const allMax = arrayMax(samplesA, samplesB);
    const pad = (allMax - allMin) * 0.15 || 0.02;
    const xMin = Math.max(0, allMin - pad);
    const xMax = Math.min(1, allMax + pad);

    const nBins = 80;
    const densA = buildDensity(samplesA, nBins, xMin, xMax);
    const densB = buildDensity(samplesB, nBins, xMin, xMax);
    const jointMax = Math.max(densA.max, densB.max);

    const baseline = h - 28;
    const top = 14;

    const colorA = cssVar('--a-color') || '#4fa8e0';
    const colorB = cssVar('--b-color') || '#f0a54a';

    function pathFor(dens) {
      ctx.beginPath();
      for (let i = 0; i < nBins; i++) {
        const x = (i / (nBins - 1)) * w;
        const y = baseline - (dens.values[i] / jointMax) * (baseline - top);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.lineTo(w, baseline);
      ctx.lineTo(0, baseline);
      ctx.closePath();
    }

    ctx.globalAlpha = 0.22;
    ctx.fillStyle = colorA;
    pathFor(densA);
    ctx.fill();

    ctx.fillStyle = colorB;
    pathFor(densB);
    ctx.fill();
    ctx.globalAlpha = 1;

    function strokeFor(dens, color) {
      ctx.beginPath();
      for (let i = 0; i < nBins; i++) {
        const x = (i / (nBins - 1)) * w;
        const y = baseline - (dens.values[i] / jointMax) * (baseline - top);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    strokeFor(densA, colorA);
    strokeFor(densB, colorB);

    // baseline + axis labels
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, baseline);
    ctx.lineTo(w, baseline);
    ctx.stroke();

    ctx.fillStyle = 'rgba(255,255,255,0.35)';
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText((xMin * 100).toFixed(1) + '%', 2, h - 10);
    ctx.textAlign = 'right';
    ctx.fillText((xMax * 100).toFixed(1) + '%', w - 2, h - 10);
    ctx.textAlign = 'center';
    ctx.fillText('true conversion rate (posterior belief)', w / 2, h - 10);
  }

  function updateGauge(fillEl, pointEl, valueEl, ci, minX, maxX) {
    const toPct = (v) => ((v - minX) / (maxX - minX)) * 100;
    const lo = toPct(ci[0]);
    const hi = toPct(ci[1]);
    fillEl.style.left = lo + '%';
    fillEl.style.width = Math.max(0.5, hi - lo) + '%';
    const mid = (ci[0] + ci[1]) / 2;
    pointEl.style.left = toPct(mid) + '%';
    valueEl.textContent = `${(ci[0] * 100).toFixed(2)}% – ${(ci[1] * 100).toFixed(2)}%`;
  }

  function render() {
    const { visitorsA, conversionsA, visitorsB, conversionsB } = readInputs();

    els.rateA.textContent = ((conversionsA / visitorsA) * 100).toFixed(2) + '%';
    els.rateB.textContent = ((conversionsB / visitorsB) * 100).toFixed(2) + '%';

    const result = window.ABEngine.analyzeExperiment(
      visitorsA, conversionsA, visitorsB, conversionsB, 42
    );

    const pct = result.probBBeatsA * 100;
    els.readoutNumber.innerHTML = `${pct.toFixed(1)}<span class="pct">%</span>`;

    if (result.probBBeatsA >= 0.95) {
      els.verdictDot.className = 'verdict-dot good';
      els.verdictText.textContent =
        'Strong evidence B wins. Safe to call it and stop the test.';
    } else if (result.probBBeatsA <= 0.05) {
      els.verdictDot.className = 'verdict-dot bad';
      els.verdictText.textContent =
        'Strong evidence A wins (B underperforms). Safe to call it and stop.';
    } else {
      els.verdictDot.className = 'verdict-dot';
      els.verdictText.textContent = 'Not confident enough yet — keep collecting data.';
    }

    drawCurves(result.samplesA, result.samplesB);

    const gaugeMin = Math.min(result.ciA[0], result.ciB[0]) * 0.9;
    const gaugeMax = Math.max(result.ciA[1], result.ciB[1]) * 1.1;
    updateGauge(els.gaugeFillA, els.gaugePointA, els.gaugeValueA, result.ciA, gaugeMin, gaugeMax);
    updateGauge(els.gaugeFillB, els.gaugePointB, els.gaugeValueB, result.ciB, gaugeMin, gaugeMax);
  }

  /* Debounce so rapid typing doesn't trigger a Monte Carlo run every keystroke */
  let debounceTimer = null;
  function scheduleRender() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(render, 120);
  }

  [els.visitorsA, els.conversionsA, els.visitorsB, els.conversionsB].forEach((el) => {
    el.addEventListener('input', scheduleRender);
  });

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      els.visitorsA.value = btn.dataset.aV;
      els.conversionsA.value = btn.dataset.aC;
      els.visitorsB.value = btn.dataset.bV;
      els.conversionsB.value = btn.dataset.bC;
      render();
    });
  });

  window.addEventListener('resize', () => {
    // canvas is drawn at fixed internal resolution and scaled by CSS,
    // but re-render keeps curve proportions crisp after major resizes
    scheduleRender();
  });

  render();
})();
