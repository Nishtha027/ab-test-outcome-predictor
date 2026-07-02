/* ============================================================
   A/B Test Outcome Predictor — client-side Bayesian engine
   Same methodology as src/bayesian_model.py, ported to JS so the
   whole tool runs in-browser with no backend:
     1. Beta(1,1) flat prior per variant
     2. Closed-form posterior: Beta(1+conversions, 1+non-conversions)
     3. Monte Carlo sampling from each posterior (Gamma-ratio method)
     4. P(B beats A) = fraction of paired draws where B > A
   ============================================================ */

const N_SAMPLES = 20000;

/* ---- Seedable PRNG (mulberry32) — deterministic, no external deps ---- */
function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---- Standard normal sample via Box-Muller ---- */
function sampleGaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/* ---- Gamma(shape, 1) sample via Marsaglia-Tsang, with boost for shape < 1 ----
   This is the standard method: for shape >= 1, use the rejection sampler
   directly; for shape < 1, sample Gamma(shape+1) and rescale by U^(1/shape). */
function sampleGamma(shape, rng) {
  if (shape < 1) {
    const u = rng();
    return sampleGamma(1 + shape, rng) * Math.pow(u, 1 / shape);
  }
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  while (true) {
    let x, v;
    do {
      x = sampleGaussian(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/* ---- Beta(a, b) sample = Gamma(a) / (Gamma(a) + Gamma(b)) ---- */
function sampleBeta(a, b, rng) {
  const x = sampleGamma(a, rng);
  const y = sampleGamma(b, rng);
  return x / (x + y);
}

function posteriorParams(nVisitors, nConversions, priorAlpha = 1, priorBeta = 1) {
  return {
    alpha: priorAlpha + nConversions,
    beta: priorBeta + (nVisitors - nConversions),
  };
}

function drawSamples(alpha, beta, n, rng) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = sampleBeta(alpha, beta, rng);
  return out;
}

function quantile(sortedArr, q) {
  const pos = (sortedArr.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedArr[lo];
  const frac = pos - lo;
  return sortedArr[lo] * (1 - frac) + sortedArr[hi] * frac;
}

/**
 * Full Bayesian analysis for one A/B comparison.
 * Returns everything the UI needs: P(B beats A), credible intervals,
 * and raw samples for plotting the posterior curves.
 */
function analyzeExperiment(visitorsA, conversionsA, visitorsB, conversionsB, seed = 42) {
  const rng = mulberry32(seed);

  const postA = posteriorParams(visitorsA, conversionsA);
  const postB = posteriorParams(visitorsB, conversionsB);

  const samplesA = drawSamples(postA.alpha, postA.beta, N_SAMPLES, rng);
  const samplesB = drawSamples(postB.alpha, postB.beta, N_SAMPLES, rng);

  let bWins = 0;
  for (let i = 0; i < N_SAMPLES; i++) {
    if (samplesB[i] > samplesA[i]) bWins++;
  }
  const probBBeatsA = bWins / N_SAMPLES;

  const sortedA = Float64Array.from(samplesA).sort();
  const sortedB = Float64Array.from(samplesB).sort();

  const ciA = [quantile(sortedA, 0.025), quantile(sortedA, 0.975)];
  const ciB = [quantile(sortedB, 0.025), quantile(sortedB, 0.975)];

  return { probBBeatsA, ciA, ciB, samplesA, samplesB };
}

/* Expose for script.js (both run in the same page — no bundler needed) */
window.ABEngine = { analyzeExperiment, mulberry32 };
