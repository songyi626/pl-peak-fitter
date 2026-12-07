/*
 * 量子點光譜擬合核心 (純 JavaScript 版)
 * 數學模型、初始值與邊界設定與桌面版 desktop/spectral_fitter.py 相同；
 * 非線性最小平方法為 SciPy least_squares (Trust Region Reflective) 的逐行移植，
 * 等同 scipy.optimize.curve_fit(..., bounds=...) 的預設行為。結果已與 SciPy 交叉驗證 (見 tests/)。
 * 可在瀏覽器 (window.FitCore) 與 Node.js (require) 中使用。
 */
(function (root) {
  "use strict";

  const LN2 = Math.log(2);
  const G_FACTOR = 2 * Math.sqrt(2 * LN2);

  // ==========================================
  // 1. 數學模型
  // ==========================================
  function pvAt(x, a, c, w, f) {
    const wg = w / G_FACTOR, wl = w / 2;
    f = f < 0 ? 0 : f > 1 ? 1 : f;
    const d = x - c;
    return (1 - f) * a * Math.exp(-(d * d) / (2 * wg * wg)) + f * a / (1 + (d / wl) * (d / wl));
  }
  function pseudoVoigt(xs, a, c, w, f) { return xs.map(x => pvAt(x, a, c, w, f)); }

  // 參數排列: [a1,c1,w1,f1, a2,be,w2,f2, a3,c3,w3,f3, bg]
  function peakCenters(p, unit) {
    const op = unit === "nm" ? 1 : -1, n = (p.length - 1) / 4, cs = [];
    for (let i = 0; i < n; i++) cs.push(i === 1 ? p[1] + op * p[5] : p[i * 4 + 1]);
    return cs;
  }
  function modelAt(x, p, unit) {
    const n = (p.length - 1) / 4, cs = peakCenters(p, unit);
    let s = p[p.length - 1];
    for (let i = 0; i < n; i++) s += pvAt(x, p[i * 4], cs[i], p[i * 4 + 2], p[i * 4 + 3]);
    return s;
  }

  function calcArea(a, w, f) {
    const wg = w / G_FACTOR, wl = w / 2;
    return a * (1 - f) * wg * Math.sqrt(2 * Math.PI) + a * f * wl * Math.PI;
  }
  function extractParams(p, unit) {
    const n = (p.length - 1) / 4, cs = peakCenters(p, unit), peaks = [];
    for (let i = 0; i < n; i++) {
      const a = p[i * 4], w = p[i * 4 + 2], f = p[i * 4 + 3];
      peaks.push({a, c: cs[i], w, f, area: calcArea(a, w, f)});
    }
    return {peaks, bg: p[p.length - 1]};
  }
  function rSquared(y, yp) {
    const m = y.reduce((s, v) => s + v, 0) / y.length;
    let res = 0, tot = 0;
    for (let i = 0; i < y.length; i++) { res += (y[i] - yp[i]) ** 2; tot += (y[i] - m) ** 2; }
    return tot === 0 ? 0 : 1 - res / tot;
  }

  // ==========================================
  // 2. 讀檔與前處理
  // ==========================================
  function parseSpectrum(text) {
    const xs = [], ys = [];
    for (const line of text.split(/\r?\n/)) {
      const t = line.trim();
      if (!t || t.startsWith("#")) continue;
      const parts = t.split(/[\s,;]+/).filter(Boolean);
      if (parts.length < 2) continue;
      const a = Number(parts[0]), b = Number(parts[1]);
      if (!Number.isFinite(a) || !Number.isFinite(b)) continue; // 略過標題列
      xs.push(a); ys.push(b);
    }
    if (xs.length < 5) throw new Error("檔案中找不到足夠的數據 (需要兩欄：波長 nm、強度)");
    return {raw_x: xs, raw_y: ys};
  }
  function convertAndSort(rawX, rawY, unit) {
    const xv = unit === "eV" ? rawX.map(v => 1240 / v) : rawX.slice();
    const idx = xv.map((_, i) => i).sort((i, j) => xv[i] - xv[j]);
    return {x: idx.map(i => xv[i]), y: idx.map(i => rawY[i])};
  }
  function interp(xq, xp, fp) { // 同 np.interp (xp 遞增，超出範圍取端點)
    const n = xp.length;
    return xq.map(x => {
      if (x <= xp[0]) return fp[0];
      if (x >= xp[n - 1]) return fp[n - 1];
      let lo = 0, hi = n - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
      return fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / (xp[hi] - xp[lo]);
    });
  }
  function preprocess({raw_x, raw_y, unit, bg}) {
    const {x, y} = convertAndSort(raw_x, raw_y, unit);
    const original = y.slice();
    let out = y;
    bg = bg || {mode: "none"};
    if (bg.mode === "min") { const m = Math.min(...y); out = y.map(v => v - m); }
    else if (bg.mode === "manual") { const v0 = +bg.value; out = y.map(v => v - v0); }
    else if (bg.mode === "file" && bg.bg_x) {
      const b = convertAndSort(bg.bg_x, bg.bg_y, unit);
      const bi = interp(x, b.x, b.y);
      out = original.map((v, i) => v - bi[i]);
    }
    return {x, y: out, original};
  }

  // ==========================================
  // 3. 初始值與邊界 (同桌面版 _build_bounds_and_guess)
  // ==========================================
  function percentile(arr, q) { // numpy 預設 linear
    const s = arr.slice().sort((a, b) => a - b), pos = (s.length - 1) * q / 100;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function profileFraction(p) {
    if (p === "gaussian") return [0.0, 0.0, 1e-5];
    if (p === "lorentzian") return [1.0, 1.0 - 1e-5, 1.0];
    return [0.5, 0.0, 1.0];
  }
  function buildBoundsAndGuess(y, P) {
    const num = +P.num_peaks, unit = P.unit, scale = unit === "eV" ? 1000 : 1;
    const wMin = Math.min(P.w_min, P.w_max), wMax = Math.max(P.w_min, P.w_max);
    let cur = Math.max(...y) - Math.min(...y);
    if (cur <= 0) cur = 1;
    const bgBase = percentile(y, 10), span = unit === "eV" ? 0.15 : 30;
    const f1 = profileFraction(P.ex_profile);
    const exC = +P.ex_c, exW = +P.ex_w;
    const g = [cur * 0.7, exC, exW, f1[0]];
    const lb = [cur * 0.01, exC - span, wMin, f1[1]];
    const ub = [cur * 3.0, exC + span, wMax, f1[2]];
    if (P.fix_ex) { lb[1] = exC - 1e-5; ub[1] = exC + 1e-5; }
    if (P.fix_ex_w) { lb[2] = exW - 1e-5; ub[2] = exW + 1e-5; }
    if (num >= 2) {
      const bxC = +P.bx_c, bxW = +P.bx_w, f2 = profileFraction(P.bx_profile);
      const beMin = Math.min(P.be_min, P.be_max) / scale, beMax = Math.max(P.be_min, P.be_max) / scale;
      let be = unit === "eV" ? exC - bxC : bxC - exC;
      if (be < beMin || be > beMax) be = (beMin + beMax) / 2;
      g.push(cur * 0.2, be, bxW, f2[0]);
      lb.push(cur * 0.005, beMin, wMin, f2[1]);
      ub.push(cur * 2.0, beMax, wMax, f2[2]);
      if (P.fix_bx) { lb[5] = be - 1e-5; ub[5] = be + 1e-5; }
      if (P.fix_bx_w) { lb[6] = bxW - 1e-5; ub[6] = bxW + 1e-5; }
    }
    if (num === 3) {
      const c3 = +P.p3_c, w3 = +P.p3_w, f3 = profileFraction(P.p3_profile);
      g.push(cur * 0.1, c3, w3, f3[0]);
      lb.push(cur * 0.001, c3 - span, wMin, f3[1]);
      ub.push(cur * 2.0, c3 + span, wMax, f3[2]);
      if (P.fix_p3) { lb[9] = c3 - 1e-5; ub[9] = c3 + 1e-5; }
      if (P.fix_p3_w) { lb[10] = w3 - 1e-5; ub[10] = w3 + 1e-5; }
    }
    g.push(bgBase); lb.push(bgBase - cur * 0.2); ub.push(bgBase + cur * 0.2);
    for (let i = 0; i < g.length; i++) {
      if (!(lb[i] < ub[i])) throw new Error(`參數邊界不合理 (第 ${i + 1} 個參數)`);
      g[i] = Math.min(Math.max(g[i], lb[i]), ub[i]);
    }
    return {guess: g, lb, ub};
  }

  // ==========================================
  // 4. Trust Region Reflective (移植自 SciPy least_squares, method='trf')
  //    與 curve_fit(bounds=...) 預設設定相同：tr_solver='exact', x_scale=1,
  //    jac='2-point', ftol=xtol=gtol=1e-8, max_nfev=100*n
  // ==========================================
  const EPS = 2.220446049250313e-16;
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const norm = a => Math.sqrt(dot(a, a));
  const normInf = a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const matVec = (J, v) => J.map(row => dot(row, v)); // J: 列陣列 (m×n)

  function nextafter(x, toward) {
    if (Number.isNaN(x) || Number.isNaN(toward)) return NaN;
    if (x === toward) return toward;
    if (x === 0) return toward > 0 ? 5e-324 : -5e-324;
    const buf = new DataView(new ArrayBuffer(8));
    buf.setFloat64(0, x);
    let bits = buf.getBigUint64(0);
    bits += ((toward > x) === (x > 0)) ? 1n : -1n;
    buf.setBigUint64(0, bits);
    return buf.getFloat64(0);
  }
  function inBounds(x, lb, ub) { return x.every((v, i) => v >= lb[i] && v <= ub[i]); }
  function findActive(x, lb, ub, rtol) {
    return x.map((v, i) => {
      if (rtol === 0) return v <= lb[i] ? -1 : v >= ub[i] ? 1 : 0;
      const lo = v - lb[i], up = ub[i] - v;
      if (lo <= Math.min(up, rtol * Math.max(1, Math.abs(lb[i])))) return -1;
      if (up <= Math.min(lo, rtol * Math.max(1, Math.abs(ub[i])))) return 1;
      return 0;
    });
  }
  function makeStrictlyFeasible(x, lb, ub, rstep = 1e-10) {
    const act = findActive(x, lb, ub, rstep);
    return x.map((v, i) => {
      let nv = v;
      if (act[i] === -1) nv = rstep === 0 ? nextafter(lb[i], ub[i]) : lb[i] + rstep * Math.max(1, Math.abs(lb[i]));
      else if (act[i] === 1) nv = rstep === 0 ? nextafter(ub[i], lb[i]) : ub[i] - rstep * Math.max(1, Math.abs(ub[i]));
      if (nv < lb[i] || nv > ub[i]) nv = 0.5 * (lb[i] + ub[i]);
      return nv;
    });
  }
  function CLScaling(x, g, lb, ub) {
    const v = x.map(() => 1), dv = x.map(() => 0);
    for (let i = 0; i < x.length; i++) {
      if (g[i] < 0 && Number.isFinite(ub[i])) { v[i] = ub[i] - x[i]; dv[i] = -1; }
      if (g[i] > 0 && Number.isFinite(lb[i])) { v[i] = x[i] - lb[i]; dv[i] = 1; }
    }
    return {v, dv};
  }
  function stepSizeToBound(x, s, lb, ub) {
    const steps = x.map((xi, i) => s[i] !== 0 ? Math.max((lb[i] - xi) / s[i], (ub[i] - xi) / s[i]) : Infinity);
    const minStep = Math.min(...steps);
    return {minStep, hits: steps.map((st, i) => st === minStep ? Math.sign(s[i]) : 0)};
  }
  function intersectTrustRegion(x, s, Delta) {
    const a = dot(s, s), b = dot(x, s), c = dot(x, x) - Delta * Delta;
    const d = Math.sqrt(b * b - a * c);
    const q = -(b + (b >= 0 ? d : -d)); // copysign(d, b)
    const t1 = q / a, t2 = c / q;
    return t1 < t2 ? [t1, t2] : [t2, t1];
  }
  function evalQuadratic(J, g, s, diag) {
    const Js = matVec(J, s);
    let q = dot(Js, Js);
    if (diag) for (let i = 0; i < s.length; i++) q += s[i] * diag[i] * s[i];
    return 0.5 * q + dot(s, g);
  }
  function buildQuadratic1d(J, g, s, diag, s0) {
    const v = matVec(J, s);
    let a = dot(v, v);
    if (diag) for (let i = 0; i < s.length; i++) a += s[i] * diag[i] * s[i];
    a *= 0.5;
    let b = dot(g, s);
    if (!s0) return {a, b};
    const u = matVec(J, s0);
    b += dot(u, v);
    let c = 0.5 * dot(u, u) + dot(g, s0);
    if (diag) for (let i = 0; i < s.length; i++) { b += s0[i] * diag[i] * s[i]; c += 0.5 * s0[i] * diag[i] * s0[i]; }
    return {a, b, c};
  }
  function minimizeQuadratic1d(a, b, lo, hi, c = 0) {
    const t = [lo, hi];
    if (a !== 0) { const e = -0.5 * b / a; if (lo < e && e < hi) t.push(e); }
    let best = 0, bestY = Infinity;
    t.forEach((ti, k) => { const y = ti * (a * ti + b) + c; if (y < bestY) { bestY = y; best = k; } });
    return {t: t[best], y: bestY};
  }

  // 薄 SVD (one-sided Jacobi)：A 為 rows×n，回傳 s (遞減), V (n×n, 欄為右奇異向量), 以及 Uᵀf
  function svdUtf(A, f) {
    const rows = A.length, n = A[0].length;
    const C = Array.from({length: n}, (_, j) => Float64Array.from(A, r => r[j])); // 欄向量
    const V = Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => (i === j ? 1 : 0)));
    for (let sweep = 0; sweep < 80; sweep++) {
      let off = 0;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const cp = C[p], cq = C[q];
        let al = 0, be = 0, ga = 0;
        for (let k = 0; k < rows; k++) { al += cp[k] * cp[k]; be += cq[k] * cq[k]; ga += cp[k] * cq[k]; }
        if (ga === 0 || Math.abs(ga) <= 1e-15 * Math.sqrt(al * be)) continue;
        off = Math.max(off, Math.abs(ga) / Math.sqrt(al * be));
        const zeta = (be - al) / (2 * ga);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t), s = c * t;
        for (let k = 0; k < rows; k++) { const x = cp[k], y = cq[k]; cp[k] = c * x - s * y; cq[k] = s * x + c * y; }
        for (let k = 0; k < n; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
      }
      if (off <= 1e-15) break;
    }
    const sv = C.map(col => Math.sqrt(dot(col, col)));
    const order = sv.map((_, i) => i).sort((i, j) => sv[j] - sv[i]);
    const s = order.map(i => sv[i]);
    const Vs = V.map(row => order.map(i => row[i]));
    const uf = order.map(i => (sv[i] > 0 ? dot(C[i], f) / sv[i] : 0));
    return {s, V: Vs, uf};
  }

  function solveLsqTrustRegion(n, m, uf, s, V, Delta, initialAlpha) {
    const suf = s.map((v, i) => v * uf[i]);
    const phiAndDeriv = alpha => {
      const denom = s.map(v => v * v + alpha);
      const pn = norm(suf.map((v, i) => v / denom[i]));
      let sum = 0; for (let i = 0; i < n; i++) sum += suf[i] * suf[i] / denom[i] ** 3;
      return [pn - Delta, -sum / pn];
    };
    const fullRank = m >= n ? s[n - 1] > EPS * m * s[0] : false;
    const Vdot = w => V.map(row => dot(row, w));
    if (fullRank) {
      const p = Vdot(uf.map((v, i) => v / s[i])).map(v => -v);
      if (norm(p) <= Delta) return {p, alpha: 0};
    }
    let alphaUpper = norm(suf) / Delta, alphaLower = 0;
    if (fullRank) { const [phi, dphi] = phiAndDeriv(0); alphaLower = -phi / dphi; }
    let alpha = (initialAlpha == null || (!fullRank && initialAlpha === 0))
      ? Math.max(0.001 * alphaUpper, Math.sqrt(alphaLower * alphaUpper)) : initialAlpha;
    for (let it = 0; it < 10; it++) {
      if (alpha < alphaLower || alpha > alphaUpper) alpha = Math.max(0.001 * alphaUpper, Math.sqrt(alphaLower * alphaUpper));
      const [phi, dphi] = phiAndDeriv(alpha);
      if (phi < 0) alphaUpper = alpha;
      const ratio = phi / dphi;
      alphaLower = Math.max(alphaLower, alpha - ratio);
      alpha -= (phi + Delta) * ratio / Delta;
      if (Math.abs(phi) < 0.01 * Delta) break;
    }
    let p = Vdot(suf.map((v, i) => v / (s[i] * s[i] + alpha))).map(v => -v);
    const sc = Delta / norm(p);
    p = p.map(v => v * sc);
    return {p, alpha};
  }

  function selectStep(x, Jh, diagH, gH, p, pH, d, Delta, lb, ub, theta) {
    const add = (a, b) => a.map((v, i) => v + b[i]);
    if (inBounds(add(x, p), lb, ub)) return {step: p, stepH: pH, pred: -evalQuadratic(Jh, gH, pH, diagH)};
    const {minStep: pStride, hits} = stepSizeToBound(x, p, lb, ub);
    let rH = pH.map((v, i) => (hits[i] ? -v : v));
    let r = rH.map((v, i) => v * d[i]);
    p = p.map(v => v * pStride); pH = pH.map(v => v * pStride);
    const xOnBound = add(x, p);
    const toTr = intersectTrustRegion(pH, rH, Delta)[1];
    const toBound = stepSizeToBound(xOnBound, r, lb, ub).minStep;
    let rStride = Math.min(toBound, toTr), rl, ru, rValue;
    if (rStride > 0) {
      rl = (1 - theta) * pStride / rStride;
      ru = rStride === toBound ? theta * toBound : toTr;
    } else { rl = 0; ru = -1; }
    if (rl <= ru) {
      const {a, b, c} = buildQuadratic1d(Jh, gH, rH, diagH, pH);
      const mq = minimizeQuadratic1d(a, b, rl, ru, c);
      rH = rH.map((v, i) => v * mq.t + pH[i]);
      r = rH.map((v, i) => v * d[i]);
      rValue = mq.y;
    } else rValue = Infinity;
    p = p.map(v => v * theta); pH = pH.map(v => v * theta);
    const pValue = evalQuadratic(Jh, gH, pH, diagH);
    let agH = gH.map(v => -v), ag = agH.map((v, i) => v * d[i]);
    const toTr2 = Delta / norm(agH), toBound2 = stepSizeToBound(x, ag, lb, ub).minStep;
    const agStride0 = toBound2 < toTr2 ? theta * toBound2 : toTr2;
    const q1 = buildQuadratic1d(Jh, gH, agH, diagH);
    const mq2 = minimizeQuadratic1d(q1.a, q1.b, 0, agStride0);
    agH = agH.map(v => v * mq2.t); ag = ag.map(v => v * mq2.t);
    const agValue = mq2.y;
    if (pValue < rValue && pValue < agValue) return {step: p, stepH: pH, pred: -pValue};
    if (rValue < pValue && rValue < agValue) return {step: r, stepH: rH, pred: -rValue};
    return {step: ag, stepH: agH, pred: -agValue};
  }

  function jac2point(fun, x0, f0, lb, ub) { // 同 scipy approx_derivative('2-point', bounds)
    const rstep = Math.sqrt(EPS), n = x0.length, m = f0.length;
    const J = Array.from({length: m}, () => new Array(n));
    for (let j = 0; j < n; j++) {
      let h = rstep * (x0[j] >= 0 ? 1 : -1) * Math.max(1, Math.abs(x0[j]));
      const lo = x0[j] - lb[j], up = ub[j] - x0[j], xt = x0[j] + h;
      const fitting = Math.abs(h) <= Math.max(lo, up);
      if ((xt < lb[j] || xt > ub[j]) && fitting) h = -h;
      else if (!fitting) h = up >= lo ? up : -lo;
      const x = x0.slice(); x[j] = x0[j] + h;
      const dx = x[j] - x0[j];
      const f = fun(x);
      for (let k = 0; k < m; k++) J[k][j] = (f[k] - f0[k]) / dx;
    }
    return J;
  }

  function trf(fun, x0, lb, ub, opt = {}) {
    const ftol = opt.ftol ?? 1e-8, xtol = opt.xtol ?? 1e-8, gtol = opt.gtol ?? 1e-8;
    const n = x0.length;
    const maxNfev = opt.maxNfev ?? 100 * n;
    let x = makeStrictlyFeasible(x0, lb, ub);
    let f = fun(x), nfev = 1;
    const m = f.length;
    let J = jac2point(fun, x, f, lb, ub);
    let cost = 0.5 * dot(f, f);
    const grad = (J, f) => { const g = new Array(n).fill(0); for (let k = 0; k < m; k++) for (let j = 0; j < n; j++) g[j] += J[k][j] * f[k]; return g; };
    let g = grad(J, f);
    let {v, dv} = CLScaling(x, g, lb, ub);
    let Delta = norm(x.map((xi, i) => xi / Math.sqrt(v[i])));
    if (Delta === 0) Delta = 1;
    let alpha = 0, status = null, iter = 0, gNorm;
    while (true) {
      ({v, dv} = CLScaling(x, g, lb, ub));
      gNorm = normInf(g.map((gi, i) => gi * v[i]));
      if (gNorm < gtol) status = 1;
      if (status !== null || nfev === maxNfev) break;
      const d = v.map(Math.sqrt);
      const diagH = g.map((gi, i) => gi * dv[i]);
      const gH = d.map((di, i) => di * g[i]);
      const Jh = J.map(row => row.map((val, j) => val * d[j]));
      const Jaug = Jh.concat(diagH.map((dh, i) => { const r = new Array(n).fill(0); r[i] = Math.sqrt(dh); return r; }));
      const fAug = Array.from(f).concat(new Array(n).fill(0));
      const {s, V, uf} = svdUtf(Jaug, fAug);
      const theta = Math.max(0.995, 1 - gNorm);
      let actualReduction = -1, xNew, fNew, costNew;
      while (actualReduction <= 0 && nfev < maxNfev) {
        const tr = solveLsqTrustRegion(n, m, uf, s, V, Delta, alpha);
        alpha = tr.alpha;
        const pH = tr.p, p = pH.map((v2, i) => v2 * d[i]);
        const sel = selectStep(x, Jh, diagH, gH, p, pH, d, Delta, lb, ub, theta);
        xNew = makeStrictlyFeasible(x.map((xi, i) => xi + sel.step[i]), lb, ub, 0);
        fNew = fun(xNew); nfev++;
        const stepHNorm = norm(sel.stepH);
        if (!fNew.every(Number.isFinite)) { Delta = 0.25 * stepHNorm; continue; }
        costNew = 0.5 * dot(fNew, fNew);
        actualReduction = cost - costNew;
        let ratio;
        if (sel.pred > 0) ratio = actualReduction / sel.pred;
        else if (sel.pred === 0 && actualReduction === 0) ratio = 1;
        else ratio = 0;
        let DeltaNew = Delta;
        if (ratio < 0.25) DeltaNew = 0.25 * stepHNorm;
        else if (ratio > 0.75 && stepHNorm > 0.95 * Delta) DeltaNew = Delta * 2;
        const stepNorm = norm(sel.step);
        const ftolOk = actualReduction < ftol * cost && ratio > 0.25;
        const xtolOk = stepNorm < xtol * (xtol + norm(x));
        if (ftolOk || xtolOk) { status = ftolOk && xtolOk ? 4 : ftolOk ? 2 : 3; break; }
        alpha *= Delta / DeltaNew;
        Delta = DeltaNew;
      }
      if (actualReduction > 0) {
        x = xNew; f = fNew; cost = costNew;
        J = jac2point(fun, x, f, lb, ub);
        g = grad(J, f);
      }
      iter++;
    }
    return {x, cost, status: status ?? 0, nfev, iter};
  }

  function curveFit(model, xdata, ydata, p0, lb, ub) {
    const fun = p => { const r = new Float64Array(xdata.length); for (let k = 0; k < xdata.length; k++) r[k] = model(xdata[k], p) - ydata[k]; return r; };
    const res = trf(fun, p0, lb, ub);
    if (res.status <= 0) throw new Error("Optimal parameters not found: 已達最大迭代次數仍未收斂 (可調整初始值或邊界)");
    return res;
  }

  // ==========================================
  // 5. 對外 API (與網頁介面對接)
  // ==========================================
  function curves(p, unit, x) {
    const {peaks, bg} = extractParams(p, unit);
    const lo = Math.min(...x), hi = Math.max(...x), N = 1000;
    const xFit = Array.from({length: N}, (_, i) => lo + (hi - lo) * i / (N - 1));
    const comps = peaks.map(pk => pseudoVoigt(xFit, pk.a, pk.c, pk.w, pk.f));
    const total = xFit.map((_, i) => bg + comps.reduce((s, c) => s + c[i], 0));
    return {x_fit: xFit, components: comps, total, peaks, bg};
  }
  function preview({x, y, params}) {
    const {guess} = buildBoundsAndGuess(y, params);
    return Object.assign(curves(guess, params.unit, x), {popt: guess});
  }
  function fit({x, y, params}) {
    const {guess, lb, ub} = buildBoundsAndGuess(y, params);
    const unit = params.unit;
    const res = curveFit((xx, p) => modelAt(xx, p, unit), x, y, guess, lb, ub);
    const yp = x.map(xx => modelAt(xx, res.x, unit));
    const out = curves(res.x, unit, x);
    out.popt = res.x; out.r2 = rSquared(y, yp); out.nfev = res.nfev;
    out.on_data = {components: out.peaks.map(pk => pseudoVoigt(x, pk.a, pk.c, pk.w, pk.f))};
    return out;
  }
  function slope({P, A}) {
    const logP = P.map(Math.log10);
    const fits = A.map(areas => {
      const logA = areas.map(Math.log10), n = logP.length;
      const mx = logP.reduce((s, v) => s + v, 0) / n, my = logA.reduce((s, v) => s + v, 0) / n;
      let sxy = 0, sxx = 0, syy = 0;
      for (let i = 0; i < n; i++) { sxy += (logP[i] - mx) * (logA[i] - my); sxx += (logP[i] - mx) ** 2; syy += (logA[i] - my) ** 2; }
      const s = sxy / sxx;
      return {slope: s, intercept: my - s * mx, r2: (sxy * sxy) / (sxx * syy), logA};
    });
    return {logP, fits};
  }

  const api = {parse: ({text}) => parseSpectrum(text), preprocess, preview, fit, slope,
               pseudoVoigt, modelAt, extractParams, buildBoundsAndGuess, curveFit, trf, calcArea};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.FitCore = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
