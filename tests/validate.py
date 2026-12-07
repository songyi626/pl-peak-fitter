"""
交叉驗證：隨機產生多組合成 PL 光譜 (eV/nm、1–3 峰、三種峰型、各種鎖定組合)，
分別以 SciPy curve_fit 與 fitcore.js 擬合並比較結果。

需求：numpy、scipy、Node.js
用法：python tests/validate.py [案例數，預設 300]
"""
import json, os, subprocess, sys, tempfile
import numpy as np
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scipy_reference as F  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(42)
profiles = ['pv', 'gaussian', 'lorentzian']
cases = []
for k in range(N):
    unit = ['eV', 'nm'][k % 2]; n = [1, 2, 3][(k // 2) % 3]
    wl = np.linspace(490, 580, int(rng.integers(200, 700))); E = 1240 / wl
    cx = 2.366 + rng.normal(0, .004); be = rng.uniform(.03, .06); c3 = 2.28 + rng.normal(0, .01)
    amps = [1000 * rng.uniform(.3, 3), 300 * rng.uniform(.2, 3), 150 * rng.uniform(.2, 3)]
    ws = [rng.uniform(.022, .04), rng.uniform(.025, .045), rng.uniform(.03, .06)]; fs = rng.uniform(0, 1, 3)
    y = (F.pseudo_voigt(E, amps[0], cx, ws[0], fs[0]) + F.pseudo_voigt(E, amps[1], cx - be, ws[1], fs[1])
         + F.pseudo_voigt(E, amps[2], c3, ws[2], fs[2]) + rng.uniform(0, 100) + rng.normal(0, rng.uniform(1, 20), E.size))
    pp = json.loads(F.api_preprocess(json.dumps({'raw_x': wl.tolist(), 'raw_y': y.tolist(), 'unit': unit,
                                                  'bg': {'mode': ['none', 'min'][k % 4 // 2]}})))
    if unit == 'eV':
        P = dict(ex_c=round(cx + rng.normal(0, .005), 3), ex_w=.03, bx_c=2.296, bx_w=.03, p3_c=2.28, p3_w=.04,
                 w_min=.01, w_max=.1, be_min=20, be_max=70)
    else:
        P = dict(ex_c=round(1240 / cx + rng.normal(0, 1), 1), ex_w=6.6, bx_c=540, bx_w=7, p3_c=543.8, p3_w=9,
                 w_min=1, w_max=25, be_min=5, be_max=25)
    P.update(num_peaks=n, unit=unit, ex_profile=profiles[k % 3], bx_profile=profiles[(k // 3) % 3],
             p3_profile=profiles[(k // 9) % 3], fix_ex=k % 7 == 0, fix_ex_w=k % 11 == 0, fix_bx=k % 13 == 0,
             fix_bx_w=False, fix_p3=k % 17 == 0, fix_p3_w=False)
    x, yy = np.array(pp['x']), np.array(pp['y'])
    g, lb, ub = F.build_bounds_and_guess(yy, P)
    func = F.get_fit_func(n, unit)
    try:
        po, _ = curve_fit(func, x, yy, p0=g, bounds=(lb, ub))
    except RuntimeError:
        continue
    cases.append({'x': pp['x'], 'y': pp['y'], 'params': P, 'popt': po.tolist(),
                  'cost': float(0.5 * np.sum((func(x, *po) - yy) ** 2))})

js = r"""
const F = require(process.argv[2]); const cases = JSON.parse(require('fs').readFileSync(process.argv[3]));
let ok = 0; const d = {eV: [0, 0], nm: [0, 0]};
for (const c of cases) {
  const r = F.fit({x: c.x, y: c.y, params: c.params}); const u = c.params.unit;
  let cost = 0; c.x.forEach((x, i) => cost += 0.5 * (F.modelAt(x, r.popt, u) - c.y[i]) ** 2);
  if (Math.abs(cost - c.cost) / c.cost < 1e-6) ok++;
  const a = F.extractParams(r.popt, u).peaks, b = F.extractParams(c.popt, u).peaks;
  a.forEach((p, i) => { d[u][0] = Math.max(d[u][0], Math.abs(p.c - b[i].c)); d[u][1] = Math.max(d[u][1], Math.abs(p.w - b[i].w)); });
}
console.log(JSON.stringify({n: cases.length, ok, d}));
"""
with tempfile.TemporaryDirectory() as td:
    cf, jf = os.path.join(td, 'cases.json'), os.path.join(td, 'cmp.js')
    json.dump(cases, open(cf, 'w')); open(jf, 'w').write(js)
    out = json.loads(subprocess.check_output(['node', jf, os.path.join(HERE, '..', 'fitcore.js'), cf]))
d = out['d']
print(f"案例數 {out['n']}，殘差平方和與 SciPy 一致 (相對差 < 1e-6)：{out['ok']}/{out['n']}")
print(f"eV：峰位置最大差 {d['eV'][0]*1000:.4f} meV，FWHM 最大差 {d['eV'][1]*1000:.4f} meV")
print(f"nm：峰位置最大差 {d['nm'][0]:.4f} nm，FWHM 最大差 {d['nm'][1]:.4f} nm")
sys.exit(0 if out['ok'] == out['n'] else 1)
