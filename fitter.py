# -*- coding: utf-8 -*-
"""
量子點光譜擬合核心 (網頁版)
在瀏覽器中透過 Pyodide 執行，數學模型與桌面版 (desktop/spectral_fitter.py) 完全相同。
所有函式皆以 JSON 字串進出，方便 JavaScript 呼叫。
"""
import io
import json

import numpy as np
from scipy.optimize import curve_fit

PEAK_NAMES = ["Exciton (X)", "Biexciton (XX)", "Peak 3 (P3)"]
PEAK_SHORT = ["X", "XX", "P3"]


# ==========================================
# 1. 數學模型定義 (動態多峰函數)
# ==========================================
def pseudo_voigt(x, a, c, w, fraction):
    w_g = w / (2 * np.sqrt(2 * np.log(2)))
    w_l = w / 2
    fraction = np.clip(fraction, 0.0, 1.0)
    gaussian = (1 - fraction) * a * np.exp(-((x - c) ** 2) / (2 * w_g ** 2))
    lorentzian = fraction * a / (1 + ((x - c) / w_l) ** 2)
    return gaussian + lorentzian


def get_fit_func(num_peaks, unit='eV'):
    op = 1 if unit == 'nm' else -1
    if num_peaks == 1:
        return lambda x, a1, c1, w1, f1, bg: pseudo_voigt(x, a1, c1, w1, f1) + bg
    elif num_peaks == 2:
        return lambda x, a1, c1, w1, f1, a2, be, w2, f2, bg: (
            pseudo_voigt(x, a1, c1, w1, f1) + pseudo_voigt(x, a2, c1 + op * be, w2, f2) + bg)
    else:
        return lambda x, a1, c1, w1, f1, a2, be, w2, f2, a3, c3, w3, f3, bg: (
            pseudo_voigt(x, a1, c1, w1, f1) + pseudo_voigt(x, a2, c1 + op * be, w2, f2)
            + pseudo_voigt(x, a3, c3, w3, f3) + bg)


def calc_pvoigt_area(a, w, fraction):
    w_g = w / (2 * np.sqrt(2 * np.log(2)))
    w_l = w / 2
    area_gaussian = a * (1 - fraction) * w_g * np.sqrt(2 * np.pi)
    area_lorentzian = a * fraction * w_l * np.pi
    return area_gaussian + area_lorentzian


def extract_params(popt, unit='eV'):
    num_peaks = (len(popt) - 1) // 4
    peaks = []
    c1 = popt[1]
    op = 1 if unit == 'nm' else -1
    for i in range(num_peaks):
        idx = i * 4
        a = popt[idx]
        c = c1 + op * popt[idx + 1] if i == 1 else popt[idx + 1]
        w = popt[idx + 2]
        f = popt[idx + 3]
        peaks.append({'a': float(a), 'c': float(c), 'w': float(w), 'f': float(f),
                      'area': float(calc_pvoigt_area(a, w, f))})
    return peaks, float(popt[-1])


def calc_r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1 - (ss_res / ss_tot))


# ==========================================
# 2. 讀檔與前處理
# ==========================================
def parse_spectrum(text):
    """讀取兩欄文字檔 (空白、Tab 或逗號分隔皆可)，回傳原始 x (nm) 與 y。"""
    try:
        data = np.loadtxt(io.StringIO(text))
    except ValueError:
        data = np.loadtxt(io.StringIO(text), delimiter=',')
    data = np.atleast_2d(data)
    if data.shape[1] < 2:
        raise ValueError("檔案至少需要兩欄 (波長, 強度)")
    return data[:, 0], data[:, 1]


def convert_and_sort(raw_x, raw_y, unit):
    x_val = 1240.0 / raw_x if unit == 'eV' else raw_x.copy()
    idx = np.argsort(x_val)
    return x_val[idx], raw_y[idx]


def interp_bg(x_sorted, bg_raw_x, bg_raw_y, unit):
    bg_x, bg_y = convert_and_sort(np.asarray(bg_raw_x, float), np.asarray(bg_raw_y, float), unit)
    return np.interp(x_sorted, bg_x, bg_y)


# ==========================================
# 3. 初始值與邊界 (與桌面版 _build_bounds_and_guess 相同)
# ==========================================
def _profile_fraction(profile):
    if profile == 'gaussian':
        return 0.0, 0.0, 1e-5
    if profile == 'lorentzian':
        return 1.0, 1.0 - 1e-5, 1.0
    return 0.5, 0.0, 1.0


def build_bounds_and_guess(y_data, p):
    num = int(p['num_peaks'])
    unit = p['unit']
    scale = 1000.0 if unit == 'eV' else 1.0
    w_min, w_max = sorted([float(p['w_min']), float(p['w_max'])])
    f1 = _profile_fraction(p['ex_profile'])

    current_max = np.max(y_data) - np.min(y_data)
    if current_max <= 0:
        current_max = 1.0
    bg_base = np.percentile(y_data, 10)
    span = 0.15 if unit == 'eV' else 30

    ex_c, ex_w = float(p['ex_c']), float(p['ex_w'])
    guess = [current_max * 0.7, ex_c, ex_w, f1[0]]
    lb = [current_max * 0.01, ex_c - span, w_min, f1[1]]
    ub = [current_max * 3.0, ex_c + span, w_max, f1[2]]
    if p.get('fix_ex'):
        lb[1] = ex_c - 1e-5; ub[1] = ex_c + 1e-5
    if p.get('fix_ex_w'):
        lb[2] = ex_w - 1e-5; ub[2] = ex_w + 1e-5

    if num >= 2:
        bx_c, bx_w = float(p['bx_c']), float(p['bx_w'])
        be_min, be_max = sorted([float(p['be_min']) / scale, float(p['be_max']) / scale])
        f2 = _profile_fraction(p['bx_profile'])
        be_guess = ex_c - bx_c if unit == 'eV' else bx_c - ex_c
        if be_guess < be_min or be_guess > be_max:
            be_guess = (be_min + be_max) / 2.0
        guess.extend([current_max * 0.2, be_guess, bx_w, f2[0]])
        lb.extend([current_max * 0.005, be_min, w_min, f2[1]])
        ub.extend([current_max * 2.0, be_max, w_max, f2[2]])
        if p.get('fix_bx'):
            lb[5] = be_guess - 1e-5; ub[5] = be_guess + 1e-5
        if p.get('fix_bx_w'):
            lb[6] = bx_w - 1e-5; ub[6] = bx_w + 1e-5

    if num == 3:
        p3_c, p3_w = float(p['p3_c']), float(p['p3_w'])
        f3 = _profile_fraction(p['p3_profile'])
        guess.extend([current_max * 0.1, p3_c, p3_w, f3[0]])
        lb.extend([current_max * 0.001, p3_c - span, w_min, f3[1]])
        ub.extend([current_max * 2.0, p3_c + span, w_max, f3[2]])
        if p.get('fix_p3'):
            lb[9] = p3_c - 1e-5; ub[9] = p3_c + 1e-5
        if p.get('fix_p3_w'):
            lb[10] = p3_w - 1e-5; ub[10] = p3_w + 1e-5

    guess.append(bg_base)
    lb.append(bg_base - current_max * 0.2)
    ub.append(bg_base + current_max * 0.2)
    guess = np.clip(guess, lb, ub)
    return list(guess), lb, ub


# ==========================================
# 4. 對 JavaScript 開放的函式 (JSON in / JSON out)
# ==========================================
def _curves(popt, unit, x):
    peaks, bg = extract_params(popt, unit)
    x_fit = np.linspace(np.min(x), np.max(x), 1000)
    comps = [pseudo_voigt(x_fit, pk['a'], pk['c'], pk['w'], pk['f']) for pk in peaks]
    total = bg + np.sum(comps, axis=0)
    return {'x_fit': x_fit.tolist(), 'components': [c.tolist() for c in comps],
            'total': total.tolist(), 'peaks': peaks, 'bg': bg}


def api_parse(args_json):
    a = json.loads(args_json)
    raw_x, raw_y = parse_spectrum(a['text'])
    return json.dumps({'raw_x': raw_x.tolist(), 'raw_y': raw_y.tolist()})


def api_preprocess(args_json):
    """單位轉換 + 排序 + 背景扣除。bg: {'mode': none|min|manual|file, 'value', 'bg_x', 'bg_y'}"""
    a = json.loads(args_json)
    x, y = convert_and_sort(np.asarray(a['raw_x'], float), np.asarray(a['raw_y'], float), a['unit'])
    original = y.copy()
    bg = a.get('bg') or {'mode': 'none'}
    if bg['mode'] == 'min':
        y = y - np.min(y)
    elif bg['mode'] == 'manual':
        y = y - float(bg['value'])
    elif bg['mode'] == 'file' and bg.get('bg_x'):
        y = original - interp_bg(x, bg['bg_x'], bg['bg_y'], a['unit'])
    return json.dumps({'x': x.tolist(), 'y': y.tolist(), 'original': original.tolist()})


def api_preview(args_json):
    a = json.loads(args_json)
    x = np.asarray(a['x'], float); y = np.asarray(a['y'], float)
    guess, _, _ = build_bounds_and_guess(y, a['params'])
    out = _curves(np.asarray(guess), a['params']['unit'], x)
    out['popt'] = [float(v) for v in guess]
    return json.dumps(out)


def api_fit(args_json):
    a = json.loads(args_json)
    p = a['params']
    x = np.asarray(a['x'], float); y = np.asarray(a['y'], float)
    guess, lb, ub = build_bounds_and_guess(y, p)
    func = get_fit_func(int(p['num_peaks']), p['unit'])
    popt, _ = curve_fit(func, x, y, p0=guess, bounds=(lb, ub))
    r2 = calc_r_squared(y, func(x, *popt))
    out = _curves(popt, p['unit'], x)
    out['popt'] = [float(v) for v in popt]
    out['r2'] = r2
    # 匯出用：在原始 x 上的各成分
    peaks, bg = out['peaks'], out['bg']
    out['on_data'] = {
        'components': [pseudo_voigt(x, pk['a'], pk['c'], pk['w'], pk['f']).tolist() for pk in peaks],
    }
    return json.dumps(out)


def api_slope(args_json):
    """log-log 斜率 (功率相依)。"""
    a = json.loads(args_json)
    logP = np.log10(np.asarray(a['P'], float))
    res = []
    for areas in a['A']:
        logA = np.log10(np.asarray(areas, float))
        slope, intercept = np.polyfit(logP, logA, 1)
        r2 = float(np.corrcoef(logP, logA)[0, 1] ** 2)
        res.append({'slope': float(slope), 'intercept': float(intercept), 'r2': r2, 'logA': logA.tolist()})
    return json.dumps({'logP': logP.tolist(), 'fits': res})


def call(name, args_json):
    """統一入口：JS 端呼叫 call('fit', json)。錯誤以 {'error': msg} 回傳。"""
    try:
        return globals()['api_' + name](args_json)
    except Exception as e:  # noqa: BLE001
        return json.dumps({'error': f"{type(e).__name__}: {e}"})
