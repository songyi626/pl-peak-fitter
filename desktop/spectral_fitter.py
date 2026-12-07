# -*- coding: utf-8 -*-
"""
量子點光譜擬合分析工具 (動態多峰旗艦版) + 互動選點升級版
"""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy.optimize import curve_fit
import os
import re

plt.rcParams['font.sans-serif'] = ['Arial', 'DFKai-SB', 'BiauKai', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 數學模型定義 (動態多峰函數)
# ==========================================
def pseudo_voigt(x, a, c, w, fraction):
    w_g = w / (2 * np.sqrt(2 * np.log(2))) 
    w_l = w / 2 
    fraction = np.clip(fraction, 0.0, 1.0)
    gaussian = (1 - fraction) * a * np.exp(-((x - c)**2) / (2 * w_g**2))
    lorentzian = fraction * a / (1 + ((x - c) / w_l)**2)
    return gaussian + lorentzian

def get_fit_func(num_peaks, unit='eV'):
    op = 1 if unit == 'nm' else -1
    if num_peaks == 1:
        return lambda x, a1, c1, w1, f1, bg: pseudo_voigt(x, a1, c1, w1, f1) + bg
    elif num_peaks == 2:
        return lambda x, a1, c1, w1, f1, a2, be, w2, f2, bg: pseudo_voigt(x, a1, c1, w1, f1) + pseudo_voigt(x, a2, c1 + op * be, w2, f2) + bg
    else:
        return lambda x, a1, c1, w1, f1, a2, be, w2, f2, a3, c3, w3, f3, bg: pseudo_voigt(x, a1, c1, w1, f1) + pseudo_voigt(x, a2, c1 + op * be, w2, f2) + pseudo_voigt(x, a3, c3, w3, f3) + bg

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
        if i == 1:
            c = c1 + op * popt[idx+1]
        else:
            c = popt[idx+1]
        w = popt[idx+2]
        f = popt[idx+3]
        peaks.append({'a': a, 'c': c, 'w': w, 'f': f, 'area': calc_pvoigt_area(a, w, f)})
    return peaks, popt[-1]

def calc_r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0: return 0.0
    return 1 - (ss_res / ss_tot)

PEAK_NAMES = ["Exciton (X)", "Biexciton (XX)", "Peak 3 (P3)"]
PEAK_SHORT = ["X", "XX", "P3"]
COLORS = ["blue", "green", "orange"]

# ==========================================
# 2. 主程式介面 (GUI 類別)
# ==========================================
class SpectralFitterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("量子點光譜擬合分析工具 (動態多峰 + 互動選點版)")
        self.root.geometry("1300x850") 
        
        self.raw_x = None
        self.raw_y = None
        self.x_data = None
        self.intensity = None
        self.original_intensity = None
        self.current_fit_params = None
        
        self.last_plot_params = None
        self.last_is_preview = False
        self.last_custom_title = None
        self.last_r2_val = None
        
        self.bg_mode = 'none' 
        self.manual_bg_val = 0.0
        self.bg_raw_x = None
        self.bg_raw_y = None
        
        self.pk2_widgets = []
        self.pk3_widgets = []
        self.be_widgets = []
        
        # 互動選點模式的標記
        self.click_mode = None 
        
        self.setup_ui()
        self.update_peak_ui() 
        
    def setup_ui(self):
        left_container = tk.Frame(self.root, width=520)
        left_container.pack(side=tk.LEFT, fill=tk.Y)
        left_container.pack_propagate(False)

        self.control_canvas = tk.Canvas(left_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=self.control_canvas.yview)
        
        control_frame = tk.Frame(self.control_canvas, padx=15, pady=10)
        self.control_canvas.configure(yscrollcommand=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.control_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        canvas_window = self.control_canvas.create_window((0, 0), window=control_frame, anchor="nw")
        
        def on_frame_configure(event):
            self.control_canvas.configure(scrollregion=self.control_canvas.bbox("all"))
        control_frame.bind("<Configure>", on_frame_configure)
        
        def on_canvas_configure(event):
            self.control_canvas.itemconfig(canvas_window, width=event.width)
        self.control_canvas.bind("<Configure>", on_canvas_configure)

        def _on_mousewheel(event):
            x = self.root.winfo_pointerx() - left_container.winfo_rootx()
            y = self.root.winfo_pointery() - left_container.winfo_rooty()
            if 0 <= x <= left_container.winfo_width() and 0 <= y <= left_container.winfo_height():
                if hasattr(event, 'num') and event.num == 4:
                    self.control_canvas.yview_scroll(-1, "units")
                elif hasattr(event, 'num') and event.num == 5:
                    self.control_canvas.yview_scroll(1, "units")
                else:
                    self.control_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.root.bind_all("<MouseWheel>", _on_mousewheel)
        self.root.bind_all("<Button-4>", _on_mousewheel) 
        self.root.bind_all("<Button-5>", _on_mousewheel) 

        # --- 單位切換區 ---
        unit_frame = tk.Frame(control_frame)
        unit_frame.pack(fill=tk.X, pady=(0, 5))
        tk.Label(unit_frame, text="設定X軸單位:", font=("Arial", 11, "bold"), fg="#d32f2f").pack(side=tk.LEFT)
        self.var_unit = tk.StringVar(value="eV")
        tk.Radiobutton(unit_frame, text="能量 (eV)", variable=self.var_unit, value="eV", command=self.toggle_unit).pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(unit_frame, text="波長 (nm)", variable=self.var_unit, value="nm", command=self.toggle_unit).pack(side=tk.LEFT)
        
        # --- 檔案與背景 ---
        tk.Label(control_frame, text="1. 基準檔案與背景處理", font=("Arial", 12, "bold")).pack(anchor="w", pady=(10, 2))
        self.btn_load = tk.Button(control_frame, text="選擇單一光譜作為基準 (.txt)", command=self.load_file, bg="#e0e0e0")
        self.btn_load.pack(fill=tk.X)
        self.lbl_filepath = tk.Label(control_frame, text="尚未選擇檔案", fg="gray", wraplength=400, justify="left")
        self.lbl_filepath.pack(anchor="w", pady=(2, 5))
        
        bg_frame = tk.Frame(control_frame)
        bg_frame.pack(fill=tk.X, pady=(0, 5))
        tk.Label(bg_frame, text="扣除背景:").pack(side=tk.LEFT)
        tk.Button(bg_frame, text="最小值", command=self.subtract_min_bg).pack(side=tk.LEFT, padx=2)
        self.ent_manual_bg = tk.Entry(bg_frame, width=6); self.ent_manual_bg.insert(0, "0"); self.ent_manual_bg.pack(side=tk.LEFT, padx=(5, 2))
        tk.Button(bg_frame, text="扣除", command=self.subtract_manual_bg).pack(side=tk.LEFT, padx=2)
        tk.Button(bg_frame, text="匯入背景", command=self.load_bg_file, bg="#ffeb3b").pack(side=tk.LEFT, padx=2)
        tk.Button(bg_frame, text="還原", command=self.reset_data).pack(side=tk.RIGHT, padx=2)
        
        # --- 動態峰數選擇 ---
        pk_sel_frame = tk.Frame(control_frame)
        pk_sel_frame.pack(fill=tk.X, pady=(10, 5))
        tk.Label(pk_sel_frame, text="選擇擬合峰數: ", font=("Arial", 10, "bold")).pack(side=tk.LEFT)
        self.var_num_peaks = tk.IntVar(value=3)
        tk.Radiobutton(pk_sel_frame, text="1 峰", variable=self.var_num_peaks, value=1, command=self.update_peak_ui).pack(side=tk.LEFT)
        tk.Radiobutton(pk_sel_frame, text="2 峰", variable=self.var_num_peaks, value=2, command=self.update_peak_ui).pack(side=tk.LEFT)
        tk.Radiobutton(pk_sel_frame, text="3 峰", variable=self.var_num_peaks, value=3, command=self.update_peak_ui).pack(side=tk.LEFT)

        tk.Label(control_frame, text="2. 峰值與範圍設定 (通用於批次)", font=("Arial", 12, "bold")).pack(anchor="w", pady=(5, 5))
        form_frame = tk.Frame(control_frame); form_frame.pack(fill=tk.X)
        
        # --- 激子峰 (Peak 1) ---
        tk.Label(form_frame, text="激子 (X):").grid(row=0, column=0, sticky="w", pady=2)
        frame_ex = tk.Frame(form_frame); frame_ex.grid(row=0, column=1, sticky="w")
        tk.Label(frame_ex, text="位置 ").pack(side=tk.LEFT)
        self.ent_ex_cen = tk.Entry(frame_ex, width=6); self.ent_ex_cen.insert(0, "2.366"); self.ent_ex_cen.pack(side=tk.LEFT)
        # 互動選取按鈕
        tk.Button(frame_ex, text="📍", command=lambda: self.enable_pick_mode('ex'), fg="red").pack(side=tk.LEFT, padx=2)
        self.var_fix_ex = tk.BooleanVar(); tk.Checkbutton(frame_ex, text="鎖", variable=self.var_fix_ex).pack(side=tk.LEFT)
        tk.Label(frame_ex, text=" 寬度 ").pack(side=tk.LEFT)
        self.ent_ex_fwhm = tk.Entry(frame_ex, width=5); self.ent_ex_fwhm.insert(0, "0.03"); self.ent_ex_fwhm.pack(side=tk.LEFT)
        self.var_fix_ex_fwhm = tk.BooleanVar(); tk.Checkbutton(frame_ex, text="鎖", variable=self.var_fix_ex_fwhm).pack(side=tk.LEFT)
        
        tk.Label(form_frame, text="激子峰型:").grid(row=1, column=0, sticky="w", pady=(0,5))
        self.combo_ex_profile = ttk.Combobox(form_frame, values=["自動混合 (Pseudo-Voigt)", "純高斯 (Gaussian)", "純洛倫茲 (Lorentzian)"], state="readonly", width=34)
        self.combo_ex_profile.current(0); self.combo_ex_profile.grid(row=1, column=1, sticky="w", pady=(0,5))
        
        # --- 雙激子峰 (Peak 2) ---
        lbl_bx1 = tk.Label(form_frame, text="雙激子 (XX):"); lbl_bx1.grid(row=2, column=0, sticky="w", pady=2)
        frame_bx = tk.Frame(form_frame); frame_bx.grid(row=2, column=1, sticky="w")
        tk.Label(frame_bx, text="位置 ").pack(side=tk.LEFT)
        self.ent_bx_cen = tk.Entry(frame_bx, width=6); self.ent_bx_cen.insert(0, "2.296"); self.ent_bx_cen.pack(side=tk.LEFT)
        # 互動選取按鈕
        tk.Button(frame_bx, text="📍", command=lambda: self.enable_pick_mode('bx'), fg="red").pack(side=tk.LEFT, padx=2)
        self.var_fix_bx = tk.BooleanVar(); tk.Checkbutton(frame_bx, text="鎖", variable=self.var_fix_bx).pack(side=tk.LEFT)
        tk.Label(frame_bx, text=" 寬度 ").pack(side=tk.LEFT)
        self.ent_bx_fwhm = tk.Entry(frame_bx, width=5); self.ent_bx_fwhm.insert(0, "0.03"); self.ent_bx_fwhm.pack(side=tk.LEFT)
        self.var_fix_bx_fwhm = tk.BooleanVar(); tk.Checkbutton(frame_bx, text="鎖", variable=self.var_fix_bx_fwhm).pack(side=tk.LEFT)
        
        lbl_bx2 = tk.Label(form_frame, text="雙激子峰型:"); lbl_bx2.grid(row=3, column=0, sticky="w", pady=(0,5))
        self.combo_bx_profile = ttk.Combobox(form_frame, values=["自動混合 (Pseudo-Voigt)", "純高斯 (Gaussian)", "純洛倫茲 (Lorentzian)"], state="readonly", width=34)
        self.combo_bx_profile.current(0); self.combo_bx_profile.grid(row=3, column=1, sticky="w", pady=(0,5))
        self.pk2_widgets.extend([lbl_bx1, frame_bx, lbl_bx2, self.combo_bx_profile])

        # --- 第三峰 (Peak 3) ---
        lbl_p31 = tk.Label(form_frame, text="第三峰 (P3):"); lbl_p31.grid(row=4, column=0, sticky="w", pady=2)
        frame_p3 = tk.Frame(form_frame); frame_p3.grid(row=4, column=1, sticky="w")
        tk.Label(frame_p3, text="位置 ").pack(side=tk.LEFT)
        self.ent_p3_cen = tk.Entry(frame_p3, width=6); self.ent_p3_cen.insert(0, "2.280"); self.ent_p3_cen.pack(side=tk.LEFT)
        # 互動選取按鈕
        tk.Button(frame_p3, text="📍", command=lambda: self.enable_pick_mode('p3'), fg="red").pack(side=tk.LEFT, padx=2)
        self.var_fix_p3 = tk.BooleanVar(); tk.Checkbutton(frame_p3, text="鎖", variable=self.var_fix_p3).pack(side=tk.LEFT)
        tk.Label(frame_p3, text=" 寬度 ").pack(side=tk.LEFT)
        self.ent_p3_fwhm = tk.Entry(frame_p3, width=5); self.ent_p3_fwhm.insert(0, "0.04"); self.ent_p3_fwhm.pack(side=tk.LEFT)
        self.var_fix_p3_fwhm = tk.BooleanVar(); tk.Checkbutton(frame_p3, text="鎖", variable=self.var_fix_p3_fwhm).pack(side=tk.LEFT)
        
        lbl_p32 = tk.Label(form_frame, text="第三峰型:"); lbl_p32.grid(row=5, column=0, sticky="w", pady=(0,5))
        self.combo_p3_profile = ttk.Combobox(form_frame, values=["自動混合 (Pseudo-Voigt)", "純高斯 (Gaussian)", "純洛倫茲 (Lorentzian)"], state="readonly", width=34)
        self.combo_p3_profile.current(0); self.combo_p3_profile.grid(row=5, column=1, sticky="w", pady=(0,5))
        self.pk3_widgets.extend([lbl_p31, frame_p3, lbl_p32, self.combo_p3_profile])

        # --- 寬度與結合能限制 ---
        self.lbl_fwhm_bound = tk.Label(form_frame, text="寬度全局邊界 (eV):")
        self.lbl_fwhm_bound.grid(row=6, column=0, sticky="w", pady=2)
        fwhm_range_frame = tk.Frame(form_frame); fwhm_range_frame.grid(row=6, column=1, sticky="w")
        self.ent_fwhm_min = tk.Entry(fwhm_range_frame, width=4); self.ent_fwhm_min.insert(0, "0.01"); self.ent_fwhm_min.pack(side=tk.LEFT)
        tk.Label(fwhm_range_frame, text="~").pack(side=tk.LEFT)
        self.ent_fwhm_max = tk.Entry(fwhm_range_frame, width=4); self.ent_fwhm_max.insert(0, "0.10"); self.ent_fwhm_max.pack(side=tk.LEFT)

        self.lbl_be_bound = tk.Label(form_frame, text="XX結合能邊界 (meV):")
        self.lbl_be_bound.grid(row=7, column=0, sticky="w", pady=(5,2))
        be_range_frame = tk.Frame(form_frame); be_range_frame.grid(row=7, column=1, sticky="w", pady=(5,2))
        self.ent_be_min = tk.Entry(be_range_frame, width=4); self.ent_be_min.insert(0, "20"); self.ent_be_min.pack(side=tk.LEFT)
        tk.Label(be_range_frame, text="~").pack(side=tk.LEFT)
        self.ent_be_max = tk.Entry(be_range_frame, width=4); self.ent_be_max.insert(0, "70"); self.ent_be_max.pack(side=tk.LEFT)
        self.be_widgets.extend([self.lbl_be_bound, be_range_frame])

        # --- 按鈕區 ---
        button_frame = tk.Frame(control_frame)
        button_frame.pack(fill=tk.X, pady=(15, 5))
        tk.Button(button_frame, text="預覽手動設定", command=self.preview_guess, bg="#ffc107", fg="black", font=("Arial", 9, "bold")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        tk.Button(button_frame, text="自動尋找最佳解", command=self.perform_fit, bg="#4CAF50", fg="white", font=("Arial", 9, "bold")).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))
        
        # --- 圖形顯示設定 ---
        tk.Label(control_frame, text="3. 圖形顯示設定", font=("Arial", 12, "bold")).pack(anchor="w", pady=(5, 5))
        disp_frame = tk.Frame(control_frame)
        disp_frame.pack(fill=tk.X)

        self.var_show_info = tk.BooleanVar(value=True)
        self.var_show_raw = tk.BooleanVar(value=True)
        self.var_show_fit = tk.BooleanVar(value=True)
        self.var_show_bg = tk.BooleanVar(value=True)
        self.var_show_p1 = tk.BooleanVar(value=True)
        self.var_show_p2 = tk.BooleanVar(value=True)
        self.var_show_p3 = tk.BooleanVar(value=True)

        cb_cmd = self.redraw_plot_from_ui

        tk.Checkbutton(disp_frame, text="左上資訊窗", variable=self.var_show_info, command=cb_cmd).grid(row=0, column=0, sticky="w")
        tk.Checkbutton(disp_frame, text="原始數據", variable=self.var_show_raw, command=cb_cmd).grid(row=0, column=1, sticky="w")
        tk.Checkbutton(disp_frame, text="總擬合線", variable=self.var_show_fit, command=cb_cmd).grid(row=0, column=2, sticky="w")
        
        tk.Checkbutton(disp_frame, text="背景線", variable=self.var_show_bg, command=cb_cmd).grid(row=1, column=0, sticky="w")
        tk.Checkbutton(disp_frame, text="X 峰 (P1)", variable=self.var_show_p1, command=cb_cmd).grid(row=1, column=1, sticky="w")
        self.cb_p2 = tk.Checkbutton(disp_frame, text="XX 峰 (P2)", variable=self.var_show_p2, command=cb_cmd)
        self.cb_p2.grid(row=1, column=2, sticky="w")
        
        self.cb_p3 = tk.Checkbutton(disp_frame, text="P3 峰 (P3)", variable=self.var_show_p3, command=cb_cmd)
        self.cb_p3.grid(row=2, column=0, sticky="w")
        
        # 新增自訂 X 軸範圍 UI
        range_frame = tk.Frame(control_frame)
        range_frame.pack(fill=tk.X, pady=(10, 5))
        tk.Label(range_frame, text="自訂 X 軸範圍:").pack(side=tk.LEFT)
        self.ent_x_min = tk.Entry(range_frame, width=6)
        self.ent_x_min.pack(side=tk.LEFT, padx=2)
        tk.Label(range_frame, text="~").pack(side=tk.LEFT)
        self.ent_x_max = tk.Entry(range_frame, width=6)
        self.ent_x_max.pack(side=tk.LEFT, padx=2)
        tk.Button(range_frame, text="套用", command=self.redraw_plot_from_ui).pack(side=tk.LEFT, padx=(5,2))
        tk.Button(range_frame, text="自動全景", command=self.reset_x_range).pack(side=tk.LEFT)

        self.pk2_widgets.extend([lbl_bx1, frame_bx, lbl_bx2, self.combo_bx_profile, self.cb_p2])
        self.pk3_widgets.extend([lbl_p31, frame_p3, lbl_p32, self.combo_p3_profile, self.cb_p3])

        # --- 匯出與批次處理區 ---
        tk.Label(control_frame, text="4. 匯出與批次", font=("Arial", 12, "bold")).pack(anchor="w", pady=(10, 5))
        self.btn_export = tk.Button(control_frame, text="匯出目前單檔數據與報告 (單筆)", command=self.export_data, bg="#2196F3", fg="white", font=("Arial", 10), state=tk.DISABLED)
        self.btn_export.pack(fill=tk.X, pady=(5, 5))
        
        batch_frame = tk.Frame(control_frame); batch_frame.pack(fill=tk.X, pady=(0, 5))
        self.var_calc_slope = tk.BooleanVar(); self.var_calc_slope.set(True)
        tk.Checkbutton(batch_frame, text="自動從檔名擷取功率並計算斜率", variable=self.var_calc_slope, fg="blue").pack(anchor="w")
        tk.Button(batch_frame, text="★ 批次動態擬合、算斜率並匯出 ★", command=self.batch_process, bg="#9C27B0", fg="white", font=("Arial", 10, "bold")).pack(fill=tk.X, pady=(2, 0))

        tk.Label(control_frame, text="5. 擬合結果", font=("Arial", 12, "bold")).pack(anchor="w", pady=(5, 5))
        self.txt_result = tk.Text(control_frame, height=9, width=50, bg="#f8f9fa", state=tk.DISABLED)
        self.txt_result.pack(fill=tk.X)

        # ==================== 右側繪圖區 ====================
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Energy (eV)")
        self.ax.set_ylabel("PL Intensity (a.u.)")
        self.ax.set_title("Spectrum Preview")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 綁定圖表點擊事件 (為了互動選點)
        self.canvas.mpl_connect('button_press_event', self.on_canvas_click)

    # --- 互動選點功能區 ---
    def enable_pick_mode(self, peak_type):
        self.click_mode = peak_type
        self.canvas.get_tk_widget().config(cursor="crosshair")
        self.log_result(f"👉 請在右側圖表上點擊 {peak_type.upper()} 峰的中心位置...")

    def on_canvas_click(self, event):
        # 確保在有開啟選點模式且點在圖表內才觸發
        if self.click_mode is None or event.inaxes != self.ax or event.xdata is None:
            return
            
        x_val = event.xdata
        fmt = "{:.4f}" if self.var_unit.get() == 'eV' else "{:.1f}"
        
        if self.click_mode == 'ex':
            self.ent_ex_cen.delete(0, tk.END)
            self.ent_ex_cen.insert(0, fmt.format(x_val))
        elif self.click_mode == 'bx':
            self.ent_bx_cen.delete(0, tk.END)
            self.ent_bx_cen.insert(0, fmt.format(x_val))
        elif self.click_mode == 'p3':
            self.ent_p3_cen.delete(0, tk.END)
            self.ent_p3_cen.insert(0, fmt.format(x_val))
            
        self.log_result(f"✅ 已成功選取位置: {fmt.format(x_val)}\n可點擊「預覽手動設定」查看虛線結果。")
        self.click_mode = None
        self.canvas.get_tk_widget().config(cursor="arrow")
        
        # 自動執行預覽，讓使用者馬上看到點擊設定的結果
        self.preview_guess()

    def reset_x_range(self):
        self.ent_x_min.delete(0, tk.END)
        self.ent_x_max.delete(0, tk.END)
        self.redraw_plot_from_ui()

    def redraw_plot_from_ui(self):
        if self.last_plot_params is not None:
            self.plot_results(self.last_plot_params, self.last_is_preview, self.last_custom_title, self.last_r2_val)
        else:
            self.update_raw_plot()

    def toggle_unit(self):
        unit = self.var_unit.get()
        # 清空自訂範圍
        self.ent_x_min.delete(0, tk.END)
        self.ent_x_max.delete(0, tk.END)
        
        if unit == 'eV':
            self.lbl_fwhm_bound.config(text="寬度全局邊界 (eV):")
            self.lbl_be_bound.config(text="XX結合能邊界 (meV):")
            defaults = {'ex_cen': '2.366', 'ex_fwhm': '0.03', 'bx_cen': '2.296', 'bx_fwhm': '0.03', 'p3_cen': '2.280', 'p3_fwhm': '0.04', 'fwhm_min': '0.01', 'fwhm_max': '0.10', 'be_min': '20', 'be_max': '70'}
        else:
            self.lbl_fwhm_bound.config(text="寬度全局邊界 (nm):")
            self.lbl_be_bound.config(text="XX波長位移邊界 (nm):")
            defaults = {'ex_cen': '524.1', 'ex_fwhm': '6.6', 'bx_cen': '540.0', 'bx_fwhm': '7.0', 'p3_cen': '543.8', 'p3_fwhm': '9.0', 'fwhm_min': '1.0', 'fwhm_max': '25.0', 'be_min': '5.0', 'be_max': '25.0'}
            
        def set_ent(ent, val):
            ent.delete(0, tk.END); ent.insert(0, val)
            
        set_ent(self.ent_ex_cen, defaults['ex_cen']); set_ent(self.ent_ex_fwhm, defaults['ex_fwhm'])
        set_ent(self.ent_bx_cen, defaults['bx_cen']); set_ent(self.ent_bx_fwhm, defaults['bx_fwhm'])
        set_ent(self.ent_p3_cen, defaults['p3_cen']); set_ent(self.ent_p3_fwhm, defaults['p3_fwhm'])
        set_ent(self.ent_fwhm_min, defaults['fwhm_min']); set_ent(self.ent_fwhm_max, defaults['fwhm_max'])
        set_ent(self.ent_be_min, defaults['be_min']); set_ent(self.ent_be_max, defaults['be_max'])

        if self.raw_x is not None:
            self.process_loaded_data()

    def update_peak_ui(self):
        num = self.var_num_peaks.get()
        def set_state(widgets, state):
            for w in widgets:
                if isinstance(w, tk.Frame):
                    for child in w.winfo_children(): child.configure(state=state)
                else: w.configure(state=state)
                    
        if num == 1:
            set_state(self.pk2_widgets, tk.DISABLED); set_state(self.pk3_widgets, tk.DISABLED); set_state(self.be_widgets, tk.DISABLED)
        elif num == 2:
            set_state(self.pk2_widgets, tk.NORMAL); set_state(self.pk3_widgets, tk.DISABLED); set_state(self.be_widgets, tk.NORMAL)
        else:
            set_state(self.pk2_widgets, tk.NORMAL); set_state(self.pk3_widgets, tk.NORMAL); set_state(self.be_widgets, tk.NORMAL)

    def load_file(self):
        filepath = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt"), ("CSV Files", "*.csv"), ("All Files", "*.*")])
        if not filepath: return
        self.lbl_filepath.config(text=filepath)
        try:
            data = np.loadtxt(filepath)
            self.raw_x = data[:, 0]  
            self.raw_y = data[:, 1]
            self.process_loaded_data()
            self.log_result("基準檔案匯入成功！\n可從上方選擇要擬合的單位與峰數。")
        except Exception as e:
            messagebox.showerror("載入錯誤", f"無法讀取檔案。\n錯誤詳情: {str(e)}")

    def process_loaded_data(self):
        if self.var_unit.get() == 'eV':
            x_val = 1240.0 / self.raw_x
        else:
            x_val = self.raw_x.copy()
            
        sort_idx = np.argsort(x_val)
        self.x_data = x_val[sort_idx]
        self.intensity = self.raw_y[sort_idx]
        
        self.original_intensity = self.intensity.copy()
        self.current_fit_params = None
        self.btn_export.config(state=tk.DISABLED)
        
        if self.bg_mode == 'min':
            self.intensity = self.intensity - np.min(self.intensity)
        elif self.bg_mode == 'manual':
            self.intensity = self.intensity - self.manual_bg_val
        elif self.bg_mode == 'file' and self.bg_raw_x is not None:
            self.apply_bg_file()
            
        self.update_raw_plot()

    def update_raw_plot(self, title_suffix=""):
        self.last_plot_params = None 
        self.ax.clear()
        
        if self.var_show_raw.get() and self.x_data is not None:
            # ⭐ 原始數據繪製改為線條 ('k-')
            self.ax.plot(self.x_data, self.intensity, 'k-', label='Raw Data', linewidth=1.5)
            
        unit = self.var_unit.get()
        if unit == 'eV':
            self.ax.set_xlabel("Energy (eV)", fontsize=12)
        else:
            self.ax.set_xlabel("Wavelength (nm)", fontsize=12)
            
        self.ax.set_ylabel("PL Intensity (a.u.)", fontsize=12)
        self.ax.set_title(f"Raw Data Preview {title_suffix}", fontsize=14)
        
        # ⭐ 套用自訂或自動的 X 軸顯示範圍
        if self.x_data is not None:
            try:
                x_min = float(self.ent_x_min.get())
                x_max = float(self.ent_x_max.get())
                self.ax.set_xlim(x_min, x_max)
            except ValueError:
                span = 0.05 if unit == 'eV' else 20
                self.ax.set_xlim(np.min(self.x_data) - span, np.max(self.x_data) + span)
            
        handles, labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(loc='upper right')
        self.canvas.draw()

    def subtract_min_bg(self):
        if self.original_intensity is None: return
        min_val = np.min(self.intensity)
        self.intensity = self.intensity - min_val
        self.bg_mode = 'min'; self.current_fit_params = None; self.btn_export.config(state=tk.DISABLED)
        self.update_raw_plot("(Background Subtracted)"); self.log_result(f"已自動扣除最小值: {min_val:.2f}。")

    def subtract_manual_bg(self):
        if self.original_intensity is None: return
        try:
            val = float(self.ent_manual_bg.get())
            self.intensity = self.intensity - val
            self.bg_mode = 'manual'; self.manual_bg_val = val
            self.current_fit_params = None; self.btn_export.config(state=tk.DISABLED)
            self.update_raw_plot(f"(Background Subtracted: {val})"); self.log_result(f"已手動扣除: {val:.2f}。")
        except ValueError: pass

    def load_bg_file(self):
        if self.original_intensity is None:
            messagebox.showwarning("警告", "請先匯入基準光譜檔案！")
            return
        filepath = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt"), ("CSV Files", "*.csv"), ("All Files", "*.*")])
        if not filepath: return
        try:
            data = np.loadtxt(filepath)
            self.bg_raw_x = data[:, 0]
            self.bg_raw_y = data[:, 1]
            self.apply_bg_file()
            self.log_result(f"已成功匯入並扣除背景光譜！\n檔案: {os.path.basename(filepath)}")
        except Exception as e:
            messagebox.showerror("背景載入錯誤", f"無法讀取檔案。\n錯誤詳情: {str(e)}")

    def apply_bg_file(self):
        if self.var_unit.get() == 'eV':
            bg_x = 1240.0 / self.bg_raw_x
        else:
            bg_x = self.bg_raw_x.copy()
        
        sort_idx = np.argsort(bg_x)
        bg_x_sorted = bg_x[sort_idx]
        bg_y_sorted = self.bg_raw_y[sort_idx]
        
        bg_interp = np.interp(self.x_data, bg_x_sorted, bg_y_sorted)
        self.intensity = self.original_intensity - bg_interp
        self.bg_mode = 'file'; self.current_fit_params = None; self.btn_export.config(state=tk.DISABLED)
        self.update_raw_plot("(Background File Subtracted)")

    def reset_data(self):
        if self.original_intensity is None: return
        self.intensity = self.original_intensity.copy()
        self.bg_mode = 'none'; self.current_fit_params = None; self.btn_export.config(state=tk.DISABLED)
        self.update_raw_plot("(Restored to Original)")

    def _get_profile_fraction(self, profile_str):
        if "高斯" in profile_str or "Gaussian" in profile_str: return 0.0, 0.0, 1e-5 
        elif "洛倫茲" in profile_str or "Lorentzian" in profile_str: return 1.0, 1.0 - 1e-5, 1.0 
        else: return 0.5, 0.0, 1.0 

    def _read_gui_params(self):
        params = {'num_peaks': self.var_num_peaks.get()}
        unit = self.var_unit.get()
        scale = 1000.0 if unit == 'eV' else 1.0
        
        params['ex_c'] = float(self.ent_ex_cen.get())
        params['ex_w'] = float(self.ent_ex_fwhm.get())
        params['w_min'] = min(float(self.ent_fwhm_min.get()), float(self.ent_fwhm_max.get()))
        params['w_max'] = max(float(self.ent_fwhm_min.get()), float(self.ent_fwhm_max.get()))
        params['f1_g'], params['f1_min'], params['f1_max'] = self._get_profile_fraction(self.combo_ex_profile.get())
        
        if params['num_peaks'] >= 2:
            params['bx_c'] = float(self.ent_bx_cen.get())
            params['bx_w'] = float(self.ent_bx_fwhm.get())
            params['be_min'] = min(float(self.ent_be_min.get()), float(self.ent_be_max.get())) / scale
            params['be_max'] = max(float(self.ent_be_min.get()), float(self.ent_be_max.get())) / scale
            params['f2_g'], params['f2_min'], params['f2_max'] = self._get_profile_fraction(self.combo_bx_profile.get())
            
        if params['num_peaks'] == 3:
            params['p3_c'] = float(self.ent_p3_cen.get())
            params['p3_w'] = float(self.ent_p3_fwhm.get())
            params['f3_g'], params['f3_min'], params['f3_max'] = self._get_profile_fraction(self.combo_p3_profile.get())
            
        return params

    def _build_bounds_and_guess(self, y_data, params):
        num = params['num_peaks']
        unit = self.var_unit.get()
        current_max = np.max(y_data) - np.min(y_data)
        if current_max <= 0: current_max = 1.0 
        bg_base = np.percentile(y_data, 10)
        span = 0.15 if unit == 'eV' else 30
        
        guess = [current_max * 0.7, params['ex_c'], params['ex_w'], params['f1_g']]
        lb = [current_max * 0.01, params['ex_c'] - span, params['w_min'], params['f1_min']]
        ub = [current_max * 3.0, params['ex_c'] + span, params['w_max'], params['f1_max']]
        
        if self.var_fix_ex.get(): lb[1] = params['ex_c'] - 1e-5; ub[1] = params['ex_c'] + 1e-5
        if self.var_fix_ex_fwhm.get(): lb[2] = params['ex_w'] - 1e-5; ub[2] = params['ex_w'] + 1e-5
        
        if num >= 2:
            if unit == 'eV':
                be_guess = params['ex_c'] - params['bx_c']
            else:
                be_guess = params['bx_c'] - params['ex_c']
                
            if be_guess < params['be_min'] or be_guess > params['be_max']:
                be_guess = (params['be_min'] + params['be_max']) / 2.0
                
            guess.extend([current_max * 0.2, be_guess, params['bx_w'], params['f2_g']])
            lb.extend([current_max * 0.005, params['be_min'], params['w_min'], params['f2_min']])
            ub.extend([current_max * 2.0, params['be_max'], params['w_max'], params['f2_max']])
            if self.var_fix_bx.get(): lb[5] = be_guess - 1e-5; ub[5] = be_guess + 1e-5
            if self.var_fix_bx_fwhm.get(): lb[6] = params['bx_w'] - 1e-5; ub[6] = params['bx_w'] + 1e-5
            
        if num == 3:
            guess.extend([current_max * 0.1, params['p3_c'], params['p3_w'], params['f3_g']])
            lb.extend([current_max * 0.001, params['p3_c'] - span, params['w_min'], params['f3_min']])
            ub.extend([current_max * 2.0, params['p3_c'] + span, params['w_max'], params['f3_max']])
            if self.var_fix_p3.get(): lb[9] = params['p3_c'] - 1e-5; ub[9] = params['p3_c'] + 1e-5
            if self.var_fix_p3_fwhm.get(): lb[10] = params['p3_w'] - 1e-5; ub[10] = params['p3_w'] + 1e-5
            
        guess.append(bg_base)
        lb.append(bg_base - current_max * 0.2)
        ub.append(bg_base + current_max * 0.2)
        
        guess = np.clip(guess, lb, ub)
        return list(guess), list(lb), list(ub)

    def preview_guess(self):
        if self.x_data is None: return
        try:
            params = self._read_gui_params()
            guess, _, _ = self._build_bounds_and_guess(self.intensity, params)
            self.plot_results(guess, is_preview=True)
            self.log_result(f"【手動預覽模式】({params['num_peaks']} 峰, 單位: {self.var_unit.get()})\n虛線為您設定的起點，請點選「自動尋找最佳解」。")
        except ValueError:
            messagebox.showerror("格式錯誤", "設定值欄位中包含非數字字元！")

    def perform_fit(self):
        if self.x_data is None: return
        try:
            params = self._read_gui_params()
            unit = self.var_unit.get()
            guess, lb, ub = self._build_bounds_and_guess(self.intensity, params)
            func = get_fit_func(params['num_peaks'], unit)
            
            popt, pcov = curve_fit(func, self.x_data, self.intensity, p0=guess, bounds=(lb, ub))
            self.current_fit_params = popt
            self.btn_export.config(state=tk.NORMAL)
            
            y_fit = func(self.x_data, *popt)
            r2 = calc_r_squared(self.intensity, y_fit)
            
            self.plot_results(popt, is_preview=False, r2_val=r2)
            
            peaks, bg = extract_params(popt, unit)
            res_text = f"=== 最佳化擬合完成 ({params['num_peaks']} 峰) ===\n"
            for i, pk in enumerate(peaks):
                if unit == 'eV':
                    res_text += f"{PEAK_SHORT[i]} 峰: {pk['c']:.4f} eV, FWHM: {pk['w']*1000:.1f} meV, 面積: {pk['area']:.1f}\n"
                else:
                    res_text += f"{PEAK_SHORT[i]} 峰: {pk['c']:.2f} nm, FWHM: {pk['w']:.2f} nm, 面積: {pk['area']:.1f}\n"
            if len(peaks) >= 2:
                if unit == 'eV':
                    res_text += f"XX結合能: {(peaks[0]['c'] - peaks[1]['c'])*1000:.2f} meV\n"
                else:
                    res_text += f"XX位移: {peaks[1]['c'] - peaks[0]['c']:.2f} nm\n"
            res_text += f"背景常數: {bg:.1f}\n"
            res_text += f"R^2 決定係數: {r2:.4f}"
            self.log_result(res_text)
            
        except Exception as e:
            messagebox.showerror("運算錯誤", f"無法收斂或發生錯誤:\n{str(e)}")

    def export_data(self):
        if self.current_fit_params is None: return
        filepath = filedialog.asksaveasfilename(title="儲存擬合結果", defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
        if not filepath: return
        try:
            unit = self.var_unit.get()
            peaks, bg = extract_params(self.current_fit_params, unit)
            num = len(peaks)
            
            if unit == 'eV':
                out_arrays = [self.x_data, 1240.0/self.x_data, self.intensity]
            else:
                out_arrays = [1240.0/self.x_data, self.x_data, self.intensity]
                
            fit_total = np.full_like(self.x_data, bg)
            peak_arrays = []
            
            for p in peaks:
                fit_p = pseudo_voigt(self.x_data, p['a'], p['c'], p['w'], p['f'])
                fit_total += fit_p
                peak_arrays.append(fit_p)
                
            out_arrays.append(fit_total)
            out_arrays.extend(peak_arrays)
            out_arrays.append(np.full_like(self.x_data, bg))
            
            out_data = np.column_stack(out_arrays)
            header = ["Energy(eV)", "Wavelength(nm)", "Raw_Intensity", "Total_Fit"]
            for i in range(num): header.append(f"Peak{i+1}_Fit")
            header.append("Background")
            np.savetxt(filepath, out_data, delimiter=',', header=",".join(header), comments='', fmt='%.6f')
            
            summary_path = filepath.rsplit('.', 1)[0] + '_summary.txt'
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(f"=== 多峰擬合詳細報告 ({num} Peaks, 單位: {unit}) ===\n\n")
                for i, p in enumerate(peaks):
                    if unit == 'eV':
                        f.write(f"【{PEAK_NAMES[i]}】\n  - 中心: {p['c']:.5f} eV\n  - 半高寬: {p['w']*1000:.2f} meV\n  - 面積: {p['area']:.2f}\n  - Lor佔比: {p['f']*100:.1f}%\n\n")
                    else:
                        f.write(f"【{PEAK_NAMES[i]}】\n  - 中心: {p['c']:.2f} nm\n  - 半高寬: {p['w']:.2f} nm\n  - 面積: {p['area']:.2f}\n  - Lor佔比: {p['f']*100:.1f}%\n\n")
                if num >= 2:
                    if unit == 'eV':
                        f.write(f"【物理參數】\n  - XX 結合能: {(peaks[0]['c']-peaks[1]['c'])*1000:.2f} meV\n")
                    else:
                        f.write(f"【物理參數】\n  - XX 位移: {peaks[1]['c']-peaks[0]['c']:.2f} nm\n")
                f.write(f"  - 背景: {bg:.2f}\n")
                
            messagebox.showinfo("成功", "單筆資料及報告匯出成功！")
        except Exception as e:
            messagebox.showerror("錯誤", f"匯出失敗:\n{str(e)}")

    def batch_process(self):
        try: params = self._read_gui_params()
        except ValueError: messagebox.showerror("錯誤", "介面參數有誤。"); return
            
        filepaths = filedialog.askopenfilenames(title="選擇多個不同強度的光譜", filetypes=[("Text Files", "*.txt"), ("CSV Files", "*.csv")])
        if not filepaths: return
        save_path = filedialog.asksaveasfilename(title="儲存批次分析總表", defaultextension=".csv", filetypes=[("CSV Files", "*.csv")])
        if not save_path: return
        
        save_dir = os.path.dirname(save_path)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        plot_folder = os.path.join(save_dir, f"{base_name}_Plots")
        if not os.path.exists(plot_folder): os.makedirs(plot_folder)
        
        results = []; success_count = 0; total_files = len(filepaths)
        num = params['num_peaks']
        unit = self.var_unit.get()
        slope_data = {'P': [], 'A': [[] for _ in range(num)]}
        func = get_fit_func(num, unit)
        
        for idx, fp in enumerate(filepaths):
            filename = os.path.basename(fp)
            self.log_result(f"正在處理 ({idx+1}/{total_files}): {filename} ...")
            self.root.update()
            
            power_str = "N/A"; power_val = None
            if self.var_calc_slope.get():
                nums = re.findall(r'\d+\.?\d*', filename)
                if nums:
                    power_val = float(nums[-1]); power_str = str(power_val)
            
            try:
                data = np.loadtxt(fp)
                raw_x = data[:, 0]
                if unit == 'eV':
                    x_val = 1240.0 / raw_x
                else:
                    x_val = raw_x.copy()
                    
                sort_idx = np.argsort(x_val)
                e_x = x_val[sort_idx]; i_y = data[:, 1][sort_idx]
                
                if self.bg_mode == 'min': i_y = i_y - np.min(i_y)
                elif self.bg_mode == 'manual': i_y = i_y - self.manual_bg_val
                elif self.bg_mode == 'file' and self.bg_raw_x is not None:
                    if unit == 'eV': bg_x = 1240.0 / self.bg_raw_x
                    else: bg_x = self.bg_raw_x.copy()
                    bg_idx = np.argsort(bg_x)
                    bg_interp = np.interp(e_x, bg_x[bg_idx], self.bg_raw_y[bg_idx])
                    i_y = i_y - bg_interp
                    
                guess, lb, ub = self._build_bounds_and_guess(i_y, params)
                popt, _ = curve_fit(func, e_x, i_y, p0=guess, bounds=(lb, ub))
                
                y_fit = func(e_x, *popt)
                r2 = calc_r_squared(i_y, y_fit)
                
                peaks, bg = extract_params(popt, unit)
                
                if power_val is not None and all(p['area'] > 0 for p in peaks):
                    slope_data['P'].append(power_val)
                    for i, p in enumerate(peaks): slope_data['A'][i].append(p['area'])
                
                row = [filename, power_str]
                for p in peaks:
                    if unit == 'eV':
                        row.extend([f"{p['c']:.5f}", f"{p['w']*1000:.2f}", f"{p['a']:.2f}", f"{p['area']:.2f}", f"{p['f']:.3f}"])
                    else:
                        row.extend([f"{p['c']:.2f}", f"{p['w']:.2f}", f"{p['a']:.2f}", f"{p['area']:.2f}", f"{p['f']:.3f}"])
                
                if num >= 2:
                    if unit == 'eV':
                        row.append(f"{(peaks[0]['c']-peaks[1]['c'])*1000:.2f}")
                    else:
                        row.append(f"{peaks[1]['c']-peaks[0]['c']:.2f}")
                        
                row.extend([f"{bg:.2f}", f"{r2:.4f}", "Success"])
                results.append(row)
                success_count += 1
                
                self.x_data, self.intensity = e_x, i_y
                plot_title = f"Batch Fit: {filename}"
                if power_val is not None: plot_title += f" (Power: {power_val})"
                
                self.plot_results(popt, is_preview=False, custom_title=plot_title, r2_val=r2)
                self.root.update()
                self.fig.savefig(os.path.join(plot_folder, f"{os.path.splitext(filename)[0]}_fit.png"), dpi=150, bbox_inches='tight')
                
            except Exception as e:
                err_row = [filename, power_str] + [""] * (num*5 + (1 if num>=2 else 0)) + [f"{0.0}", f"Error: {str(e)}"]
                results.append(err_row)
                
        try:
            with open(save_path, 'w', encoding='utf-8-sig') as f:
                header = ["Filename", "Power"]
                for i in range(num):
                    if unit == 'eV':
                        header.extend([f"P{i+1}_Energy(eV)", f"P{i+1}_FWHM(meV)", f"P{i+1}_Amp", f"P{i+1}_Area", f"P{i+1}_LorFrac"])
                    else:
                        header.extend([f"P{i+1}_Wave(nm)", f"P{i+1}_FWHM(nm)", f"P{i+1}_Amp", f"P{i+1}_Area", f"P{i+1}_LorFrac"])
                if num >= 2:
                    header.append("Binding_Energy(meV)" if unit == 'eV' else "Shift(nm)")
                
                header.extend(["Background", "R_Squared", "Status"])
                f.write(",".join(header) + "\n")
                for r in results: f.write(",".join(r) + "\n")
            
            slope_msg = ""
            if self.var_calc_slope.get() and len(slope_data['P']) > 1:
                P = np.array(slope_data['P'])
                logP = np.log10(P)
                
                fig_slope = Figure(figsize=(7, 6), dpi=120)
                ax_slope = fig_slope.add_subplot(111)
                
                slope_msg = "\n\n[斜率計算完成]"
                markers = ['bo', 'gs', 'r^']
                lines = ['b-', 'g-', 'r-']
                
                for i in range(num):
                    logA = np.log10(np.array(slope_data['A'][i]))
                    slope, intercept = np.polyfit(logP, logA, 1)
                    r2_slope = np.corrcoef(logP, logA)[0, 1]**2
                    
                    ax_slope.plot(logP, logA, markers[i], label=f'{PEAK_NAMES[i]} Area')
                    ax_slope.plot(logP, slope * logP + intercept, lines[i], label=f'Fit {PEAK_SHORT[i]}: α={slope:.2f}, R²={r2_slope:.2f}')
                    slope_msg += f"\n{PEAK_SHORT[i]} 峰斜率: {slope:.2f}"
                
                ax_slope.set_xlabel('Log(Power)')
                ax_slope.set_ylabel('Log(Area)')
                ax_slope.set_title(f'Power-Dependent Emission ({num} Peaks)')
                ax_slope.legend()
                ax_slope.grid(True, linestyle=':', alpha=0.6)
                fig_slope.savefig(os.path.join(plot_folder, "Power_Dependent_Slope_Fit.png"), bbox_inches='tight')

            messagebox.showinfo("批次處理完成", f"成功處理 {success_count}/{total_files} 個檔案。\n總表與圖檔已儲存！{slope_msg}")
            self.log_result(f"批次處理完成！{slope_msg}")
            
        except Exception as e:
            messagebox.showerror("存檔失敗", f"寫入總表時發生錯誤:\n{str(e)}")

    def plot_results(self, params, is_preview=False, custom_title=None, r2_val=None):
        self.last_plot_params = params
        self.last_is_preview = is_preview
        self.last_custom_title = custom_title
        self.last_r2_val = r2_val
        
        unit = self.var_unit.get()
        peaks, bg = extract_params(params, unit)
        self.ax.clear()
        
        if self.var_show_raw.get():
            # ⭐ 原始數據繪製改為線條 ('k-')
            self.ax.plot(self.x_data, self.intensity, 'k-', label='Raw Data', linewidth=1.5)
        
        x_fit = np.linspace(min(self.x_data), max(self.x_data), 1000)
        fit_total = np.full_like(x_fit, bg, dtype=np.float64)
        
        show_peaks = [self.var_show_p1.get(), self.var_show_p2.get(), self.var_show_p3.get()]
        
        for i, p in enumerate(peaks):
            fit_p = pseudo_voigt(x_fit, p['a'], p['c'], p['w'], p['f'])
            fit_total += fit_p
            if show_peaks[i]:
                if is_preview:
                    self.ax.fill_between(x_fit, fit_p + bg, bg, color=COLORS[i], alpha=0.1)
                else:
                    self.ax.fill_between(x_fit, fit_p + bg, bg, color=COLORS[i], alpha=0.3, label=PEAK_NAMES[i])
                
        if self.var_show_fit.get():
            line_style = 'r--' if is_preview else 'r-'
            label_text = 'Manual Guess' if is_preview else 'Optimized Fit'
            self.ax.plot(x_fit, fit_total, line_style, label=label_text, linewidth=2)
            
        if self.var_show_bg.get():
            self.ax.plot(x_fit, np.full_like(x_fit, bg), 'gray', linestyle='--', label='Background')
        
        if unit == 'eV':
            self.ax.set_xlabel("Energy (eV)", fontsize=12)
        else:
            self.ax.set_xlabel("Wavelength (nm)", fontsize=12)
            
        self.ax.set_ylabel("PL Intensity (a.u.)", fontsize=12)
        
        if self.var_show_info.get():
            formula_str = "Model: " + " + ".join(["Pseudo-Voigt"] * len(peaks)) + " + Const BG"
            
            peak_info_list = []
            for i, p in enumerate(peaks):
                if unit == 'eV':
                    peak_info = f"{PEAK_SHORT[i]} peak = {p['c']:.4f} eV\n{PEAK_SHORT[i]} peak FWHM = {p['w']*1000:.1f} meV"
                else:
                    peak_info = f"{PEAK_SHORT[i]} peak = {p['c']:.2f} nm\n{PEAK_SHORT[i]} peak FWHM = {p['w']:.2f} nm"
                peak_info_list.append(peak_info)
            peak_str = "\n".join(peak_info_list)
            
            info_str = f"{formula_str}\n------------------\n{peak_str}"
            
            if r2_val is not None:
                info_str += f"\n------------------\nR^2 = {r2_val:.4f}"
                
            self.ax.text(0.02, 0.95, info_str, transform=self.ax.transAxes, fontsize=10,
                         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
        
        if custom_title: self.ax.set_title(custom_title, fontsize=14)
        elif is_preview: self.ax.set_title(f"Preview mode ({len(peaks)} Peaks)", fontsize=14)
        else: self.ax.set_title(f"Spectral Fitting ({len(peaks)} Peaks)", fontsize=14)
        
        # ⭐ 套用自訂或自動的 X 軸顯示範圍
        if self.x_data is not None:
            try:
                x_min = float(self.ent_x_min.get())
                x_max = float(self.ent_x_max.get())
                self.ax.set_xlim(x_min, x_max)
            except ValueError:
                span = 0.05 if unit == 'eV' else 20
                self.ax.set_xlim(np.min(self.x_data) - span, np.max(self.x_data) + span)
            
        handles, labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(loc='upper right')
        self.canvas.draw()

    def log_result(self, message):
        self.txt_result.config(state=tk.NORMAL)
        self.txt_result.delete(1.0, tk.END)
        self.txt_result.insert(tk.END, message)
        self.txt_result.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = SpectralFitterApp(root)
    root.attributes('-topmost', True)
    root.update()
    root.attributes('-topmost', False)
    root.mainloop()