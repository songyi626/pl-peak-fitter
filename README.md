# 量子點光譜擬合分析工具 · PL Peak Fitter

以 Pseudo-Voigt 多峰模型擬合量子點 PL 光譜（激子 X、雙激子 XX、第三峰 P3），支援互動選點、背景扣除、批次擬合與功率相依斜率分析。

**🌐 線上版（免安裝）：https://songyi626.github.io/pl-peak-fitter/**

網頁版在瀏覽器中以 [Pyodide](https://pyodide.org) 執行 NumPy／SciPy，擬合核心與桌面版使用同一套 `scipy.optimize.curve_fit` 演算法，結果一致。所有檔案只在本機瀏覽器處理，不會上傳到任何伺服器。

## 功能

- **X 軸單位**：能量 (eV，由 1240/λ 換算) 或波長 (nm)
- **1 / 2 / 3 峰擬合**：每個峰可選 Pseudo-Voigt、純高斯或純洛倫茲；位置、寬度可個別鎖定
- **XX 結合能約束**：雙激子位置以「X 峰位置 ± 結合能」參數化，可設定結合能（或波長位移）上下限
- **📍 互動選點**：按下按鈕後在圖上點擊，自動填入峰位置並顯示預覽
- **背景扣除**：最小值、手動常數、或匯入背景光譜（自動內插）
- **單筆匯出**：擬合曲線 CSV、文字報告、PNG 圖（打包為 .zip）
- **批次處理**：一次選多個檔案，自動從檔名擷取功率（取檔名中最後一個數字，例如 `QD_power_2.5uW.txt` → 2.5），輸出總表 CSV、每個檔案的擬合圖，以及 log(Area)–log(Power) 斜率圖

## 資料格式

純文字兩欄：第一欄為**波長 (nm)**，第二欄為強度；以空白、Tab 或逗號分隔皆可。可按網頁上的「載入範例光譜」試用（`sample/example_spectrum.txt`）。

## 模型

$$
I(x) = \sum_i \left[(1-\eta_i)\,A_i\,e^{-\frac{(x-c_i)^2}{2\sigma_i^2}} + \eta_i\,\frac{A_i}{1+\left(\frac{x-c_i}{w_i/2}\right)^2}\right] + B,
\qquad \sigma_i = \frac{w_i}{2\sqrt{2\ln 2}}
$$

其中 $w_i$ 為 FWHM、$\eta_i$ 為洛倫茲佔比、$B$ 為常數背景；峰面積以解析式計算。

## 檔案結構

| 檔案 | 說明 |
|---|---|
| `index.html` | 網頁版介面（Plotly 繪圖、JSZip 打包匯出） |
| `fitter.py` | 擬合核心，由 Pyodide 在瀏覽器中執行 |
| `desktop/spectral_fitter.py` | 原始 Tkinter 桌面版 |
| `sample/` | 範例光譜 |

## 桌面版

```bash
pip install numpy scipy matplotlib
python desktop/spectral_fitter.py
```

## 本機執行網頁版

瀏覽器不允許直接以 `file://` 讀取 `fitter.py`，請在專案資料夾啟動簡易伺服器：

```bash
python -m http.server 8000
# 開啟 http://localhost:8000
```

## License

MIT © Song-Yi Chan
