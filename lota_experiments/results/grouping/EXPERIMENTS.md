# 分組、短程訓練與部署實驗索引

這份索引接續 PR #1。所有路徑都相對於本目錄。從 [README](README.md) 查看超參數、資料切分、程式用法和 msuff 接法。想換搜尋方法可以先改 [search.py](../../src/lota_experiments/grouping/search.py)，想換 rank 預算則看 [rank.py](../../src/lota_experiments/grouping/rank.py)。

**主要發現**　依任務重新分組，提高了初始梯度涵蓋率。實際微調時，K-means 在 GSM8K 多答對 7 題，ViGGO 和 BoolQ 分別少答對 11 和 4 題。搜尋 rank 也沒有帶來穩定的答對率提升。

## 做過哪些實驗？

| ID | 問題及設定 | 結果與限制 | 檔案 |
|---|---|---|---|
| P1 | 凍結 Qwen3-1.7B，2/4-bit g64，ViGGO 和 GSM8K。每種設定用三批不同題目，各 32 題搜尋、32 題評估 | 原始、K-means、退火的平均梯度涵蓋率依序為 1.80%、48.95%、30.09%。此處可重算評估集最佳投影係數 | [probe.csv](probe.csv) |
| P2 | 在 P1 固定搜尋時的分組和係數，以 hook 做暫時的 forward 擾動 | 主要幅度下，K-means 和退火都有 12/12 組 CE 比原始分組低。幅度縮小為四分之一後，只有 7/12、8/12 | [probe.csv](probe.csv) |
| T1 | ViGGO 初次生成，原始、隨機、K-means、退火 | 各答對 104、95、76、89 題。K-means 選錯函式 34 題，原始只錯 2 題 | [diagnosis.csv](diagnosis.csv) |
| D1 | 重建 T1 第一個 batch 的更新，對照對角近似、實際輸入和完整分組二階矩 | 同學習率下，K-means 和退火對選定矩陣的局部輸出影響約為原始的 3.03、2.74 倍。尚未證明這是掉分原因 | [diagnosis.csv](diagnosis.csv) |
| T2 | ViGGO 三種分組各比較有無 RMS 縮放 | 另取 128 題作主要比較。三種方法在這批題上縮放後都少答對。T1 的 128 題另做重播，不計為額外訓練 | [matches.csv](matches.csv) |
| T3 | GSM8K、BoolQ 分別以自己的梯度分組，三種方法各訓練一次，另測 frozen base | GSM8K 的 K-means 修正 17 題、新錯 10 題。BoolQ 仍以原始分組答對最多 | [runs.csv](runs.csv) |
| S1 | 三任務各三批搜尋，比較群組大小、成員重複性與亂數的影響 | K-means 同任務與跨任務的平均 ARI 為 0.479 和 0.060。退火固定資料只換亂數時 ARI 也只有 0.046 | [structure.csv](structure.csv) · [stability.csv](stability.csv) |
| S2 | 用另一個任務的分組來投影當前任務的梯度，另比較依 activation 強度與梯度主方向排序 | 同任務涵蓋率較高。方向排序在 9 個配對中都比退火高、比 K-means 低。沒有訓練排序版 adapter | [transfer.csv](transfer.csv) · [capture.csv](capture.csv) |
| R1 | 各矩陣先搜尋三種 rank，再固定總 offset 數搜尋配置，與動態規劃核對 | 三個任務的涵蓋率提高約 1.2 至 1.6 個百分點。前層分配較多的簡單規則接近最佳配置，但偏好會隨評分方式改變 | [rank_options.csv](rank_options.csv) · [rank_controls.csv](rank_controls.csv) |
| T4 | GSM8K 另取剩下 118 題，比較原始、固定 rank 退火、可變 rank 退火 | 分別答對 72、73、69 題。可變 rank 相對固定 rank 修正 8 題、新錯 12 題 | [matches.csv](matches.csv) |
| K1 | 實作雙分組 Triton kernel，先與單層參考計算比對，再接入 GPTQModel | 單層 8 個設定最大相對 L2 誤差 0.013%。全模型替換 21 個 linear 後仍有數值差異。未測速度 | [integration.csv](integration.csv) · [程式](../../src/lota_experiments/grouping/integration.py) |

## 怎麼對上 19 次訓練？

下表每個 run 都是單一 seed 42、32 步。各組的共同參數與評分方式見 [README](README.md)。[runs.csv](runs.csv) 每列是一個 run，[matches.csv](matches.csv) 每列是同一題在不同方法下的 0/1 結果，空白表示未測。

| ID | task 鍵 | 次數 | 評估列與備註 |
|---|---|---:|---|
| T1 | viggo_pilot | 4 | ViGGO validation 最後 128 題，生成 batch 4。random 為每層原始 ID 的隨機排列 |
| T2 | viggo | 6 | ViGGO validation 第 384 至 511 列，生成 batch 16。三組無縮放和三組 RMS |
| T3 | gsm8k、boolq | 6 | 各 3 次，每個任務各 128 題。base 為額外推論 |
| T4 | gsm8k_rank | 3 | 與 T3 的評估、monitor 均不重複。T3 和 T4 的答對數不可直接比較 |

`splits.json` 提供各 run 的資料列索引。P1 的三批抽題共用於兩個位元設定。S2 在各任務固定一批評估梯度，輪流套用三批搜尋得到的 maps。P1 和 S2 的樣本配對方式不同。梯度比較使用診斷用訓練列，未碰正式測試集。只有第一批搜尋結果用於 T1 至 T4；其餘分組以統計摘要保留。

## 診斷與程式邊界

- **投影與 CE**　P1 的涵蓋率先加總 21 個矩陣的投影能量再除以完整能量。P2 的共同擾動半徑為 fraction × 搜尋 CE / 該組方法的最大搜尋方向範數。fraction 為 0.02、0.005。正的 drop_vs_original 代表改善，區間來自每批題目 10,000 次配對 bootstrap。rank1 為局部奇異方向，shuffled 保留 K-means 每組大小後重排成員。
- **輸出尺度**　[diagnostics.py](../../src/lota_experiments/grouping/diagnostics.py) 的 projected_offsets 回傳物理單位的負梯度投影。output_diagnostic 回傳對角近似與固定 activation 的實際局部輸出 RMS 範數。D1 的 output_ratio 用第一步 AdamW 的預計更新，rms_ratio 則針對梯度投影方向。兩者不可互換。
- **能否直接合併**　固定原始 codes、scale 和分組時，只改浮點 zero-point 能表示任意新 offset 的充要條件是原始組內每欄都選到同一個新組。因為原始組只有一個共同位移，反過來也能將共同位移除以 scale 後併入 zero-point。組數不變時只能重新編號。can_fold 檢查此條件。整數 zero-point 另有值域與精度限制。
- **部署驗證**　PR #1 的單一分組格式使用浮點 zero-point。這次的 [kernel.py](../../src/lota_experiments/grouping/kernel.py) 分開查兩份索引，並在解碼後加上物理 offset。單層測試使用 block 13 q_proj、2/4-bit、FP16/BF16、1 或 19 列隨機輸入。全模型用 ViGGO 第一批 K-means 的投影方向，逐層縮放到最大絕對值 0.001。只測一句 10-token 輸入，logits 相對 L2 誤差為 8.21% 和 1.21%。移除後還原原始輸出。這只驗證接入，不保證數值等價或提速。
- **接入方式**　對已載入、轉為 runtime v2、沒有 adapter 或 hook 的 GPTQModel Torch 層，使用 `with temporary_layers(model.eval(), patches, bits):`。patches 是層名稱到 `(ids, physical_offsets)` 的字典。前者長度為輸入寬度，後者形狀為 [groups, outputs]。離開區塊會復原。這個介面不適用於 msuff.QLinear；其訓練接法見 [README](README.md#使用現成分組)。

本目錄涵蓋兩次 PR 之間的分組實驗。前一輪 LoTA ablation、code flips 和原始匯出驗證見[上一份說明](../../README.md)。本次沒有對重新分組後的模型做 forgetting 實驗，也沒有重跑其他組員的 R0 或 X6。
