# 只改 metadata，訓練後能直接部署嗎？

[重現實驗和報告圖表](docs/reproduce.md) 包含從已保存的數據重建結果、重跑分組訓練與驗證輸出格式的指令。

[後續實驗：分組、訓練與部署](results/grouping/EXPERIMENTS.md) 包含三個任務的設定、分組索引和結果核對方式。

在 Qwen2.5-1.5B 的一個 2-bit checkpoint 上，原本能答對 98 題。把學到的 offset (μ) 投影到整數 zero-point 後，128 題全部答錯。讓自訂 Triton kernel 讀取 FP16 zero-point，則答對 97 題。

這個差異會影響 E6 的驗收方式。即使推論時不用 LoRA branch，仍要確認執行環境能讀取訓練產生的數值。建議分開報告「能否使用現有 kernel」和「轉換後保留多少準確率」。

## E1  固定 integer codes 能學到多少？

先前進度報告的兩組 4-bit g64 完整測試如下。每個訓練方法跑一個 epoch，列出 seeds 42、43、44 的平均準確率與樣本標準差。Frozen 只測一次。

| 方法 | Qwen2.5-1.5B / ViGGO strict (1,083 題) | Qwen3-1.7B / GSM8K numeric (1,319 題) |
|---|---:|---:|
| Frozen GPTQ | 0.00% | 70.74% |
| Tuned LoTA | 40.32 ± 2.42% | 58.30 ± 1.52% |
| 只調 offset | 85.32 ± 2.51% | 62.52 ± 0.49% |
| 只調 scale | 82.76 ± 2.31% | 64.37 ± 1.44% |

ViGGO 上固定 codes 也能學到輸出格式。GSM8K 上三個訓練方法的數值答對率都低於 frozen。這兩組結果沒有比較 LoRA，無法單獨判定是否達到團隊的 2 個百分點門檻。

[逐次測試結果](results/adaptation.csv) 保留正確題數。每個 seed 先用正確題數除以題數，再跨 seed 平均。GSM8K 的 strict 與 numeric 分開計算。原始 60 組部署設定只完成 35 組，這裡包含其中 20 組。

## E3  多改 10 萬個 codes 值得嗎？

以下 E3 和 E6 共用 Qwen2.5-1.5B-Instruct、2-bit g64、ViGGO、seed 42。用 validation 前 64 題分配修改位置，在第 65 至 192 題評估 strict accuracy。每組用相同的 5,103 筆訓練資料學習 μ 一個 epoch，learning rate 為 0.008。

| 修改方式 | 答對題數 | 相較只調 μ | 額外 code patch |
|---|---:|---:|---:|
| 只調 μ | 92/128 | 基準 | 0 bytes |
| 按各層量化誤差分配 (damage) | 98/128 | +6 題 | 500,044 bytes |
| 優先降低重建誤差 (marginal) | 70/128 | -22 題 | 500,044 bytes |

Damage 新答對 21 題，也失去 15 題。配對的 exact McNemar 檢定 p = 0.405，只有一個 seed，無法確認穩定提升。另試過 task gradient 排序，也未確認穩定收益。建議把 [E3 結果](results/allocation.csv) 當作補充分析。

## E6  同一個 checkpoint 換格式後發生什麼事？

原本的計算是 `s × (q - z + μ)`。固定 scale 和 codes 時，可以把 offset 寫成 `z' = z - μ`。當 μ 有小數，整數 zero-point 就會有表示誤差。這次 damage checkpoint 的所有 μ 絕對值都小於 0.5，單純四捨五入會消除全部 offset。我們也讓 scale 一起調整，結果如下。

| Checkpoint | 原始 μ | 整數 zero-point + scale 投影 | FP16 zero-point |
|---|---:|---:|---:|
| 只調 μ | 92/128 | 未測 | 92/128 |
| Damage + μ | 98/128 | 0/128 | 97/128 |
| Marginal + μ | 70/128 | 未測 | 70/128 |

自訂 kernel 保留 packed weights，不掛額外 offset hook。Damage 的 FP16 metadata 為 40,964,840 bytes，加上 code patch 共 41,464,884 bytes，不含共用 base。前四題的 logits 相對 L2 誤差為 4.08%。答對題數接近仍可能產生不同輸出。[部署結果](results/deployment.csv) 包含移除 μ 的對照組和誤差。

這是同一批 validation 題目的格式驗證。尚未實測三個 task 間的切換，也未驗證其他 kernel。舊版 GPTQModel 和團隊的 msuff 使用不同量化流程，請分開呈現分數。

## 執行與核對

在本目錄使用 Linux、Python 3.10 和 uv。測試環境為 RTX 4070 Ti、PyTorch 2.6、Triton 3.2。CUDA 測試在無 GPU 時跳過。未驗證 RTX 5090 或 H100。此目錄的套件不應安裝到正在執行訓練的 msuff 環境。

```sh
uv sync --python 3.10
uv run ruff check .
uv run ruff format --check .
uv run pyrefly check
uv run pytest -q
```

- E3 使用 `allocation.scoring.score_layer` 計算每組的候選位置，權重排列為 [input, output]。用 `select_flips` 選擇 damage、marginal、uniform 或 random，再以 `allocation.patch.pack_patch` 編碼。解碼需要對應 base 的 SHA-256 及每層權重數量。每筆記錄為 4 bytes 位置及 1 byte 方向，另有 44 bytes header。
- E6 需要單一檔案、int32 packed 的 2 或 4-bit GPTQ checkpoint。輸入目錄需有 config.json、quantize_config.json、model.safetensors 及 lota_zero_offsets.safetensors。以下範例的 SOURCE 指向含 offsets 的 checkpoint，輸出路徑需尚未存在。

```sh
uv run python -m lota_experiments.deployment.metadata --source "$SOURCE" --out zeros.safetensors
uv run python -m lota_experiments.deployment.native --source "$SOURCE" --out projected --device cuda
uv run python -m lota_experiments.deployment.replay --source "$SOURCE" --payload projected/metadata.safetensors --out replayed
```

FP16 路徑以 `metadata.install(model, base, payload, layer_type)` 替換已載入的 GPTQ 層。傳入相符的 base 目錄、zeros.safetensors 路徑和實際量化層類別。模型必須對應同一份 base，且沒有 adapter 或 forward hook。整數路徑可比對 projected/merged 和 replayed 的模型張量。

此套件提供 allocation、格式轉換和 kernel 測試。歷史訓練環境另見[重現說明](docs/reproduce.md)。模型和資料集需另行下載。原始紀錄對照如下，括號為來源 JSON 的 SHA-256 前 12 碼。

| 結果 | 原始研究分支與檔案 |
|---|---|
| E1 | research/novelty-check · novelty_final/results.json (28a71c6bf368) |
| E3 | research/codeflip-allocation · q25_viggo_int2_retrained_b100k_verified/summary.json (b53c96c99d55) |
| E6 整數 | research/native-patch · q25_viggo_int2_damage_eval/summary.json (1ee1522d0b3d) |
| E6 浮點 | research/float-metadata-deployment · float_metadata/comparison.json (46c6f5120bfa) |
