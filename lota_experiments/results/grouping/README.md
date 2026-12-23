# 讓不同任務自己選分組，會多答對幾題？

[完整實驗索引](EXPERIMENTS.md) 整理了兩次 PR 之間的實驗、19 次訓練和部署驗證。

我們保留同一份 4-bit GPTQ base，只改哪些輸入欄位共用 offset。K-means 在 GSM8K 多答對 7 題，在 ViGGO 和 BoolQ 分別少答對 11 和 4 題。這輪沒有一種分組穩定勝出。

想改實驗可以從[使用現成分組](#使用現成分組)開始。想核對數字，先跑 [replay.py](replay.py)。

## 先核對結果

在 `lota_experiments/` 執行以下指令。只需 CPU，第一次執行 uv 可能會下載 NumPy 和 pandas。

```bash
PYTHONPATH=src uv run --no-project --python 3.10 --with numpy==2.1.3 --with pandas==2.3.3 python results/grouping/replay.py
```

程式會核對分組形狀、重跑外層 rank 分配、用動態規劃檢查候選集合的最佳值，再從逐題對錯計算答對數及雙尾 exact McNemar 檢定。要重新訓練，請參考[訓練與資料準備](../../docs/reproduce.md)。

### 固定 rank，每個任務各自搜尋

每列都在相同的 128 題上比較，數字是答對題數。三個任務各有自己的分組。

| 任務 | 原始分組 | K-means | 模擬退火 | 未微調 |
|---|---:|---:|---:|---:|
| ViGGO | 84 | 73 | 81 | 未測 |
| GSM8K | 76 | 83 | 77 | 78 |
| BoolQ | 110 | 106 | 108 | 104 |

- GSM8K 的 K-means 讓 17 題從錯變對，也讓 10 題從對變錯 (p = 0.248)。要求 `####` 和正確答案時，原始分組、K-means、退火分別答對 76、82、76 題。未微調模型有 58 題達到生成上限，只有 6 題產生標記。
- ViGGO 另做 RMS 對照。用 32 題估計每組輸入加總後的 RMS，將該層原始各組 RMS 的均方根除以目前這組的 RMS，乘到它的 offset 單位上。只縮放選定的 21 個矩陣。三種分組依序答對 53、59、56 題，都低於未縮放版本。
- BoolQ 有 11 題雖然問題不同，文章卻也出現在訓練集。排除後依序答對 100、97、98 題 (共 117 題)。此資料切分曾用於別的模型。

### 放寬 rank，維持相同 offset 參數總數

另取 GSM8K 剩下的 118 題，重新訓練三組。原始分組答對 72 題，固定 rank 退火 73 題，可變 rank 退火 69 題。後者比固定 rank 多答對 8 題、失去 12 題 (p = 0.503)。不要將這批和上面 128 題直接比較。

三個任務在搜尋時都把第 25 層的 rank 減半，分給第 2 和第 13 層。搜尋看的是加總梯度能量，第 2 層就占約九成。改成每個矩陣等權重後，偏好會改變。這些結果來自一次短程訓練，還無法判斷完整收斂後的表現或遺忘程度。

## 實驗設定

| 項目 | 設定 |
|---|---|
| Base | Qwen3-1.7B，non-thinking，asymmetric GPTQ 4-bit，act-order，g64。原始分組用 checkpoint 的 g_idx |
| 更新位置 | 196 個 linear 都訓練 offset。只有 blocks 2、13、25 (從 0 算起) 的 q/k/v/o/gate/up/down 共 21 個矩陣可重新分組 |
| Adapter | 每組輸入直接相加，乘上從零開始學的係數。每個 output 的單位是原始 scales 跨組平均。全模型 22,020,096 個 offset |
| 訓練 | 同任務各方法共用 1,024 題和順序，含搜尋的 32 題。seed 42，AdamW，weight decay 0，clip 0.3，固定 32 steps，microbatch 4，累積 8，無額外 warmup |
| LR | ViGGO 0.03、GSM8K 0.008、BoolQ 0.003。任務內相同，未為每個分組另外調參 |
| 選模 | 每 8 步記錄 monitor CE，全部採第 32 步。沒有使用正式 test split |
| 推論 | ViGGO / GSM8K 用 greedy decoding，batch 16，最多 128 / 256 new tokens。BoolQ 比較 Yes / No 下一個 token |
| 環境 | Python 3.10、PyTorch 2.6、Transformers 4.51.3、GPTQModel 65136db (LoTA patch)，BF16，FlashAttention 2。快取解碼後的權重，訓練與評估都透過 hook 加 offset |

[資料索引](splits.json) 以零為起點，train 是打亂前的子集，實際訓練順序用 `torch.randperm(1024, generator=torch.Generator().manual_seed(42))`。ViGGO 用 GEM/viggo 的 train 與 validation，評估列為 [384,512)，比對函式與排序後的屬性。GSM8K 先把 train 以 seed 42、5% 切出 validation，train 索引相對剩下的 7,099 題，評估取最後數字。BoolQ 索引相對原始 9,427 題 training split，各集合平衡。ViGGO 和 GSM8K 搜尋時多一個空的 system message，微調用 user-only chat。不同 tokenizer 與資料版本會影響對齊，請用相同版本或在自己的 base 重搜。

## 分組和 rank 怎麼選

對一個輸出寬度 m、輸入寬度 n 的線性層，更新寫成 ΔW = BA。A 是 G × n 的 binary matrix，每欄只屬於一組，每組非空，故 rank(A) = G。rank(BA) 可能更低。初始 G = n / 64，down_proj 為 96，其他為 32。

1. 取 32 筆 training prompts，凍結 base，計算 response-token 平均 CE 對實際權重的梯度。程式的 grad 採 [input, output]，即輸入轉置乘輸出梯度。h 是所有非 padding tokens 的逐欄輸入平方平均，下限為 h 平均的 1e-6 倍再加 1e-20。
2. 每組分數為「組內梯度向量加總的平方範數」除以「組內 h 的總和」。以各組分數加總為目標。加權 K-means 對 grad / h 分群，權重為 h，最多 10 輪。退火做 20,000 次交換或移動提案，每組至少 8 欄。兩者從原始分組開始，保留搜尋指標不退步的解。各矩陣 seed 為 7301 加上完整名稱按字典序排列的索引。
3. 可變 rank 的候選為 G/2、G、3G/2。其他 rank 先按原始 group ID 穩定排序再等分，各自跑相同退火。外層從固定 G 開始，每次選五個矩陣，在總成本 ΣmG 不變下換配置，seed 7301，30,000 次提案。這是兩階段搜尋，只有在已算好的候選集合內核對最優值。
4. [梯度涵蓋率](capture.csv) 是固定分組後，用獨立 32 題重新求最佳投影係數，對三批分組取平均。direction 是沿主要梯度方向排序後每 64 欄切一組，amplitude 是按 h 排序。兩者都沒跑微調。[分組相似度](stability.csv) 使用 adjusted Rand index，分開比較同任務換題、跨任務和固定輸入只換亂數。這兩份資料是摘要。
5. [分配候選](rank_options.csv) 只用第一批。fit 是搜尋分數，held_fit 僅供事後診斷。21 個矩陣合計 2,359,296 個 offset。若用固定寬度打包索引，固定與可變 rank 分別另需 39,168 和 39,680 bytes，不含檔頭。參數量相同不代表搜尋成本相同。

## 使用現成分組

[maps.npz](maps.npz) 只存 uint8 欄位分組 ID。讀取時用 `allow_pickle=False`。原始 map 共用 `original/{layer}`，搜尋結果用 `{task}/{method}/{layer}`。task 為 viggo、gsm8k、boolq，method 為 kmeans、anneal、variable。variable 只有 GSM8K 跑過微調。請先確認 checkpoint 與欄位排列。原本的模型檔 SHA-256 是 `87fa2380663c71d36c908d54294271e010ef7067b06e2d1e3efcb9ecfd58cf98`。

以下是在自己的 msuff 實驗中試一層的接法。先用 `method="none"` 建立凍結模型，從 `M.qlinears(model)` 取得對應 layer，再執行下列片段。讓 `lota_experiments/src` 在 Python 的 import path 即可，不必更換 msuff 環境。

```python
import numpy as np
import torch
from lota_experiments.grouping.offset import GroupOffset

with np.load("results/grouping/maps.npz", allow_pickle=False) as maps:
    ids = torch.from_numpy(maps[f"gsm8k/anneal/{layer.name}"]).long()

if ids.numel() != layer.in_features:
    raise ValueError(layer.name)

adapter = GroupOffset(ids, layer.scale.float().mean(dim=1))
handle = layer.register_forward_hook(adapter.add)
optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.008, weight_decay=0)
```

測完呼叫 `handle.remove()`。adapter 在模型外，需自行管理 optimizer、儲存 μ 和分組。msuff 的 trainable_state、patch_stats 和 native_metadata 不會自動處理此 hook。msuff 預設連續分組和本次 act-order base 有差異，移植實驗請在同一份 base 建立自己的原始分組對照。不要同時開啟內建 μ 或 LoRA。

若要自己搜尋，從 [search.py](../../src/lota_experiments/grouping/search.py) 的 `search(grad, h, original, seed)` 開始，original 是長度 n 的連續編號向量。用 `projection_energy` 計算分數，或用 `direction_groups` 直接排序。[rank.py](../../src/lota_experiments/grouping/rank.py) 的 `allocate` 接受每個矩陣原始參數成本的一半及三個候選分數，回傳 -1、0、1，分別代表半份、原本和 1.5 倍的 rank。

以下範例的 grad 和 h 是同一層的梯度與輸入二階矩，original 是該層的原始欄位群組。搜尋以後只取分組，B 從零開始訓練。若換成 msuff 的連續分組，請用 `np.arange(layer.in_features) // layer.gs` 建立自己的 original。

```python
from lota_experiments.grouping.rank import repartition
from lota_experiments.grouping.search import direction_groups, projection_energy, search

maps = search(grad, h, original, seed=7301)
ordered = direction_groups(grad, h, group_size=64)
rank = len(np.unique(original))
for size in (rank // 2, rank, 3 * rank // 2):
    start = repartition(original, size)
    ids = search(grad, h, start, seed=7301)["anneal"]
    print(size, projection_energy(grad, h, ids))
```

訓練後若分組跨越原始量化群組，通常無法直接改一個 zero-point 就得到同樣的權重。[雙分組 Triton 原型](../../src/lota_experiments/grouping/kernel.py) 可以分別讀取 base 和 patch 的索引。它接受 int32 packed 權重和 FP16 offsets，僅供 2/4-bit 推論測試。本頁所有答對數都來自 hook 路徑。

[逐次設定](runs.csv) 與 [逐題對錯](matches.csv) 可以配對核對。空白欄表示未測。gsm8k_rank 的 fixed 和 variable 採不同 rank 配置，使用同一批新題。RMS 對照和未微調結果請分開看。
