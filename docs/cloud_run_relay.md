# 完整實驗：9 段 2 小時 VM 接力

Cot 已於 2026-10-26 看過試跑回報後同意執行完整實驗。本文件是接力程序。
規則仍以 `google VM/CLAUDE.md` 為準；**`--max-run-duration=2h` 不准拿掉也不准延長**。

## 1. 為什麼要接力，以及為什麼是 9 段

完整實驗 400 個組合（2 切分 × 5 重複 × 5 folds × 8 家族），依 L4 實測為 **14.3 小時**。
單台 VM 2 小時就會連開機磁碟一起被刪除，所以必須分段。

| 項目 | 值 |
|---|---|
| 每台硬上限 | 120 分 |
| 扣掉環境建置 | −9 分 |
| 扣掉最後推檔與刪機緩衝 | −8 分 |
| **每段可計算時間** | **103 分 = 1.72 小時** |
| **需要段數** | **9**（每段約 44 個組合） |
| 計費 VM 時間 | 16.8 小時 |
| **預估費用** | **US$14.30**（加試跑 US$0.64 共 US$14.94，約預算的 30%） |

9 段是把建置與推檔的固定成本算進去的結果；若只看 14.3 小時除以 2 小時會誤以為 8 段，
但那沒有扣掉每段都要重跑一次的環境建置。

## 2. 核心設計：bucket 就是狀態

每一段都是**全新的 VM，開機磁碟是空的**。所以進度不能留在機器上：

1. 開場先從 bucket 拉前幾段寫好的結果 CSV
2. 用 `--resume` 執行，自動跳過已完成的 (family, fold) 組合
3. 每完成一個組合就 append 進 CSV，每 5 分鐘推一次 bucket
4. `--max-wall-seconds` 讓它在時間到時**跑完當前組合才停**，不會留下半筆資料
5. 結束前再推一次

已驗證跨段不會重複計算：第一段在 3/5 停下，第二段 `--resume` 接續完成 5/5，
`(family, fold)` 無重複。

**每一段都用同一個 `RUN_ID=full-v2-strict`**，因為這是同一次實驗。不要改。

## 3. 缺貨時：無人值守輪詢（建議做法）

L4 在 us-central1 三個 zone 同時缺貨是常態，手動重試很耗人力。`vm/poll_and_run.sh`
會替你輪詢，有貨就自動建機、建環境、跑完一段、推檔、刪機，然後接著下一段，
直到 400 個組合全部完成。

```bash
cd "/Users/wangpeihua/Documents/HLM Claude Science"
bash vm/poll_and_run.sh                      # 一路跑到完成
MAX_LEGS=1 bash vm/poll_and_run.sh           # 只跑一段就停
POLL_MIN=15 MAX_HOURS=48 bash vm/poll_and_run.sh
```

**它會在無人確認的情況下建立計費資源。** 每段一台 g2-standard-8，約 US$0.85/小時、
最多 2 小時；完整實驗約 9 段、合計約 US$14.30。

安全機制。下表每一列都用一支假的 `gcloud`（stub）實際執行過，確認腳本真的發出或真的
不發出 `instances delete`——**不是只看程式碼推論**。stub 驗證的是腳本自己的判斷邏輯；
它無法驗證真實 GCP 的行為，例如 API 實際回傳的錯誤字串是否與樣式相符（quota 那一條
已改為不分大小寫比對，因為實測發現 gcloud 回的是 `Quota` 而非 `QUOTA`）。

第二次實跑（2026-10-28）抓到最嚴重的一個：**gcloud 使用者憑證會過期，而且無法在非互動
執行中提示重新登入**。leg 6 進行到一半權杖失效，`instances describe` 因此回非零，舊的
程式把它讀成「VM 已消失」，清掉 `CURRENT_ZONE` 之後**就不刪機了**——那台機器一直計費到
GCP 自己的 2 小時上限才被兜底刪除。現在三件事分開判斷：訊息含 `not found` 才算真的消失；
含 `reauth`／`credentials` 則主動刪機後停止並要求重新登入；其他失敗則保留機器繼續重試。
啟動前也會先驗證憑證可用，避免建了機器才發現不能用。

第一次實跑抓到兩個 bug，都已修正。**`remaining()` 原本用 pandas 數列數**，而 macOS 的
系統 `python3` 沒有 pandas，所以它永遠回傳 400——「全部完成就停止」的判斷從來不會成立，
跑完 400 個組合後還會繼續開機器。改用標準函式庫的 `csv` 模組（也是正確的讀法，因為
`best_params` 欄位裡的 JSON 充滿逗號）。**輪詢 tmux 的判斷原本只有兩種結果**：
`if ! gcloud compute ssh ... tmux has-session` 分不出「session 結束」與「SSH 本身失敗」，
一次網路抖動就會刪掉還在算的機器。改成由遠端回報明確標記，SSH 失敗則容忍數次，
再拿 bucket 的列數是否仍在增加當作與 SSH 無關的存活訊號——實測 SSH 全斷但列數持續增加時，
刪除次數為 0。

測試過程抓到一個會漏掉計費 VM 的 bug：原本輪詢用的是前景 `sleep 60`，而 bash 在前景
指令執行期間會把 trap 延後到它結束才跑——Ctrl-C 之後刪機最多要等一分鐘，期間若再強制
kill 一次，VM 就留在那裡計費。改成背景 `sleep` 加 `wait`（腳本裡的 `napp`）之後，
中斷到發出刪除指令實測為 0.5 秒。

| 機制 | 行為 |
|---|---|
| 已有 VM 存在 | 拒絕啟動（GPU quota = 1），要你先刪掉 |
| `EXIT`／Ctrl-C／`SIGTERM`／錯誤 | trap 一律刪除 VM，實測延遲 0.5 秒內 |
| `MAX_HOURS` / `MAX_LEGS` | 限制整個campaign的時數與 VM 數量 |
| `ZONE_RESOURCE_POOL_EXHAUSTED` | 視為缺貨，換下一個 zone，三個都缺就睡 `POLL_MIN` 分鐘 |
| quota／權限錯誤 | **立即停止並要求回報 Cot**，不自行繞過（第 7 節守則） |
| 無法辨識的錯誤 | **立即停止**，不猜測、不重試 |
| `POLL_MIN` 下限 2 分鐘 | 防止設成 0 時變成緊迫迴圈狂打 API |
| `setup_vm.sh` 失敗 | 刪除 VM 並停止，不帶著壞掉的環境跑實驗 |
| SSH 輪詢失敗但 bucket 仍在累積結果 | **不刪機**，繼續等（SSH 抖動不等於實驗結束） |
| SSH 輪詢失敗且 bucket 停止累積 | 容忍 `SSH_FAILS_MAX` 次（預設 5，約 5 分鐘）後判定該段結束 |
| 400 個組合全部完成 | 不建立任何機器，直接結束 |
| 啟動時憑證已過期 | **開機前就拒絕**（`gcloud auth print-access-token` 預檢），不會先建機再失敗 |
| 執行中憑證過期 | **主動刪機**後停止並要你重新登入；絕不因為問不到狀態就放著不管 |
| 查詢進度失敗（憑證／網路） | 回報「進度未知」並停止，不會謊稱「400 個都還沒做」 |
| VM 中途消失（到 2 小時） | 視為該段結束，**不對已消失的 VM 下刪除指令**，已推上 bucket 的結果不受影響，接著下一段 |

實驗在 VM 上跑在 tmux 裡，所以 SSH 斷線不會中斷它；腳本每分鐘輪詢 tmux session
是否還在，結束後才刪機。進度紀錄在 `logs/poll_and_run.log`。

需要人工介入的只有兩種情況：quota／權限錯誤，以及無法辨識的錯誤。兩者都會停在原地
並把完整錯誤訊息寫進 log。

## 4. 每一段的操作（手動版，重複 9 次）

```bash
# --- 筆電 ---
export ZONE=us-central1-b          # 缺貨時可改 -a 或 -c，見 docs/04 第 2 節
gcloud compute instances create trial-g2 \
  --project=peihua-exp-2026 \
  --zone="${ZONE}" --machine-type=g2-standard-8 \
  --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --maintenance-policy=TERMINATE --boot-disk-size=100GB \
  --metadata=install-nvidia-driver=True \
  --service-account=trial-vm@peihua-exp-2026.iam.gserviceaccount.com \
  --scopes=cloud-platform \
  --max-run-duration=2h --instance-termination-action=DELETE

gcloud compute ssh trial-g2 --zone="${ZONE}"

# --- VM ---
gcloud storage cp gs://peihua-exp-2026-data/input/vm/setup_vm.sh ./setup_vm.sh
bash setup_vm.sh                   # 約 9 分鐘，含 PEP 668 與 torchaudio 的自動處理
tmux new -s hlm
bash ~/hlm/vm/run_full.sh          # 自己算剩餘時間，時間到乾淨收工

# --- 結束時看最後兩行 ---
#   "REMAINING: N combinations"   -> 還要再開一段
#   "ALL COMBINATIONS COMPLETE"   -> 完成，不用再開

# --- 筆電，立刻刪機 ---
gcloud compute instances delete trial-g2 --zone="${ZONE}" --quiet
gcloud compute instances list      # 必須回 Listed 0 items
```

## 5. 隨時查進度（不需要開 VM）

```bash
gcloud storage cp gs://peihua-exp-2026-data/results/full-v2-strict/full-v2-strict.csv /tmp/
python -c "
import pandas as pd
d=pd.read_csv('/tmp/full-v2-strict.csv')
print(f'{len(d)}/400 ({100*len(d)/400:.0f}%)')
print(d.groupby(['family','regime']).size().unstack(fill_value=0))
"
```

## 6. 第 10 段：學習曲線（v2_permissive）

主實驗跑完後再跑，因為它要用主實驗選出的超參數。

**為什麼便宜**：學習曲線**不調參**——每個家族的設定從主實驗的結果凍結下來，刻意不在每個
資料量重新調。否則「資料變多有幫助」會和「資料變多讓調參更容易」混在一起，分不開。
少了每個家族每個 fold 的 120 秒搜尋，雖然訓練量是全尺寸的約 2 倍，總成本反而只有：

| 家族組合 | L4 上的時間 |
|---|---|
| 八個家族全跑 | **0.86 h** |
| 只跑深度四個 | 0.73 h |
| 腳本預設的 RF,LGBM,MLP,GCN | 0.24 h |

一段就跑得完。

**前置**：要先上傳 v2_permissive 的資料（多 107 MB，主要是 96 MB 的 graphs）：

```bash
DATASETS="v2_strict v2_permissive" bash vm/upload_inputs.sh
```

**執行**：不要手打。`vm/run_leg10.sh` 把這一項和下一項的 NCATS 外部驗證包成一段，
由 `poll_and_run.sh` 開機、跑完、刪機（見第 11 節）。

底下是該腳本實際執行的內容，**全部在 VM 上**，列出來只為了讓人看懂它做什麼：

> ⚠️ **這個區塊不能貼進筆電的終端機。** `~/hlm` 是 VM 上的路徑；在 macOS 上它不存在，
> 會得到 `Destination URL must name an existing directory`、
> `cat: ~/hlm/vm/python_path: No such file or directory`，接著因為 `$(cat ...)`
> 展開成空字串而出現 `zsh: permission denied:`。

```bash
# ↓↓ VM 上，不是筆電 ↓↓
gcloud storage cp gs://peihua-exp-2026-data/results/full-v2-strict/full-v2-strict.csv \
    ~/hlm/results/
HLM_ROOT=~/hlm "$(cat ~/hlm/vm/python_path)" src/11_learning_curve.py \
    --tag v2_permissive --families RF,LGBM,SVR,kNN,MLP,GCN,DMPNN,ChemBERTa \
    --folds 5 --params ~/hlm/results/full-v2-strict.csv \
    --out ~/hlm/results/learning_curve_v2_permissive.csv
gcloud storage cp ~/hlm/results/learning_curve_v2_permissive.csv \
    gs://peihua-exp-2026-data/results/full-v2-strict/
```

**一定要給 `--params`。** 省略的話腳本會退回寫死的 DEFAULTS——現在會印出醒目警告，
但仍會跑完，產生一條「某組任意設定隨資料量變化」的曲線，拿去回應審稿人站不住腳。

**要在 Methods 交代的轉移**：超參數調自 v2_strict，曲線跑在 v2_permissive。腳本偵測到
兩者不同時會印出提醒。若要避免這個轉移，就得先在 permissive 上做一次調參，那是另外
13 小時，不值得。

## 7. 第 10 段的第二項：NCATS 外部驗證

和學習曲線同一段跑，**約 2 分鐘**：不調參、不做交叉驗證，每個家族用凍結的設定在全部
訓練資料上重訓一次，再對 894 筆 NCATS 化合物預測一次。

### 本機已完成的準備

`src/12_prepare_ncats.py` 已跑過，特徵也已產生。903 筆原始紀錄走過 protocol v2 的
**同一套** `dissect()` 標準化（Cleanup → LargestFragmentChooser → Uncharger）：

| 步驟 | 準則 | 移除 | 剩餘 |
|---|---|---|---|
| N1 | 無數值半衰期 | 3 | 900 |
| N3 | SMILES 無法解析 | 0 | 900 |
| N4 | 母體片段含金屬 | 0 | 900 |
| N5 | 去電荷後仍帶電 | 1 | 899 |
| N7 | 重複母體合併（取平均） | 0 | 899 |
| N8 | 與 v2_strict 重疊 | 5 | **894** |

其中 **335 筆（37.5%）右設限於 120 分鐘，保留並標記，不丟棄**——丟掉它們等於丟掉
所有穩定化合物，剩下的只測得到不穩定那一半。逐筆移除紀錄在
`results/ncats_removal_log.csv`，漏斗在 `results/ncats_funnel.csv`。

### 這不是一般意義的 external validation

| | 最近鄰 Tanimoto 中位數 | 低於 0.4 |
|---|---|---|
| 我們自己的 random split test fold | 0.776 | 5.3% |
| 我們自己的 scaffold split | 0.689 | 17.6% |
| **NCATS** | **0.288** | **90%** |

NCATS 有 90% 落在適用域外，是另一個化學區域而非「更難的切分」，預測它是**外插**。
分布也偏移：NCATS 中位數 53.9 分鐘對訓練集 29.0 分鐘，而設限那一塊恰好坐落在訓練
目標分布的第 89 百分位。

因此**預期所有家族都會很差**。有意義的問題是家族之間的**排序是否還成立**——深度學習
出了適用域之後，衰退得比傳統 ML 優雅還是更慘。這正面回應 Reviewer 2 的適用域要求。

### 指標不能用 r²

預設參數的煙霧測試已經證實這一點：RF 在未設限子集的 r² 是 **−0.091**、kNN 是
**−0.309**，都比直接猜平均還差；但 Spearman 分別是 +0.297 與 +0.125，AUC 是 0.625
與 0.558。只看 r² 會誤判為「完全失效」，等級指標才看得出訊號存在但微弱。
（這兩組數字僅為流程測試，用的是寫死的預設值，**不可引用**。）

| 層級 | 指標 | 理由 |
|---|---|---|
| 主要 | 全部 894 筆的 Spearman ρ | 等級統計天然吸收設限造成的大量 tie |
| 主要 | 以 120 分鐘為界的 AUC | 把設限當標籤用，而非與之對抗 |
| 次要 | 559 筆未設限子集的 r² / RMSE | 必須註明選擇偏誤 |
| 診斷 | 預測值平均偏移（ln 單位） | 分開「排序正確」與「數值正確」，兩者分離本身即結論 |

### 執行

前置是把 NCATS 的資料與特徵上傳（見第 10 節的完整上傳清單）。這一項由
`vm/run_leg10.sh` 接在學習曲線之後自動執行，同樣**不需要手打**。

> ⚠️ **下面這個區塊也是 VM 上的，不能貼進筆電。** 失敗徵狀同第 6 節。

```bash
# ↓↓ VM 上，不是筆電 ↓↓
HLM_ROOT=~/hlm "$(cat ~/hlm/vm/python_path)" src/13_external_validation.py \
    --train-tag v2_strict --ext-tag ncats \
    --params ~/hlm/results/full-v2-strict.csv
gcloud storage cp ~/hlm/results/external_validation_ncats.csv \
    ~/hlm/results/ext_pred_*.npy \
    gs://peihua-exp-2026-data/results/full-v2-strict/
```

**一定要給 `--params`。** 省略的話會退回寫死的預設值，腳本會印出醒目警告但仍會跑完，
產生不可用於論文的結果。

實作說明：訓練集與外部集串接成單一 Data 物件，索引前段為訓練、後段為 NCATS，所以
`fit_predict` 完全不需修改就能跨資料集預測——沒有新的預測路徑可以寫錯。深度家族需要
early stopping 訊號，固定切 20% 分層切片，八個家族共用同一份，不讓任何家族多拿資料。

## 8. 守則提醒

- 同一時間只能有一台 GPU VM（quota = 1）。**開下一段前一定要先確認前一台已刪除。**
- 不准拿掉或延長 `--max-run-duration`；腳本是繞著這個限制設計的，不是對抗它。
- 不准改機型、GPU 數量或 region。zone 在 a/b/c 之間切換是第 5 節事先授權的，要在回報註明。
- 每段結束都要刪機，不要等 2 小時自動刪除。

## 9. 中斷了怎麼辦

VM 被自動刪除、SSH 斷線、或任何中途失敗都不會損失超過一個組合：結果每完成一個組合就
寫檔，每 5 分鐘推上 bucket。下一段 `--resume` 會自動從 bucket 的狀態接續。
不需要任何手動修補。

## 10. 開跑前的上傳清單

程式與 vm 腳本這次有多項更動（`08_benchmark.py` 新增 `--max-wall-seconds`、新增
`run_full.sh`、`12_prepare_ncats.py`、`13_external_validation.py`、`11_learning_curve.py`
改用中位數 fold 的設定），NCATS 的資料與特徵也是新的。一次推完：

```bash
cd "/Users/wangpeihua/Documents/HLM Claude Science"

# 1. 全部程式與 VM 腳本
gcloud storage cp -r src vm gs://peihua-exp-2026-data/input/

# 2. NCATS 外部集（第 10 段用）
gcloud storage cp data/HLM_ncats.csv data/features_ncats.npz \
    data/graphs_ncats.pkl data/smiles_ncats.csv \
    gs://peihua-exp-2026-data/input/data/

# 3. v2_permissive（學習曲線用，多 107 MB，主要是 96 MB 的 graphs）
DATASETS="v2_strict v2_permissive" bash vm/upload_inputs.sh

# 4. 確認
gcloud storage ls gs://peihua-exp-2026-data/input/data/
```

第 4 步應該看到：v2_strict 五個檔、v2_permissive 五個檔、`chemberta/`、
`HLM_v2_strict.csv`、`HLM_v2_permissive.csv`、`step4_local_timing_v2_strict.csv`，
以及 NCATS 四個檔。

第 1 到 3 段只需要 v2_strict，所以若想先開跑，第 2 與第 3 步可以等到第 9 段結束再做。

## 11. 第 10 段實際怎麼跑

主實驗已於 2026-10-28 完成 400/400。第 10 段是最後一台 VM。

### 為什麼有這一節

第 6、7 節的指令是**給 VM 用的**。2026-10-28 曾把它們貼進筆電終端機，三個錯誤
（`Destination URL must name an existing directory`、
`cat: ~/hlm/vm/python_path: No such file or directory`、
`zsh: permission denied:`）全都源自同一件事：`~/hlm` 在 macOS 上不存在，
而 `$(cat ...)` 失敗後展開成空字串，zsh 去執行了一個空指令。
現在不需要手打任何東西。

### 步驟一：上傳（在筆電上執行）

```bash
cd "/Users/wangpeihua/Documents/HLM Claude Science"
gcloud auth login            # 若上次已逾時

# 程式與 VM 腳本（vm/run_leg10.sh 是新的，一定要推）
gcloud storage cp -r src vm gs://peihua-exp-2026-data/input/

# NCATS 外部集四個檔
gcloud storage cp data/HLM_ncats.csv data/features_ncats.npz \
    data/graphs_ncats.pkl data/smiles_ncats.csv \
    gs://peihua-exp-2026-data/input/data/

# v2_permissive（學習曲線用，多 107 MB，主要是 96 MB 的 graphs）
DATASETS="v2_strict v2_permissive" bash vm/upload_inputs.sh

# 確認：要看到 run_leg10.sh、NCATS 四個檔、v2_permissive 五個檔
gcloud storage ls gs://peihua-exp-2026-data/input/vm/
gcloud storage ls gs://peihua-exp-2026-data/input/data/
```

### 步驟二：開跑（在筆電上執行，一行）

```bash
RUN_SCRIPT=run_leg10.sh \
DONE_OBJ=results/full-v2-strict/leg10_DONE \
MAX_LEGS=1 \
bash vm/poll_and_run.sh
```

和前九段一樣：輪詢三個 zone 找 L4、建機、`setup_vm.sh`、在 tmux 裡跑、結束就刪機。
約 55 分鐘、約 US$0.9。`MAX_LEGS=1` 表示無論成敗都只開一台。

### 這次對腳本做了什麼

`poll_and_run.sh` 原本寫死「跑 `run_full.sh`，數到 400 列才算完成」。第 10 段的
產出是兩個檔案而不是一張累積的表，所以加了兩個旋鈕，**預設值完全是原本的行為**：

| 旋鈕 | 預設 | 第 10 段 |
|---|---|---|
| `RUN_SCRIPT` | `run_full.sh` | `run_leg10.sh` |
| `DONE_OBJ` | 空（改數 CSV 列數） | `results/full-v2-strict/leg10_DONE` |
| `TOTAL` / `UNIT` | `400` / `combinations` | 只影響訊息文字 |

`DONE_OBJ` 設定時，完成判準改成「bucket 上有沒有這個哨兵檔」。哨兵檔只在**兩個**
輸出都非空時才寫出，所以半完成的一段不會被誤判為成功。

判斷邏輯已用 stub 實際跑過六條路徑（不是只有 `bash -n`）：

| 情境 | 回傳 | 行為 |
|---|---|---|
| CSV 400 列 | 0 | 完成 |
| CSV 351 列 | 49 | 繼續 |
| 哨兵檔存在 | 0 | 完成 |
| 哨兵檔不存在 | 1 | 繼續 |
| **認證過期** | **−1** | **停止並回報，不誤判為完成** |
| bucket 讀不到 | −1 | 同上 |

最後一列是重點：10-28 那次認證過期被誤讀成「VM 不存在」，結果 VM 沒被刪、billing
跑到 GCP 自己的 2 小時上限。現在讀不到狀態一律回 −1，不會變成「做完了，刪機吧」。

### run_leg10.sh 自己的保護

- 主實驗 CSV 不足 400 列就拒跑——兩個工作都從它凍結超參數，半截的檔案會讓某些
  家族的「中位數 fold 設定」取自子集合，錯得很安靜。
- VM 剩餘時間不足 10 分鐘就拒跑（和 `run_full.sh` 同樣由 `/proc/uptime` 推算）。
- 每 5 分鐘推一次 bucket，`trap ... EXIT` 保證最後一次推送。
- 兩個工作都明確傳 `--params`，不可能退回 DEFAULTS。
