# 2026-12-08 事件紀錄：本機 LLM 並發互砍與多卡擴展

本文記錄 2026-12-08 digest 卡住的根因、修正方式，以及同時完成的「效率優先」擴展。內容涵蓋 A 跨主機同模型分流、B 單機多卡副本、C 遠端 ComfyUI 快取釋放。對應實作位於 `backend/app/local_runtime.py`、`backend/app/scheduler/`、`backend/app/routers/agent_api.py`、`backend/app/vram_handoff.py`。

> 狀態：已於 2026-12-08 14:04（UTC+8）部署並實機驗證（`make test` 410 個通過）。digest 並發尚未調高，見第 6 節。

---

## 1. 事件摘要

| 項目 | 內容 |
|---|---|
| 影響 | digest 評分請求卡住，前端與 Obsidian 當天沒有報告；trx50 的工作槽被一個 `unknown` 任務佔住約 3 分鐘 |
| 觸發 | digest 同時送出 3 個 `lmstudio:qwen3.8-27b` 請求到 trx50 |
| 暫時處置 | 手動取消卡住的任務；digest 改成一次只送 1 個請求（`~/.config/digest/.env`）後重跑 |
| 根因 | 本機 llama-server 程序的生命週期管理只看「最近用過」，不看「現在有沒有人在用」 |

### 時間線（UTC，trx50 GPU 01）

| 時間 | 任務 | 事件 |
|---|---|---|
| 04:32:05 | `ca696389` | 排程判定熱命中、並發批次 1/4，但 agent 手上沒有程序，開始冷啟動 llama-server |
| 04:32:06 | `eea45b38` | 同樣判定熱命中（3/4），各自再冷啟動第二份 |
| 04:32:10–13 | `eea45b38` | 第二份顯存不足，自動降階重試 3 次，每次都帶 `replace=True` |
| 04:32:12 | `ca696389` | 第一份載好，開始串流 |
| 04:32:14 | `eea45b38` | 失敗：GPU 01 顯存不足 |
| 04:32:22 | `ca696389` | 串流中斷（程序被上一步的重試關掉），任務變成 `unknown`，佔住主機工作槽 |
| 04:35:34 | `ca696389` | 手動取消，工作槽釋放 |

12/7 10:04–10:10 也有一串相同的「GPU 01 顯存不足」與 `unknown` 逾時（如 `7364b606`），根因相同。

---

## 2. 根因

### 2.1 同一模型被並發載入多份
`LocalLlamaManager.load()` 在鎖內檢查有沒有現成程序後就放開鎖，直到 health check 通過才註冊新程序。中間這幾秒內進來的請求都看不到正在載入的那份，於是各自再啟動一份。27B 模型放不下兩份，就 OOM。

### 2.2 有多條路徑會終止正在服務的程序
以下路徑都不檢查程序是否正在串流：

| 路徑 | 行為 |
|---|---|
| OOM 降階重試 | `replace=idx > 0 or freed_peer_vram`，把已註冊、別人正在用的程序 terminate |
| 任務結束的臨時卸載 | 載入者結束時直接 `unload(model)`，不管其他任務還在用 |
| 閒置自動恢復基準設定 | 只看 `last_used_at` |
| ComfyUI 執行前的顯存移交 | 卸載目標 GPU 上所有本機 LLM |
| 每個 LM Studio 任務前清理副本 | `unload_replicas()` 沒有檢查是否使用中 |
| 上下文不足時重新載入 | `replace=True` 直接取代 |

### 2.3 自己關掉的程序被標成「無法確認」
程序是 agent 自己終止的，推論一定已經停止，但串流中斷一律丟出 `ExecutionUncertain`，任務變成 `unknown`。排程會用 `unconfirmed_execution` 擋住整台主機，要等租約到期再加 300 秒才會自動結案。

### 2.4 效率問題（不是這次的觸發點，但讓 qwen3.8-27b 的請求全擠在一張卡上）

| 問題 | 結果 |
|---|---|
| trx50 的共用實例和單卡副本互斥 | 只要 GPU 1 上有共用實例，GPU 0 就永遠不會被用來開副本（22 GB 閒置） |
| 單卡副本固定 `parallel_slots: 1` | 就算兩張卡都用上，也可能比一張卡同時跑 4 個請求還慢 |
| 指定完整 ID 時只回傳一個候選 | gpu-10-8-57-48 已載著 `qwen/qwen3.8-27b`（實測 78 tok/s，最快），卻永遠分不到請求 |
| 遠端主機不做顯存移交 | Emily-PC 的 ComfyUI 跑完影片後留下約 19 GB 快取，所有 LLM 請求都被 `vram_cold_load_guard` 擋下；同時期 `unsloth/qwen3.5-4b` 在該機載入出現 SIGABRT 失敗 |

---

## 3. 修正：本機 llama-server 並發安全

全部在 `backend/app/local_runtime.py`。

1. **每個模型一把載入鎖**：`(model, replica_gpu_uuid)` 各一把鎖，讓「檢查 → 啟動 → 註冊」成為同一個不可分割的步驟。冷啟動路徑帶 `reuse_existing=True`，後到的請求直接共用前一個載好的程序。
2. **使用中計數（租約）**：`ManagedLlamaInstance.active_requests` 記錄正在串流的請求數，由 `acquire()` / `release()` 管理。
   - 重新載入時先等正在推論的請求跑完（drain），預設最多 120 秒（`GCC_DIRECT_LLAMA_DRAIN_WAIT_S`）。等待期間，新請求也先排隊等待（`_draining`）。
   - 等待逾時就丟出 `InstanceBusyError`，呼叫端改用目前的設定執行，不中斷別人。
   - 閒置恢復基準設定、ComfyUI 顯存移交、副本清理、臨時卸載都會跳過使用中的程序。
   - 只有使用者明確卸載、改用 LM Studio app 載入、agent 關機會帶 `force=True` 強制終止。
3. **OOM 降階重試不再強制 `replace`**：失敗的那次本來就沒註冊程序，強制取代唯一的效果就是砍掉別人的程序。
4. **臨時卸載改成以程序為單位**：程序帶 `temporary` 標記，由最後一個釋放租約的請求呼叫 `unload_instance_if_idle()` 卸載。
5. **串流中斷時，若程序已確認結束就回報 `failed`**：`_process_exited()` 確認後改丟 `RuntimeError`，任務直接 `failed` 並釋放工作槽；程序還活著時照舊回報 `unknown`。
6. `resource_recovery` 若在檢查之後模型變成使用中而沒卸成，回報失敗，不再誤報「已釋放」。

---

## 4. 擴展：效率優先

### A. 不同主機上的同一模型一起分擔
- 新增 `model_family_key()` 與 `equivalent_llm_candidates()`（`scheduler/throughput.py`）。
- 指定完整 ID 時，同一 runtime 上只差發行者前綴的模型會加入候選。例如 `lmstudio:qwen3.8-27b` 會加入 `lmstudio:qwen/qwen3.8-27b`，再由 `pick_best_candidate_model` 依即時狀態選主機。
- 明確的 runtime 前綴會被遵守：跨 runtime 比對仍只發生在不帶前綴的請求。
- 套用在 OpenAI / Anthropic / REST 相容 API（`external_api/resolution.py`）與 GUI / MCP 的 `/api/jobs`。
- 注意：兩邊的量化檔可能不同（例如 15.4 GB 對 17.7 GB），輸出品質可能略有差異。

### B. 單機多卡：共用實例旁邊可以再開單卡副本
- `node_state` 新增 `shared_direct_llama_placement()`，從 agent 回報的 `configured_placement` 算出共用實例佔用的 GPU。若共用實例固定在已知的 GPU 上，它的請求只會佔用那幾張卡，其他卡可以給副本用。
- `_direct_llama_replica_slot()` 的規則：
  - 不能用共用實例所在的 GPU。
  - 只有 1 個請求時，直接用已載好的共用實例。同時有多個請求時，才在空著的卡上冷啟動副本。
  - 已載好的副本若還有空位，繼續接請求。
- 副本可同時處理多個請求，預設最多 4 個（`GCC_REPLICA_PARALLEL_SLOTS`，範圍 1–8）。顯存規劃依序嘗試：多個同時處理的組合（KV 用 f16 或 q8_0）→ 只處理 1 個（KV q4_0，最後手段）。
- 共用批次的計數不再包含副本的請求。共用實例已載好、而且和副本在不同 GPU 時，兩者可以同時跑。
- 領取任務的快速判斷（`agent_api.claim`）：共用批次有空位、副本有空位、或還有完全空著的 GPU，任一成立就可以領取；最終仍由 `select_job_for_claim` 做完整評估。
- Agent：
  - 副本只在「同一張卡」已有共用程序時才拒絕啟動（`unscoped_instance_on_gpu`）。
  - 副本的請求不計入 agent 本身的並發上限。
  - 只有在要冷啟動共用實例前才清掉閒置副本。

### C. 遠端 ComfyUI 閒置快取自動釋放
- 遠端主機要跑 LLM 前，若 ComfyUI 佇列是空的，就呼叫它的 HTTP `POST /free`；佇列裡有工作時不動它。
- 遠端 agent 會回報 `vram_handoff.enabled`，讓排程知道這台可以先釋放快取再派工，不再被 `vram_cold_load_guard` 擋下。
- 遠端只做「為 LLM 釋放 ComfyUI」這個方向，不會為了 ComfyUI 去卸載 LLM。
- 開關：`GCC_REMOTE_COMFYUI_HANDOFF`，預設開啟。

### 部署後發現並修正：LM Studio app 不接受 `json_object`
- 現象：A、C 上線後，digest 評分請求被分到遠端主機的 LM Studio app，回 `HTTP 400 'response_format.type' must be 'json_schema' or 'text'`。以前所有請求都在 trx50 的本機 llama-server 跑（它接受 `json_object`），所以沒浮現。
- 修正：`services.lmstudio_response_format()` 把 `{"type": "json_object"}` 轉成 `{"type": "json_schema", "json_schema": {"name": "json_object", "strict": false, "schema": {"type": "object"}}}`。已實測 LM Studio app 與本機 llama-server 都接受這個格式。

---

## 5. 新增設定

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `GCC_DIRECT_LLAMA_DRAIN_WAIT_S` | `120` | 重新載入前，等待正在推論的請求跑完的最長秒數 |
| `GCC_REPLICA_PARALLEL_SLOTS` | `4` | 單卡副本最多同時處理幾個請求（1–8） |
| `GCC_MODEL_EQUIVALENCE` | `true` | 是否讓不同主機上的同一模型一起分擔 |
| `GCC_REMOTE_COMFYUI_HANDOFF` | `true` | 是否在遠端主機跑 LLM 前釋放閒置的 ComfyUI 快取 |

---

## 6. 部署與後續

1. 等當前的 digest 跑完，再用 `scripts/stop.sh` 停止服務、`make up` 啟動。API（排程、模型解析、領取任務）和 host agent（程序管理）都要重啟才會生效。
2. 重啟後，把 `~/.config/digest/.env` 的並發從 1 調回 6–8。只送 1 個請求時，GCC 沒有東西可以分散，A–C 幾乎沒有效果。
3. 觀察要點：
   - trx50 的 GPU 0 是否開出副本（排程決策會出現 `GPU 0` 標籤，以及 `replica_load_config.parallel_slots`）。
   - gpu-10-8-57-48 是否分到 qwen 請求。
   - Emily-PC 的 ComfyUI 快取是否在 LLM 請求前被釋放。
   - 是否還有 `unknown` 任務、或「顯存不足」失敗。

### 已知限制與待辦
- 沒有明確載入過的模型，每個任務結束後就會卸載。依序送請求時，每次都要重新冷啟動，排程也可能誤以為模型是常駐的。可以先明確載入模型，或改成閒置一段時間才卸載。
- 遠端主機在 LM Studio 已經載著目標模型時也會釋放 ComfyUI 快取，影片工作流下次要重新載入。如果和 digital_KOL 的影片工作互相搶卡，可以考慮只在顯存不夠時才釋放。
- 共用實例沒有固定 GPU（`mode: auto`）時，會被視為可能用到所有 GPU，這時不會在旁邊開副本。

---

## 7. 測試

| 測試 | 驗證 |
|---|---|
| `tests/test_llama_instance_leases.py` | 3 個並發冷啟動只啟動 1 個程序；重新載入會等推論跑完、不會中斷；閒置類卸載會跳過使用中程序；OOM 重試不帶 `replace`；臨時程序在最後一個請求結束後才卸載；程序已結束時回報 `failed`；共用實例只擋同一張卡的副本 |
| `tests/test_scheduler.py::test_backlog_scales_out_to_idle_gpu_beside_warm_shared_instance` | 第 1 個請求走共用實例；第 2 個在 GPU 0 開多請求副本；第 3 個仍可進 GPU 1 的共用批次 |
| `tests/test_scheduler.py::test_replica_with_free_batch_slots_takes_more_requests` | 副本有空位時繼續接請求，滿了就不再接 |
| `tests/test_scheduler.py::test_same_model_under_another_publisher_name_shares_the_load` | `lmstudio:qwen3.8-27b` 的請求可以派到只有 `qwen/qwen3.8-27b` 的主機 |
| `tests/test_comfyui_guard.py::test_remote_*` | 遠端 ComfyUI 只在閒置時釋放；不做反方向；可以關閉 |
