# GPU Control Center 動態排程演算法規格書

本文記錄 GPU Control Center（GCC）中央排程引擎的完整演算法、Hybrid 多卡槽模型、資源保護條件、評分公式與多機路由規則，對應實作位於 `backend/app/scheduler/` 與 `backend/app/routers/agent_api.py`。

> **設計原則**：佇列所有權、槽位鎖定與任務狀態轉換完全集中於中央 API（PostgreSQL 交易內完成）；本機與遠端 Agent 只負責回報遙測並透過 `/api/agent/nodes/{node_id}/claim` 競爭認領任務。

---

## 1. 模組地圖

| 檔案 | 職責 |
| :--- | :--- |
| `backend/app/scheduler/policy.py` | 7 種排程策略預設權重（`POLICY_PRESETS`）、SLA 級別與預設值 |
| `backend/app/scheduler/node_state.py` | 節點健康度、單卡槽狀態（`GpuSlotInfo`）、真實閒置度、叢集算力歸一化、多服務公平負載 |
| `backend/app/scheduler/throughput.py` | 歷史實測吞吐（24h 半衰期 tok/s）、Peak-EWMA TTFT（30m 半衰期）、硬體算力估算、雙層熔斷器 |
| `backend/app/scheduler/cache.py` | 隱私保護 SHA-256 對話與提示詞前綴指紋（`session` / `p1024` / `turn1` / `p256` / `sys`） |
| `backend/app/scheduler/evaluation.py` | 硬性阻擋檢查、單卡選卡與 RAM 預扣保護、多維度總分與 `node_fit_score` 計算 |
| `backend/app/scheduler/dispatch.py` | 三階段認領流程、多機讓位（`yield`）、備援降級（`fallback`）、自動資源回收（`scheduler-recovery`） |
| `backend/app/scheduler/insight.py` | 排程器即時狀態（`/api/scheduler/state`）、模擬派送（`/api/scheduler/simulate`）、等待原因解釋（`/api/jobs/{id}/explain`） |
| `backend/app/routers/agent_api.py` | `/claim` 交易鎖、寫入 `assigned_gpu_index`、回傳 `assigned_gpu_uuid` 與 30 秒執行租約 |
| `backend/app/runtime_autostart.py` | 遠端主機偏好推論引擎（LM Studio / Ollama）離線時透過 SSH 自動拉起 |

---

## 2. 排程總覽與三階段流程

```mermaid
flowchart TD
    A["Agent 呼叫 POST /api/agent/nodes/{node_id}/claim"] --> B["DB 鎖定 Node (SELECT FOR UPDATE)<br/>快篩：離線 / 維護 / 獨占槽已滿 / 全卡已滿"]
    B --> C["建立叢集快照<br/>(節點狀態、單卡槽、實測吞吐、熔斷、服務公平壓力)"]
    C --> D["Stage 1：逐筆檢查排隊任務<br/>硬性 Blockers ＋ 單卡/整機 Guard Blockers"]
    D -->|"無可跑且為模型層阻擋<br/>且無他機可跑主模型"| E["嘗試 fallback_models 降級評估"]
    E --> F
    D -->|"無硬性阻擋但觸發保護"| G["記錄 defer 決策並略過"]
    D -->|"可執行"| F["Stage 2：計算總分<br/>S_total = S_task + S_node_fit"]
    F --> H{"Stage 3：多機讓位檢查<br/>wait < 8s 且他機適配分高 >= 1.5 ?"}
    H -->|"是"| I["記錄 yield 決策<br/>禮讓更佳主機認領"]
    H -->|"否"| J["加入可執行候選清單"]
    J --> K{"候選清單非空？"}
    K -->|"是"| L["依 (model_action 優先, -S_total, created_at, id) 排序<br/>FOR UPDATE SKIP LOCKED 鎖定任務並指派 GPU"]
    K -->|"否"| M["若本機完全空閒且因資源保護卡單<br/>檢查是否建立自動資源回收卸載任務"]
```

---

## 3. 執行槽模型：Hybrid 混合鎖定（單卡並行 vs 主機獨占）

為兼顧多卡吞吐與無法做硬隔離引擎的安全性，系統依任務是否能以獨立子行程綁定單一 GPU，區分兩種槽位模式：

| 任務類型 | 槽位模式 | `Job.assigned_gpu_index` | 並行規則 |
| :--- | :--- | :--- | :--- |
| `dkol:minimax`（原生獨立 `systemd-run` 行程，非控制操作） | **單卡綁定（GPU-pinned）** | `0`, `1`, … | 只要主機無獨占任務、尚有健康空閒 GPU 且系統 RAM 足夠，可每卡並行 1 筆 |
| 本機多卡 CUDA 上由 Agent 管理的直接 llama-server 推論 | **單卡綁定（GPU-pinned）** | `0`, `1`, … | 同一模型可在每張有足夠 VRAM 的空閒卡上各跑 1 筆，每卡重用自己的模型副本 |
| 遠端主機（無 LM Studio App，由 GCC 從 SSD 直接執行）的 `lmstudio:` / `llamacpp:` 推論與 embedding | **實例放置（instance）** | `0`, `1`, …（跨卡實例為第一張卡） | 所有模型由同一套放置演算法決定在哪張卡起實例（見 3.1.1）；一張卡可同時放多個模型，由顯存決定 |
| `dkol:qwen`（單筆需 `MemoryMax=28G` 系統記憶體） | **主機獨占（Host-exclusive）** | `NULL` | 需等主機上所有活躍任務結束（`holders == 0`），執行期間阻擋全機其他任務 |
| 共用 Ollama / LM Studio / vLLM / llama.cpp / ComfyUI 與控制操作 | **主機槽** | `NULL` | 預設主機獨占，已載入且回報多個推論槽的 LLM 可併行同模型請求 |

### 3.1 單卡選卡順序（`_pick_free_gpu_slot`）
當 `dkol:minimax` 符合單卡綁定條件時：
1. 若請求明確指定 `parameters.gpu_index`：只檢查該張卡（不存在回 `gpu_index_unknown`；已被占用回 `slot_occupied` 或 `unconfirmed_execution`）。
2. 未指定時，從所有「未被活躍任務占用」且「通過單卡健康保護」的 GPU 中，依以下鍵值由小到大挑選最佳卡片：
   1. **非顯示器輸出卡優先**（若 `protect_display_gpu = true` 且 `display_active = true` 排後）
   2. **剩餘 VRAM 最多**（`-free_vram_mb`）
   3. **溫度較低**（`temp_c`）
   4. **GPU 編號較小**（`index`）
3. 認領時將 `assigned_gpu_index` 寫入資料庫，並從 `node.metrics.gpus` 解析該卡的 `uuid` 回傳為 `assigned_gpu_uuid`。Host Agent 啟動子行程時注入 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 與 `CUDA_VISIBLE_DEVICES=<GPU_UUID>`，避免 PCI 與 CUDA 編號不一致。

直接 llama-server 依請求的輸入、完整輸出預算與 `num_ctx` 估算單卡顯存。Agent 在主機無執行任務且副本閒置滿 120 秒時回收本機副本。

#### 3.1.1 實例放置（`scheduler/instances.py`）

實例 = 一個 llama-server 行程，在一組 GPU 上服務一個 GGUF 檔（放得進單卡就只用一張卡）。每個模型都走同一套規則，沒有依模型或依 runtime 的特例：

1. **閒置熱實例**：該模型有閒置實例、且每槽 context 足夠，就交給它。
2. **分散**：否則在放得下的卡上新起一份實例，同時湧入的請求分到多張卡並行，而不是在同一張卡上排隊。一張卡可同時放多個模型的實例；能不能放，看「該卡回報的已用顯存 ＋ 已指派到該卡但尚未回報的載入（依 `runtime_state.instance_config` 估算）＋ 固定保留（1 GiB，顯示卡 2.5 GiB）」。
3. **批次**：沒有空間再放一份時，交給有空槽的忙碌實例。
4. **驅逐**：該模型在主機上完全沒有可用實例時，可以在一張卡上卸載其他模型的**閒置**實例來騰出空間（`replica_load_config.evict`，Agent 先卸載再載入）。忙碌實例與操作員手動載入的實例不會被驅逐。已有實例的模型只等自己的槽，兩個模型不會輪流互相驅逐。
5. **跨卡**：在遠端實例主機上，連空卡都放不下的模型，選可用顯存足夠的最少張卡（`replica_load_config.gpu_indices`）。

槽數與 KV 量化依顯存挑選：優先多槽（最多 `GCC_REPLICA_PARALLEL_SLOTS`，預設 4），KV 依序試 f16、q8_0，最後才用單槽 q4_0。操作員手動載入的實例視同該模型的熱實例：閒置時優先使用，有空槽時排在「分散」之後。

遠端主機沒有 LM Studio App 時，模型只透過這些實例服務，GCC 不再啟動 llama.cpp router。`llamacpp:X` 與 `lmstudio:X` 是同一個檔案，共用同一批實例。實例由中央 API 經 SSH 啟停（`remote_llama_router.py` 的 `instance_load` / `instance_unload`）；舊版留下的 router 由 `runtime_autostart` 以 `router_stop` 停掉一次（只停 GCC 自己啟動的那個），並移除它註冊的 `llamacpp` 服務網址。推論請求只能在自己被指派的卡上載入實例，也只能在那張卡上卸載沒有活躍任務的其他模型實例。

遠端實例由中央 API 每 30 秒檢查一次閒置（`remote_replica_reclaim.py`）：以「模型 × 第一張卡」為單位，該卡上沒有這個模型（`lmstudio:X` 或 `llamacpp:X`）的活躍任務，且超過 `GCC_REMOTE_REPLICA_IDLE_S`（預設 300 秒，0 為停用）沒有這個模型的請求開始或結束，就經 SSH 卸載。同卡上其他模型的請求不會讓它常駐。檢查與卸載期間鎖住該主機的列，認領請求不會被派到正在停止的實例。操作員手動載入的實例不會被回收。

遠端主機的 Agent 預設一次只認領一筆工作。實例請求與綁定 GPU 的操作員實例請求不佔那一筆名額（後者的派送決策帶 `shares_host: true`），實際併行上限由排程決定（每個實例依自己的槽數）。

遠端實例的 `--ctx-size` 為「每槽 context × 槽數」（slots 共用一個 unified KV pool），與排程的顯存估算及本機副本一致；遠端實例回報的 `load_config.context_length` 為每槽可用的 context。

**批次槽數**：忙碌主機上的實例不會閒置到被卸載，一次長請求建立的大 context 會讓之後的小請求長期只能用很少的槽。因此，閒置實例的每槽 context 大於 8192、且至少是排隊請求所需的兩倍、同時有兩筆以上請求在等時，下一筆請求會在同一張卡把它重載成較小的 context 與較多的槽（`instance_config.resize`）；同一模型一次只重載一個副本。若排隊中有請求需要比任何實例都大的 context，較小的請求不再使用最大的那個實例，讓它排空後重載。

LM Studio app 主機的槽數取自已載入實例的 `config.parallel`。這些槽共用同一個 context，所以併行請求的估計 token 總和不得超過它。

#### 3.1.2 ComfyUI：綁在自己卡上的行程

ComfyUI 行程跑在哪幾張卡，從每張 GPU 的行程清單（`other_processes` 中 `category = comfyui`）判斷；SSH 監控的主機把取樣到的卡存在 `comfyui.gpu_indices`（儲存的 metrics 不含行程清單）；單卡主機就是那張卡。知道卡的時候：

- 生圖任務只佔 ComfyUI 的卡，不是整台主機。同主機其他卡上的 LLM 實例照常接單；同一張卡能不能共用，由顯存決定。派送決策帶 `shares_host: true`，Agent 不把它當成獨占。
- 同一個 ComfyUI 一次只跑一筆生圖（它本身的佇列是序列的）。ComfyUI 卡上有其他綁卡任務，或主機上有位置不明的任務時，生圖等待。
- 溫度、顯示卡與顯存保護只看 ComfyUI 的卡；`external_inference_busy`（ComfyUI 正在算）不再擋其他卡上的 LLM 實例。
- 生圖送出前，ComfyUI 卡要有足夠顯存：可用顯存（扣掉載入中的實例）加上 ComfyUI 已持有可重用的顯存，至少 `GCC_COMFYUI_MIN_FREE_MB`（預設 5120 MiB，約是實測生圖時 ComfyUI 留在卡上的用量；其餘由 ComfyUI 卸到 RAM）。不夠時以 `vram_cold_load_guard` 等待，不會送出後才顯存不足。ComfyUI 自己的快取占滿、或可協調交接顯存時不擋。
- 佇列中有這台能跑的生圖時，主機若還有其他卡，ComfyUI 卡不再放新的 LLM 請求（`comfy_cards_reserved`），讓那張卡上的實例跑完；遠端主機上這些卡的閒置實例立即卸載（`remote_replica_reclaim`，不等 idle 時間）。單卡主機不保留，以免 LLM 完全停擺。

不知道卡（多卡主機、看不到 ComfyUI 行程）時，維持原本的整機任務規則。

#### 3.1.3 只有這台能做的工作優先（`dispatch._prefer_work_only_this_host_can_run`）

主機認領時，若佇列裡有可在此執行、而且沒有其他在線主機能做的工作（能力只在這台，或指定這台），就先做這些；其他主機也能做的工作留給其他主機。例外：模型操作不受影響；優先權等級（含等待後升級）較高的工作不會被擋。這條規則只在稀缺工作此刻可執行時生效，所以那些工作做完或被擋住時，主機照常接其他工作。

使用者自己執行、處於 router 模式的 llama.cpp server（`llamacpp` runtime）仍照舊支援：排程器從 `/props` 讀取 `max_instances`，router 已滿時載入新模型判為 `cold_evict`。它的模型只算 `llamacpp:X` 的熱模型，不會當成 `lmstudio:X`。

### 3.2 並發安全與防重入
- `/claim` 交易一開始以 `SELECT ... FOR UPDATE` 鎖住 `Node` 列，確保同主機兩個執行緒同時認領時嚴格串行，不會把同一張 GPU 分配給兩筆任務。
- 任務鎖定採用 `SELECT ... WHERE status='queued' FOR UPDATE SKIP LOCKED`，確保多台主機同時認領不同任務時不互相阻塞。
- 任務狀態若進入 `unknown`（租約逾時未確認）：
  - 若該 `unknown` 任務是**主機獨占**，整台主機鎖定為 `unconfirmed_execution`。
  - 若該 `unknown` 任務是**單卡綁定**（例如 GPU 0），GPU 0 維持占用、主機獨占任務被阻擋，但其他空閒健康 GPU（例如 GPU 1）仍可安全執行單卡任務。

---

## 4. Stage 1：硬性資格過濾與資源保護

### 4.1 硬性阻擋（`blockers`，不可繞過）
| 代碼 | 意義 |
| :--- | :--- |
| `unsupported_capability` | 節點不具備該模型或所需的 LoRA / pose 能力 |
| `different_target_node` | 任務指定了其他 `target_node_id` |
| `offline` | 節點超過 20 秒無心跳，或遠端節點所有推論服務皆離線 |
| `maintenance` | 節點處於維護模式 |
| `slot_occupied` | 主機獨占槽已占用，或單卡任務已無空閒 GPU |
| `unconfirmed_execution` | 目標槽位正被 `unknown`（未確認停止）任務占用 |
| `gpu_index_unknown` | 任務指定的 `gpu_index` 在該主機上不存在 |

### 4.2 資源與安全保護（`guard_blockers`，`unload` / `delete` 控制任務除外）
| 代碼 | 預設門檻 | 適用範圍與說明 |
| :--- | :--- | :--- |
| `ram_pressure_guard` | `ram_guard_pct = 92%` | 整機系統記憶體使用率過高 |
| `ram_headroom_guard` | `ram_min_available_gb = 4.0 GB` | 整機可用記憶體低於底線；**多卡並行第 2 筆起另啟用預扣公式**（見下） |
| `memory_stall_guard` | `memory_psi_guard_pct = 20%` | Linux Memory PSI (`some avg10`) 停頓過高 |
| `external_inference_busy` | `comfyui_running > 0` | 外部 ComfyUI 正在執行生圖佇列 |
| `vram_cold_load_guard` | `vram_guard_pct = 94%` | **主機獨占**：任一張卡顯存 ≥ 94% 且非熱命中／不可合作交接；**單卡綁定**：僅檢查目標空閒卡自身顯存 |
| `thermal_guard` | `thermal_hard_c = 88°C` | **主機獨占**：全機最高溫 ≥ 88°C；**單卡綁定**：僅檢查目標空閒卡自身溫度 |
| `display_gpu_guard` | `protect_display_gpu = true` | 顯示器輸出卡忙碌（使用率 ≥ 90% 或顯存 ≥ 94%）；單卡任務可自動改選其他非顯示卡 |
| `circuit_breaker_open` / `model_circuit_open` | 連續失敗 `3` 次，冷卻 `60s` | 節點或 `(節點, 模型)` 連續失敗達門檻；冷卻期內 `open` 阻擋，`60s–180s` 進入 `half_open` 探測（扣分 -1.2） |
| `peak_tariff_deferred` | `defer_batch_on_peak_tariff` | 電價處於尖峰時段且為可延後批次／背景任務，但若截止時間迫近（剩餘 ≤ `max(300s, 0.25 * deadline)`）則豁免 |

#### 並行單卡任務的系統 RAM 預扣公式
當主機已有活躍任務、準備認領下一筆單卡任務時，為避免第一筆剛啟動尚未把模型載進記憶體造成瞬間超買，會計算預估剩餘 RAM：

$$\text{RAM}_{\text{projected}} = \text{RAM}_{\text{avail}} - \sum_{\substack{h \in \text{holders} \\ \text{age}(h) < 45\text{s}}} \text{RAM}_{\text{est}}(h) - \text{RAM}_{\text{est}}(\text{job})$$

- 一般 `dkol:minimax` 預估 $\text{RAM}_{\text{est}} = 8.0\text{ GB}$；同時帶姿勢與參考圖預估 $13.0\text{ GB}$。
- 若 $\text{RAM}_{\text{projected}} < \text{ram\_min\_available\_gb}$（預設 `4.0 GB`），觸發 `ram_headroom_guard` 暫緩該筆並行認領。

---

## 5. Stage 2：多維度動態評分公式

### 5.1 控制任務（`model_action`）
模型載入／卸載等控制任務享有插隊權：

$$S_{\text{control}} = 100.0 + \text{priority} + \frac{\text{wait\_s}}{\max(1, \text{aging\_interval\_s})}$$

**手動卸載走獨立通道**（`backend/app/manual_unload.py`）：從介面或 API 送出的卸載（不含排程器自己產生的資源回收）不參與上面的評分，也不需要空的推論執行槽。

- 主機忙碌或維護中都會接受；同一主機、同一模型重複送出只保留一筆。
- Agent 每次領工作時先檢查這條通道。執行槽滿了，agent 仍會每 2 秒帶 `X-GCC-Claim: manual-unload` 詢問一次。卸載執行時不佔 worker 槽。
- 若該模型在這台主機上還有 job 在跑（`comfyui:*` 涵蓋所有 ComfyUI job），卸載會先等這些 job 結束。等待期間，這台主機不再派新 job 給該模型（阻擋原因 `model_unloading`），其他主機與其他模型不受影響。

### 5.2 一般推論與生圖任務
總分拆分為**任務急迫與公平（$S_{\text{task}}$）**與**節點適配度（$S_{\text{node\_fit}}$）**兩部分：

$$S_{\text{total}} = S_{\text{task}} + S_{\text{node\_fit}}$$

#### A. 任務層分數 $S_{\text{task}}$
$$S_{\text{task}} = w_{\text{pri}} \cdot \text{priority} + w_{\text{pri}} \cdot \text{SLA}_{\text{boost}} + w_{\text{age}} \cdot \frac{\text{wait\_s}}{\text{aging\_interval\_s}} + w_{\text{ddl}} \cdot U_{\text{ddl}} - w_{\text{fair}} \cdot P_{\text{fair}} + w_{\text{sjf}} \cdot \left(1 - \frac{\min(\max(1, \text{max\_tokens}), 2048)}{2048}\right)$$

- **SLA 加成（`SLA_BASE_BOOST`）**：`realtime: +4.0`、`interactive: +2.0`、`standard: 0.0`、`batch: -1.5`、`background: -3.0`。
- **Deadline 急迫度 $U_{\text{ddl}}$（EDF 思路）**：設 `remaining = deadline_s - wait_s`：
  - 若 `remaining <= 0`：$U_{\text{ddl}} = 4.0$。
  - 否則：$U_{\text{ddl}} = \min\!\Big(4.0,\ \max\!\big(0,\ (1 - \frac{\text{remaining}}{\max(10, \text{deadline\_s})}) \times 2.5 + (0.6 \text{ if } \text{remaining} \le 30)\big)\Big)$。
- **多服務公平壓力 $P_{\text{fair}}$（加權滑動視窗 DRR 思路）**：
  - 視窗預設 `fairness_window_s = 300s`，計算各服務 `source` 的加權負載：
    $$\text{weighted\_load}(s) = \frac{\text{active\_jobs}(s) \times 35 + \text{recent\_compute\_s}(s)}{\text{source\_weight}(s)}$$
  - 服務間依中位數／相對佔比正規化出 $P_{\text{fair}} \ge 0$，高流量批次服務會被扣分，防止餓死其他微服務。

#### B. 節點適配度 $S_{\text{node\_fit}}$（亦用於多機讓位比較）
$$S_{\text{node\_fit}} = T_{\text{warm}} + T_{\text{cache}} + T_{\text{compute}} + T_{\text{idle}} + T_{\text{health}} + T_{\text{reliability}} + T_{\text{pref}} + T_{\text{host}} + T_{\text{fallback}}$$

| 分項 | 計算方式 |
| :--- | :--- |
| **$T_{\text{warm}}$（三層熱命中與顯存容納）** | 熱命中：`+w_warm`。冷載入：符合主機 `default_runtime` 加 `+0.20 * w_warm`；再依模型體積×1.15 與剩餘顯存判定 `cold_fits (+0.20)`、`cold_evict (-0.45 * w_warm)`、`cold_spill (-0.85 * w_warm)` |
| **$T_{\text{cache}}$（KV-Cache / 對話黏著）** | $w_{\text{cache}} \times \text{tier} \times \max(0.35, 0.5^{\text{age\_s}/300})$，TTL 900s；層級係數：`session = 1.0`、`p1024 = 0.90`、`turn1 = 0.78`、`p256 = 0.72`、`sys = 0.52` |
| **$T_{\text{compute}}$（混合算力＋TTFT）** | 結合硬體階級評分（多卡採 `1.0 / 0.75 / 0.60` 遞減加權、筆電卡 ×0.72）與歷史實測（24h 半衰期 tok/s 與 30m 半衰期 Peak-EWMA TTFT），隨樣本數平滑過渡（$\alpha = \min(0.80, \frac{n}{n+1.5})$） |
| **$T_{\text{idle}}$（真實閒置度）** | 全滿或獨占中：`0.0`；雙卡半滿：`0.55 * (free_gpus / total_gpus)`；全空閒：綜合 `0.50*GPU閒置 + 0.20*外部顯存閒置 + 0.15*CPU閒置 + 0.15*RAM閒置`，扣除 ComfyUI 忙線懲罰並加上最長空閒微幅加分（+0.05） |
| **$T_{\text{health}}$（溫控與顯存健康）** | $w_{\text{health}} \times (0.45\cdot\text{vram} + 0.20\cdot\text{util} + 0.35\cdot\text{temp})$；65°C 以下滿分，65–80°C 線性遞減，80–88°C 陡降，≥ 88°C 為 -1.2；高顯存冷載入再扣 2.5 |
| **$T_{\text{reliability}}$（穩定度）** | `half_open` 扣 `-1.2`；有近期連續失敗則扣 `-0.35 * min(3, failures)` |
| **$T_{\text{pref}}$ / $T_{\text{fallback}}$** | 命中 `preferred_node_id` 加 `+1.5`；使用降級備援模型扣 `-0.75` |
| **$T_{\text{host}}$（全域主機優先順序）** | `weight_host_preference`（預設 3.0，0–10）× 係數。`host_preference`：`auto` 恆為 0；`local_first` 本機 1／遠端 0；`remote_first` 遠端 1／本機 0；`compute_first` 依線上主機 `compute_score` 排名，最快 1、最慢 0（同分同名次）；`custom` 依 `host_preference_order` 第 i 位得 $(n-i)/n$，未列入者 0。遠端判定：節點有 `connection_host` 或 metrics `remote=true` |

### 5.3 七種內建策略預設權重（`POLICY_PRESETS`）

| 策略 (`mode`) | priority | aging | deadline | fairness | warm | cache | compute | idle | health | sjf | 尖峰緩批次 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `balanced`（預設） | 1.0 | 1.0 | 2.5 | 2.2 | 2.8 | 1.6 | 1.8 | 2.2 | 1.8 | 0.8 | 否 |
| `compute_first` | 1.1 | 1.0 | 2.5 | 1.8 | 1.8 | 1.2 | **4.5** | 1.5 | 1.6 | 1.0 | 否 |
| `idle_first` | 1.0 | 1.0 | 2.2 | 2.2 | 1.6 | 1.0 | 1.4 | **4.5** | 2.4 | 0.8 | 否 |
| `latency_first` | 1.4 | 0.8 | **4.0** | 1.5 | 3.2 | **2.6** | 2.8 | 2.0 | 2.0 | **1.8** | 否 |
| `fair_share` | 0.9 | 1.2 | 2.0 | **4.5** | 1.8 | 1.2 | 1.5 | 1.8 | 1.8 | 0.6 | 否 |
| `throughput_warm` | 0.9 | 0.9 | 2.0 | 1.5 | **4.8** | 2.4 | 2.0 | 1.6 | 1.8 | 0.5 | 否 |
| `thermal_eco` | 1.0 | 0.8 | 2.2 | 2.0 | 2.2 | 1.4 | 1.0 | 2.6 | **4.0** | 0.7 | **是** |

---

### 5.4 優先級分層（Band）與換手保護（Drain）

候選任務排序鍵為 `(控制任務優先, −effective_band, −S_total, created_at, id)`：**層級嚴格優先**，同層才比加權總分。佇列預覽（`/api/scheduler/state`）與 `explain` 的 `queue_rank` 使用同一排序鍵。

| Band | `priority` |
| :--- | :--- |
| `high` | 8–10 |
| `normal` | 4–7 |
| `low` | 0–3 |

- Band 只由 `priority` 決定，SLA 只影響同層分數。送單端以 body `priority` 或 header `X-GCC-Priority` 指定。
- **防飢餓**：`low` 等待超過 `band_promote_after_s`（預設 600 秒）晉升為 `normal`，不會晉升到 `high`。
- **不中斷**：執行中任務一律跑完；高優先任務在槽位釋放後的下一次認領優先取得。
- **換手保護（`drain`）**：高優先任務 H 在某主機只因 `slot_occupied` 或可由該主機自行釋放的資源保護（`vram_cold_load_guard`、`ram_pressure_guard`、`ram_headroom_guard`、`memory_stall_guard`）而無法執行、沒有其他主機能立即執行、且已等待 `drain_after_s`（預設 10 秒）時，在 H 適配度最高的那一台主機上，停止開始層級低於 H 的新任務（blocker `drain_for_higher_priority`）。執行中的任務照常完成；主機閒置後由 H 取得槽位，或經自動資源回收釋放記憶體後取得。單卡任務只限制 H 所選的那張卡。等待超過 `drain_after_s + drain_max_s`（預設 900 秒）即解除，避免主機長期閒置。每次認領都重新計算，不儲存狀態，並記錄 `action='drain'` 決策。
- `strict_priority_bands=false` 時回到純加權排序，且不做 drain。

## 6. Stage 3：多機路由、溢流、降級與自動資源回收

### 6.1 本機與遠端之間的讓位（`yield`）與自動溢流（Overflow）
每次主機來 `/claim` 時，若任務尚未指定 `target_node_id`：
- **讓位條件**：在 `wait_s < route_reservation_s`（預設 **8 秒**）期間，檢查其他**當下有空槽**（`ready_slot` 或 `ready_gpu_slot`）且可執行該任務的主機。若他機的 `node_fit_score` 高出自己達 `routing_margin`（預設 **1.5 分**）以上，本機主動記錄 `yield` 並讓位給更適合的主機。
- **LM Studio 積壓**：同模型、未綁定主機的等待任務超過其他候選主機的可用槽位估計時，有餘裕的主機也可立即接單。
- **立即溢流**：若較佳主機（例如本機）當下**正在忙、開維護模式、顯存／溫控觸發保護或熔斷**，則它不在 `other_ready_states` 清單內，遠端主機（例如 `Emily-PC`）**不會讓位，會立即接手執行**。
- **逾時兜底**：等待超過 8 秒後不再讓位，哪一台先空出來就直接認領。
- **主機優先順序（`host_preference`）**：$T_{\text{host}}$ 計入 `node_fit_score`，因此透過同一套讓位機制生效：偏好主機有空時，其他主機在讓位窗口內會讓給它；偏好主機忙碌、離線或觸發保護時照常溢流。強度須比他機在熱命中等分項上的優勢再多出 `routing_margin` 才會讓位；想近乎強制，可把強度調到 8–10。

### 6.2 跨引擎選型與備援模型降級（`fallback_models`）
- 若任務帶有 `candidate_models`（例如不指定引擎的裸模型名），同一主機內依序比對：`熔斷未開 > 非顯存阻擋 > 熱命中 > 顯存容納 > 符合 default_runtime > 實測 tok/s 較快`。
- 若任務帶有 `fallback_models`，僅在**「其他所有空閒主機都無法跑主模型」**且本機僅因 `unsupported_capability`、`model_circuit_open` 或 `vram_cold_load_guard` 受阻時，才自動降級改跑備援模型，並記錄 `fallback` 決策。

### 6.2.1 模型載入失敗自動改派（`load_failover.py`）
- 文字推論任務回報失敗、且訊息是模型載入失敗（`Failed to load model`、`unknown model architecture`、`error loading model`、`requires more system memory` 等，或 `error_code=model_load_failed`）時，API **不結束任務**：把 `(主機, 模型)` 記進 `parameters.load_failed_targets`，任務重回 `queued`。
- 改派候選：原模型在其他主機、原有 `candidate_models`，再加上**同模型在其他文字引擎**（例如 `lmstudio:qwen3.8-27b` 失敗可改跑 `llamacpp:qwen3.8-27b`；載入失敗後才放寬明確指定的引擎前綴）。評估時已失敗的組合視為 `unsupported_capability`。
- 失敗的 `(主機, 模型)` 也對**其他任務**封鎖 5 分鐘，或在該組合完成任何一筆任務時解除，避免一個壞掉的引擎逐一燒掉整個佇列。
- 全部候選都失敗（或已改派 4 次以上）才標記 `failed`，錯誤訊息列出每一次嘗試，`runtime_state.error_code=model_load_failed`。模型控制、刪除、資源回收任務不適用。

### 6.3 自動資源回收（`_schedule_resource_recovery`）
當原生本機完全空閒（`ready_slot = true`、無外部 ComfyUI 排隊、GPU 使用率 ≤ 20%）、卻有排隊任務因資源保護（RAM / PSI / VRAM / Display）卡單，且無其他主機可代跑時：
1. 確認距離上次任務結束與上次回收已超過 `recovery_idle_s`（30s）與 `recovery_cooldown_s`（60s），且同一任務最多回收 3 次。
2. 僅針對 **Agent 自管且非手動常駐（pinned）** 的 LM Studio 模型或閒置 ComfyUI 快取，依 **LRU（最久未使用）** 挑 1 個目標建立 `scheduler-recovery` 卸載任務。
3. 卸載完成後，強制等待下一次新的心跳回報（確認 RAM/VRAM 真實釋放）才會重新開放派工。

#### ComfyUI 閒置回收

原生 Agent 回報本機 ComfyUI 佇列連續空閒秒數，中央 API 在認領時建立卸載任務。啟用自動回收時，`idle_cache_release_s` 預設 300 秒，設為 0 可停用定時回收。RAM 使用率達 80% 或 Swap 使用率達 70% 時，取此值與 `recovery_idle_s` 的較短者。其他模型可繼續推論。

排隊或執行中的 ComfyUI 工作、維護模式、上鎖的主機及手動固定模型會阻止閒置回收。自動預載可傳 `"pin": false`。只有完整的檔名遙測能排除已不在記憶體的歷史固定紀錄。Agent 再查一次佇列才送出 `/free`，並記錄前後的主機記憶體讀數。若未安裝模型遙測外掛，只能檢查 PyTorch 配置量，無法確認模型清單為空。

### 6.4 遠端推論服務自動啟動（`runtime_autostart`）
若遠端節點開啟 `runtime_autostart: true`、未開維護、SSH 遙測已連線且其 `default_runtime`（`lmstudio` 或 `ollama`）離線，GCC 背景任務會自動透過 SSH 啟動該推論服務並將連線註冊回節點，讓該遠端主機重新具備接單能力。

---

## 7. 租約逾時與死鎖防護（`reconcile`）

位於 `backend/app/main.py` 的背景巡檢（`sweep`）：
1. 每個執行中任務持有 **30 秒租約**，由 Agent 的獨立 `pulse` 執行緒每 5 秒續約。
2. 租約過期未續約 → 狀態轉為 `unknown`（不自動重送，避免重複執行造成副作用）。例外是**派工回應遺失**（見 7.2）：主機從未收到的任務會退回佇列。
3. 若任務停在 `unknown` 超過 `GCC_UNKNOWN_STALE_SECONDS`（預設 **300 秒**，節點離線時寬限至 **600 秒**）且 Agent 仍未回報 → 系統自動將其結案為 `failed`（若曾請求取消則為 `cancelled`）並釋放節點／GPU 插槽，防止殭屍任務永久鎖死主機。
4. **遙測提早釋放**（`backend/app/idle_release.py`，在第 3 步之前執行，`GCC_UNKNOWN_IDLE_RELEASE=false` 可關閉）：Agent 自己中斷串流（例如超過 `timeout_seconds`）時無法證明推論已停止，任務會進入 `unknown`。若主機硬體遙測能直接證明 GPU 已回到待機，就不必等 300 秒，立即結案為 `failed`（或 `cancelled`）並在事件中記下證據。以下**全部**成立才釋放，否則照第 3 步等待：
   - 是已進入 `generating` 階段的 LLM 文字推論：排除 `model_action`、資源回收、生圖、ComfyUI、Digital KOL 與 embedding。載入權重時 GPU 也接近閒置，不能以此判斷。
   - 是該主機（單卡綁定時為該張卡）唯一的占用者。
   - 任務執行期間至少有 3 筆取樣，且 GPU 功耗明顯高於待機。
   - 轉為 `unknown` 之後連續 3 筆取樣（跨度 ≥ 8 秒，最新一筆在 20 秒內）都是：GPU 使用率 ≤ 2%，且功耗 ≤ min（待機基準 + 15W，執行時功耗中位數 × 0.6）。待機基準是該卡過去 24 小時功耗的第 5 百分位，至少需 60 筆樣本。
   - 不能只看使用率：實測 RTX 4090 跑 27B 模型解碼時使用率只有約 10%，跟閒置時差不多；功耗則是生成時約 80W、待機約 20W。實測也確認 LM Studio 在用戶端斷線後 6 秒內就停止生成。
5. **無進度看門狗**（`backend/app/stall_watch.py`，在第 4 步之前執行，`GCC_STALL_SECONDS` 預設 **900 秒**，設 0 關閉）：第 1 步的 `pulse` 不看生成進度，執行卡死時租約仍會一直續下去（曾觀察到三台主機的工作同時卡在 `generating` 約 10 小時）。中央 API 在每次「有進度」的回報記下時間（帶 `runtime_state`、訊息、進度增加或狀態變更；單純續約不算），存在 `runtime_state.last_progress_at`，公開的工作資料不顯示這個欄位。LLM 文字推論超過門檻沒有進度時改為 `unknown`，並標記 `runtime_state.stalled_at`；之後由第 4 步或第 3 步處理，不自動重送。被標記的任務，單純續約不會恢復成 `running`，真正的進度回報才會。

---

### 7.1 推論端點無法連線（`endpoint_unreachable`）

- 連線階段失敗（`httpx.ConnectError` / `ConnectTimeout`）代表請求從未送出，推論端不可能仍在執行。Agent 拋出 `EndpointUnreachable`，直接回報 `failed`（`runtime_state.error_code = 'endpoint_unreachable'`），立即釋放工作槽，不進入 `unknown` 與 300 秒保留。
- 這類失敗不計入節點與模型熔斷器的連續失敗次數：它反映的是網路路徑（防火牆、綁定位址、程序已停止），不是主機推論失敗。
- 遠端多卡主機的每卡副本在主機端以 SSH 確認就緒；中央端的遠端 worker 另外從自身（請求實際來源）以 TCP 連線探測副本埠號，無法連線者在回報中標記 `reachable: false`，排程不再把該卡作為副本目標。派送前 worker 也會再探測一次，失敗即以 `endpoint_unreachable` 結案並在訊息中提示檢查防火牆。

### 7.2 派工回應遺失（`backend/app/lost_claims.py`）

`/claim` 先在資料庫把任務記為 `running`，Agent 才收到回應。回應若遺失（API 太慢、連線中斷、Agent 被終止），就沒有人執行這個任務。

- **不派給已離開的 Agent**：Agent 最多等 10 秒。`/claim` 超過 `CLAIM_ANSWER_S`（9 秒）就整筆復原並回傳 `job: null`，任務留在佇列。
- **辨認遺失的派工**：認領時在 `runtime_state.claim_unanswered` 做記號，第一次被接受的回報會清除它。Agent 收到任務後每 5 秒續約，所以記號還在、租約已過期 10 秒以上、主機在那之後仍有心跳，就代表任務沒有被執行。心跳與回報出自同一個 Agent 程序，網路中斷時兩者會一起停止，不會誤判。
- **處理**：退回佇列重新派送，約在派工後 40–50 秒。已要求取消的任務直接結案為 `cancelled`。連續遺失 4 次則結案為 `failed`，任何一次回報都會把次數歸零。
- 沒有等到心跳時，租約過期 30 秒後照舊轉為 `unknown`；主機恢復心跳後再退回佇列。
- **曾經回報過的任務不適用**，仍依第 7 節處理。若舊的執行其實還在，它的下一次回報會得到 409 並停止。

## 8. 除錯與可觀測性介面

| 用途 | REST API | MCP 工具 |
| :--- | :--- | :--- |
| 查看即時叢集狀態、每台主機空閒 GPU 與近期決策 | `GET /api/scheduler/state` | `get_scheduler_state` |
| 模擬某模型／SLA／前綴會派去哪一台與各維度分數 | `POST /api/scheduler/simulate` | `simulate_dispatch` |
| 解釋某筆排隊中任務在每台主機受阻的詳細原因 | `GET /api/jobs/{job_id}/explain` | `explain_wait` |
| 查詢或調整策略模式與權重 | `GET/PUT /api/scheduler/policy` | — |
| 每筆工作的排程時間線與基線統計（排隊、TTFT、完成、冷載入、SLO） | `GET /api/scheduler/timeline` | — |
| 主機有認領請求卻未派工的原因（每台每 60 秒一筆彙總） | `GET /api/scheduler/decisions?action=blocked` | — |
