# MCP 功能參考手冊

這份手冊說明 GPU Control Center 的 MCP Server 能做哪些事：23 個工具、3 個 Resources、2 個 Prompts，每一項的用途、權限、參數與範例。

- 如何連線、發行 Token、設定各家 Agent，請看 [MCP 接入指南](mcp.md)。
- 不想寫程式也能用：命令列工具 `gpucc` 與 Claude Code Skill，見[第 8 節](#8-命令列工具與-skill)。
- 所有 MCP 呼叫都經過中央 API 與同一個 PostgreSQL 佇列，在 Web Console 的「任務與排程」即時可見；MCP 不另外保存任務狀態。

---

## 目錄

1. [能力總覽](#1-能力總覽)
2. [權限角色](#2-權限角色)
3. [工具詳細說明](#3-工具詳細說明)
   - [3.1 查詢主機與模型](#31-查詢主機與模型)
   - [3.2 文字推論](#32-文字推論)
   - [3.3 影像生成](#33-影像生成)
   - [3.4 任務管理](#34-任務管理)
   - [3.5 排程器](#35-排程器)
   - [3.6 能耗與硬體監控](#36-能耗與硬體監控)
   - [3.7 主機與模型管理（admin）](#37-主機與模型管理admin)
4. [Resources 與 Prompts](#4-resources-與-prompts)
5. [常見流程](#5-常見流程)
6. [行為規則與限制](#6-行為規則與限制)
7. [常見錯誤](#7-常見錯誤)
8. [命令列工具與 Skill](#8-命令列工具與-skill)

---

## 1. 能力總覽

| 類別 | 工具 | 權限 | 一句話說明 |
| --- | --- | --- | --- |
| 查詢 | `list_nodes` | read | 主機 GPU 顯存、使用率、溫度、功耗、常駐模型、目前佔用工作槽的任務 |
| 查詢 | `list_models` | read | 依執行器、可用狀態、模型類型篩選模型 |
| 查詢 | `list_resources` | read | 主機、模型、總覽的完整快照（舊版相容） |
| 文字推論 | `run_inference` | infer | **單輪推論主力工具**：送出、等待、直接回傳文字 |
| 文字推論 | `chat` | infer | 多輪對話：傳入完整對話歷史，回傳助理回覆 |
| 文字推論 | `submit_job` | infer | 非同步送出任務，立即回傳 `job_id` |
| 影像生成 | `generate_image` | infer | 透過 ComfyUI 生圖，等待完成並回傳 `artifact_id` |
| 影像生成 | `get_artifact` | read | 以 MCP 圖片內容回傳生成的圖片 |
| 任務 | `wait_for_job` | read | 在伺服端等待任務結束 |
| 任務 | `get_job` | read | 單一任務的狀態、輸出、事件時間軸 |
| 任務 | `list_jobs` | read | 近期任務清單，可依狀態與來源篩選 |
| 任務 | `explain_wait` | read | 為什麼還在排隊：排名、可用主機、阻擋原因 |
| 任務 | `cancel_job` | infer | 取消任務 |
| 任務 | `retry_job` | infer | 以原參數重試失敗或已取消的任務 |
| 排程器 | `get_scheduler_state` | read | 排程策略、主機健康、公平壓力、派送計畫、決策日誌 |
| 排程器 | `simulate_dispatch` | read | 試算請求會派到哪台主機（不實際入列） |
| 監控 | `get_energy_analytics` | read | 功耗、用電度數、電費估算、CO₂、逐卡與逐模型能耗 |
| 監控 | `get_hardware_events` | read | 硬體告警（過熱、顯存壓力、主機離線等） |
| 監控 | `get_hardware_analytics` | read | 溫度、使用率、顯存歷史摘要與健康分數 |
| 管理 | `manage_model` | admin | 在指定主機載入或卸載模型 |
| 管理 | `set_default_runtime` | admin | 切換主機預設執行器 |
| 管理 | `set_node_maintenance` | admin | 開關主機維護模式 |
| 管理 | `acknowledge_hardware_events` | admin | 確認硬體告警 |

---

## 2. 權限角色

每個 Token 有一個角色，高階角色包含低階角色的所有權限：

| 角色 | 能做的事 | 適合對象 |
| --- | --- | --- |
| `read` | 所有查詢工具、Resources、讀取成品 | 監控機器人、看板 |
| `infer` | `read` ＋ 推論、生圖、取消、重試 | **大多數 Agent（建議預設）** |
| `admin` | `infer` ＋ 模型載入／卸載、維護模式、預設執行器、確認告警 | 維運自動化 |

- 權限不足時，工具會回傳錯誤：`Permission denied: this action requires 'infer' role ...`
- Token 若綁定了 `source_tag`，送出的任務 `source` 一律被鎖定為該值（傳入的 `source` 參數會被忽略），用於 Fair-Share 公平排程；Agent 無法冒用其他來源。
- 尚未發行任何 Token 時，本機連線免驗證（預設為 `admin`）。發行第一組 Token 後，所有連線都必須帶 Token。

---

## 3. 工具詳細說明

參數表中「預設」欄留空代表必填。數值範圍以伺服端驗證為準，超出範圍會直接被拒絕。

### 3.1 查詢主機與模型

#### `list_nodes` — 主機狀態 `read`

| 參數 | 型別 | 預設 | 說明 |
| --- | --- | --- | --- |
| `compact` | bool | `true` | 精簡格式；`false` 回傳完整原始資料 |
| `include_offline` | bool | `true` | 是否包含離線主機 |

回傳每台主機的 `status`、`maintenance`、`default_runtime`、CPU／RAM、每張 GPU 的 `memory_used_mb` / `memory_free_mb` / `utilization_pct` / `temperature_c` / `power_w`、各執行器常駐模型，以及 `active_job`（目前佔用工作槽的任務）。

```python
list_nodes(include_offline=False)
```

#### `list_models` — 模型目錄 `read`

| 參數 | 型別 | 預設 | 說明 |
| --- | --- | --- | --- |
| `runtime` | `all` / `ollama` / `lmstudio` / `comfyui` / `vllm` / `llamacpp` / `demo` | `all` | 依執行器篩選 |
| `only_available` | bool | `true` | 只列在線主機上可用的模型 |
| `only_llm` | bool | `false` | 只列可做文字推論的 LLM |
| `include_hidden` | bool | `false` | 包含在 GUI 中隱藏的模型 |

每個模型都有 `model_type`：`llm`、`embedding`、`reranker`、`audio`，ComfyUI 另有 `checkpoint`、`diffusion`、`diffusion_gguf`、`text_encoder` 等。**只有 `llm` 能拿來做文字推論**；ComfyUI 生圖使用 `checkpoint` / `diffusion` / `diffusion_gguf`。

```python
list_models(runtime="lmstudio", only_llm=True)
list_models(runtime="comfyui")
```

#### `list_resources` — 完整快照 `read`

無參數。一次回傳 `nodes`、`models`、`overview` 的完整原始資料。資料量較大，一般情況請改用 `list_nodes` / `list_models`。

---

### 3.2 文字推論

三個推論工具共用下列**生成參數**（皆為選填）：

| 參數 | 範圍 | 說明 |
| --- | --- | --- |
| `max_tokens` | 1–32768 | 最多生成的 token 數（含思考內容，見[第 6 節](#6-行為規則與限制)） |
| `system_prompt` | ≤16000 字 | 系統提示詞 |
| `temperature` | 0–2 | 取樣溫度 |
| `top_p` | 0–1 | nucleus 取樣 |
| `seed` | 0–2147483647 | 固定亂數種子以重現結果 |
| `stop` | 字串或字串陣列 | 停止序列（最多 16 個） |
| `num_ctx` | 256–262144 | 上下文長度 |
| `think` | bool | 開關模型思考；`false` 會直接回答 |
| `reasoning_effort` | `off` / `on` / `low` / `medium` / `high` | 思考強度；`off` 等同 `think=false` |

`run_inference` 與 `submit_job` 另外支援 `top_k`、`min_p`、`repeat_penalty`、`presence_penalty`、`frequency_penalty`。

以及共用的**排程參數**：

| 參數 | 說明 |
| --- | --- |
| `priority` | 0–10，數字越大越優先 |
| `sla_class` | `realtime` / `interactive` / `standard` / `batch` / `background` |
| `deadline_seconds` | 期望完成期限（5–86400 秒），影響排序 |
| `preferred_node_id` | 偏好派送的主機 |
| `fallback_models` | 主模型不可用或忙碌時可改用的模型清單（最多 5 個） |
| `allow_defer` | 是否允許排程器延後派送 |
| `source` | 來源標記；使用綁定 `source_tag` 的 Token 時會被覆寫 |

#### `run_inference` — 單輪推論（推薦） `infer`

送出任務、在伺服端等待完成、直接回傳文字。

| 專屬參數 | 預設 | 說明 |
| --- | --- | --- |
| `prompt` | — | 提示詞（必填，≤32000 字） |
| `model` | 自動挑選 | 省略時自動挑一個在線、可用、符合主機預設執行器的 LLM |
| `timeout_seconds` | 120 | 最長等待秒數（5–600） |
| `name` | `Agent inference` | 任務名稱，顯示在佇列中 |

```python
run_inference(
    prompt="用三點整理這份 log 的錯誤原因：...",
    model="lmstudio:qwen3.8-27b",
    system_prompt="你是資深 SRE，用繁體中文回答",
    max_tokens=1024,
    temperature=0.3,
    think=False,
    sla_class="interactive",
    fallback_models=["lmstudio:qwen3.5-9b"],
)
```

回傳欄位：

| 欄位 | 說明 |
| --- | --- |
| `job_id` | 任務 ID |
| `status` | `completed` / `failed` / `cancelled` / `unknown`；逾時則為當下狀態 |
| `completed` | 是否成功完成 |
| `timed_out` | 是否超過 `timeout_seconds` 仍未結束 |
| `text` | 生成文字 |
| `tokens_per_second` | 生成速度 |
| `model` / `node_id` / `source` | 實際使用的模型、主機、來源 |
| `result` | 完整結果（含 `thinking` 思考內容、`ttft_ms` 等） |
| `error` | 失敗原因 |
| `explanation` | 逾時時附上排隊原因（同 `explain_wait`） |

> 逾時不代表任務失敗：任務仍在佇列或執行中，可用回傳的 `job_id` 搭配 `wait_for_job` 繼續等。

#### `chat` — 多輪對話 `infer`

傳入完整對話歷史，回傳下一句助理回覆。

| 專屬參數 | 預設 | 說明 |
| --- | --- | --- |
| `messages` | — | 必填，1–200 則，格式 `[{"role": "system"\|"user"\|"assistant", "content": "..."}]` |
| `model` | 自動挑選 | 同 `run_inference` |
| `session_id` | — | 對話識別碼；多輪沿用同一個值，排程器會優先派到已有此對話快取的主機 |
| `timeout_seconds` | 120 | 5–600 |
| `name` | `Agent chat` | 任務名稱 |

```python
history = [
    {"role": "user", "content": "我叫小明，記住。"},
    {"role": "assistant", "content": "好的，小明。"},
    {"role": "user", "content": "我叫什麼名字？"},
]
res = chat(messages=history, session_id="conv-42", max_tokens=1024)
# 繼續對話：把回覆加回歷史
history.append({"role": "assistant", "content": res["text"]})
```

回傳格式同 `run_inference`。對話至少要有一則非空的 `user` 或 `assistant` 訊息；`role` 只接受 `system`、`user`、`assistant`。

#### `submit_job` — 非同步送出 `infer`

立即回傳任務資料（含 `id`），不等待完成。適合長任務、批次或同時送出多筆。

| 專屬參數 | 預設 | 說明 |
| --- | --- | --- |
| `name` | — | 必填 |
| `model` | — | 必填，需為 `list_models` 中的確切 ID |
| `prompt` | `""` | LLM 任務必填 |
| `max_tokens` | 256 | |
| `steps` | 20 | ComfyUI 任務步數 |

```python
job = submit_job(name="週報摘要", model="lmstudio:qwen3.5-9b",
                 prompt="...", max_tokens=2048, sla_class="batch")
wait_for_job(job["id"], timeout_seconds=600)
```

---

### 3.3 影像生成

#### `generate_image` — ComfyUI 生圖 `infer`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `prompt` | — | 必填 |
| `model` | 自動挑選 | 省略時用第一個可用的 ComfyUI checkpoint／diffusion 模型；可寫 `comfyui:xxx` 或只寫檔名 |
| `negative_prompt` | — | 反向提示詞 |
| `width` / `height` | 1024 | 256–2048 |
| `steps` | 20 | 1–100 |
| `cfg` | 7.0 | 1–20 |
| `seed` | 隨機 | 固定種子以重現 |
| `sampler_name` / `scheduler` | ComfyUI 預設 | 例如 `euler`、`karras` |
| `batch_size` | 1 | 1–4 |
| `lora_name` / `lora_strength` | — | 套用 LoRA |
| `timeout_seconds` | 300 | 10–600 |
| `priority` / `sla_class` / `preferred_node_id` / `source` / `name` | | 同文字推論 |

```python
img = generate_image(
    prompt="a red cube on marble, studio light",
    width=1024, height=1024, steps=25, seed=42,
)
# img["images"] = [{"artifact_id": "...", "url": "/api/artifacts/...", "width": 1024, ...}]
```

回傳 `job_id`、`status`、`completed`、`timed_out`、`model`、`node_id`、`images`（每張圖的 `artifact_id`、`url`、尺寸等）、`seed`、`error`。

#### `get_artifact` — 取得生成的圖片 `read`

| 參數 | 說明 |
| --- | --- |
| `artifact_id` | 必填，UUID，來自 `generate_image` 或 `get_job` 的 `images` |

回傳兩段內容：一段 JSON 中繼資料（`mime_type`、`size_bytes`、`url`），一段 **MCP 圖片內容**，支援影像的 Agent（如 Claude）可以直接看到圖片。

- 超過 8 MB 或非圖片的成品只回傳中繼資料與下載網址。
- 下載網址需要 Web Console 或 API 的存取權限。

```python
get_artifact(img["images"][0]["artifact_id"])
```

---

### 3.4 任務管理

任務狀態：`queued`（排隊）→ `running`（執行中）→ `completed` / `failed` / `cancelled`；另有 `cancelling`（取消中，等待確認）與 `unknown`（主機未確認結果，見[第 6 節](#6-行為規則與限制)）。

#### `wait_for_job` — 等待任務結束 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `job_id` | — | 必填 |
| `timeout_seconds` | 60 | 1–600 |
| `poll_interval_seconds` | 0.5 | 0.2–5 |

等待期間會送出 MCP 進度通知。回傳格式同 `run_inference`。

#### `get_job` — 任務詳情 `read`

回傳任務完整資料：參數、狀態、進度、執行中的即時輸出（`runtime_state.text`）、最終 `result`、`error`，以及 `events` 事件時間軸（建立、派送原因、載入、完成等）。

```python
get_job("82ebb71e-55b6-40b7-841d-9551d5f236ec")
```

#### `list_jobs` — 任務清單 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `status` | 全部 | `queued` / `running` / `cancelling` / `completed` / `failed` / `cancelled` / `unknown` |
| `source` | 全部 | 依來源篩選 |
| `limit` | 20 | 1–100 |

每筆含 `id`、`name`、`source`、`model`、`status`、`progress`、`node_id`、`priority`、時間戳、`error`、`preview_text`（輸出前 240 字）。

```python
list_jobs(status="queued")
list_jobs(source="claude-code", limit=50)
```

#### `explain_wait` — 為什麼還在排隊 `read`

回傳任務目前的排隊名次、相容主機、佔用工作槽的任務、未確認的執行，以及阻擋原因。**不提供預估完成時間**，因為系統不保證 ETA。

#### `cancel_job` — 取消 `infer`

- 排隊中：立即取消。
- 執行中：送出取消請求，狀態變成 `cancelling`，等主機確認停止後才會釋放工作槽。
- 模型載入／卸載任務送出後不能取消。

#### `retry_job` — 重試 `infer`

只能重試 `failed` 或 `cancelled` 的推論任務。會以原提示詞與參數建立一筆新任務（新的 `job_id`）。

---

### 3.5 排程器

#### `get_scheduler_state` — 排程器狀態 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `decision_limit` | 20 | 回傳最近幾筆派送決策（1–100） |

回傳目前排程策略與權重、各主機健康度與熱模型、各來源的公平壓力、即時派送計畫、最近的派送決策日誌。

#### `simulate_dispatch` — 試算派送 `read`

用目前的即時叢集狀態試算一筆請求會派到哪台主機，**不會真的入列**。

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `model` | — | 必填 |
| `sla_class` | `standard` | |
| `priority` | 0 | |
| `max_tokens` | 256 | 1–2048 |
| `deadline_seconds` / `preferred_node_id` / `fallback_models` / `allow_defer` / `source` | | 同推論 |

回傳選中的主機、評分拆解（顯存、算力、閒置度、溫度、公平壓力、快取親和等）與決策動作。

```python
simulate_dispatch(model="lmstudio:qwen3.8-27b", sla_class="interactive")
```

---

### 3.6 能耗與硬體監控

#### `get_energy_analytics` — 能耗與電費 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `range` | `24h` | `1h` / `6h` / `24h` / `7d` / `30d` / `90d` / `all` |
| `node_id` | 全部 | 限定單一主機 |
| `include_simulated` | `false` | 是否包含 Demo 模擬數據 |

回傳即時功耗、區間用電度數、依時間電價估算的電費、CO₂、逐主機／逐卡／逐模型能耗與建議。

```python
get_energy_analytics(range="7d")
```

#### `get_hardware_events` — 硬體告警 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `severity` | `all` | `info` / `warning` / `critical` |
| `node_id` | 全部 | 限定單一主機 |
| `only_unacknowledged` | `false` | 只看尚未確認的告警 |
| `limit` | 50 | 1–500 |
| `include_simulated` | `false` | |

回傳 `count`、`unacknowledged`（未確認數量）與 `events`（新到舊，含 `id`、`severity`、`event_type`、`message`、`gpu_index`、`acknowledged`、時間）。

```python
get_hardware_events(severity="critical", only_unacknowledged=True)
```

#### `get_hardware_analytics` — 硬體歷史分析 `read`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `range` | `24h` | 同上 |
| `node_id` | 全部 | |
| `gpu_index` | 全部 | 限定單一 GPU |
| `include_timeseries` | `false` | 是否回傳原始時序與溫度曲線（資料量大） |
| `include_simulated` | `false` | |

回傳叢集健康分數（0–100）、告警門檻、逐卡與逐主機的溫度／使用率／顯存統計、近期事件與建議。

---

### 3.7 主機與模型管理（admin）

#### `manage_model` — 載入或卸載模型 `admin`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `node_id` | — | 必填，主機 ID |
| `model` | — | 必填，模型 ID |
| `action` | — | 必填，`load` 或 `unload` |
| `gpu_indices` | 自動 | 指定 GPU（LM Studio / ComfyUI 支援） |
| `replace` | `false` | 載入前先卸載同主機上的其他模型 |
| `load_config` | — | LM Studio 載入設定：`context_length`、`gpu_offload_ratio`、`eval_batch_size`、`flash_attention`、`offload_kv_cache_to_gpu`、`kv_cache_quantization`、`keep_model_in_memory`、`try_mmap`、`seed` |
| `weight_dtype` / `clip_type` / `clip_device` | — | ComfyUI 載入選項 |
| `wait` | `false` | 是否等待操作完成 |
| `timeout_seconds` | 120 | 5–600 |
| `host_password` | — | 主機有設操作密碼時必填 |

模型操作也會進入中央佇列，與推論任務共用同一套排程。

```python
manage_model(
    node_id="gpu-host-01",
    model="lmstudio:qwen3.8-27b",
    action="load",
    load_config={"context_length": 32768, "flash_attention": True},
    wait=True,
)
```

#### `set_default_runtime` — 切換預設執行器 `admin`

| 參數 | 說明 |
| --- | --- |
| `node_id` | 主機 ID |
| `runtime` | `lmstudio` 或 `ollama` |

影響自動挑選模型時的偏好。

#### `set_node_maintenance` — 維護模式 `admin`

| 參數 | 說明 |
| --- | --- |
| `node_id` | 主機 ID |
| `enabled` | `true` 開啟、`false` 關閉 |

維護中的主機不會領取新任務；已在執行的任務不受影響。

#### `acknowledge_hardware_events` — 確認告警 `admin`

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `event_ids` | — | 要確認的告警 ID 清單 |
| `all_unacknowledged` | `false` | 一次確認全部未確認告警 |
| `node_id` | 全部 | 搭配 `all_unacknowledged` 限定主機 |

必須提供 `event_ids`，或明確設定 `all_unacknowledged=True`，避免誤將所有告警標為已處理。

```python
acknowledge_hardware_events(event_ids=["4f1c..."])
acknowledge_hardware_events(all_unacknowledged=True, node_id="workstation-02")
```

---

## 4. Resources 與 Prompts

### Resources（唯讀 JSON 快照，需 `read`）

| URI | 內容 |
| --- | --- |
| `gpu://overview` | 叢集總覽：在線主機數、任務統計、可用模型數 |
| `gpu://nodes` | 所有主機的精簡硬體與常駐模型快照（同 `list_nodes`） |
| `gpu://models` | 可用模型目錄（同 `list_models(only_available=True)`） |

適合直接附加到 Agent 的上下文，作為決策依據。

### Prompts

| 名稱 | 參數 | 用途 |
| --- | --- | --- |
| `cluster_health_check` | 無 | 引導 Agent 檢查在線／離線主機、GPU 狀態、卡住的任務、常駐模型與 24 小時電費，產出維運報告 |
| `run_local_llm` | `task`、`preferred_runtime`（預設 `auto`） | 引導 Agent 先挑選可用的本機 LLM，再用 `run_inference` 完成指定任務 |

---

## 5. 常見流程

### 快速問一個問題

```python
run_inference(prompt="解釋 KV cache 是什麼", max_tokens=800, think=False)
```

### 多輪對話

```python
history = [{"role": "user", "content": "幫我規劃一個三天的東京行程"}]
r = chat(messages=history, session_id="trip-1", max_tokens=2000)
history += [{"role": "assistant", "content": r["text"]},
            {"role": "user", "content": "第二天改成去鎌倉"}]
r = chat(messages=history, session_id="trip-1", max_tokens=2000)
```

### 生圖並查看

```python
img = generate_image(prompt="isometric server room, soft light", seed=7)
get_artifact(img["images"][0]["artifact_id"])
```

### 批次處理

```python
ids = [submit_job(name=f"摘要 {i}", model="lmstudio:qwen3.5-9b",
                  prompt=doc, max_tokens=1024, sla_class="batch")["id"]
       for i, doc in enumerate(docs)]
results = [wait_for_job(i, timeout_seconds=600) for i in ids]
```

### 任務卡住時排查

1. `get_job(job_id)`：看事件時間軸，確認停在哪一步。
2. `explain_wait(job_id)`：還在排隊的話，看排名與阻擋原因。
3. `list_nodes()`：看目標主機是否在線、是否被其他任務佔用工作槽。
4. 不需要了就 `cancel_job(job_id)`。

### 每日健康巡檢

1. 執行 `cluster_health_check` prompt，或依序呼叫 `list_nodes`、`list_jobs(status="unknown")`、`get_energy_analytics`。
2. `get_hardware_events(only_unacknowledged=True)` 檢查未處理告警。
3. `get_hardware_analytics(range="24h")` 查看健康分數與建議。
4. 處理完後（需 admin）用 `acknowledge_hardware_events` 確認告警。

### 送出前先試算

```python
simulate_dispatch(model="lmstudio:qwen3.8-27b", sla_class="interactive")
# 確認會派到哪台、是否需要冷載入，再決定是否指定 preferred_node_id 或換模型
```

---

## 6. 行為規則與限制

**排程**

- 每台主機同時只執行一個任務（一個工作槽）。系統**不保證**特定 GPU 配置或硬性顯存預留。
- 系統不提供預估完成時間；`explain_wait` 只說明目前的排隊狀況。
- 冷載入模型（尚未常駐）需要額外時間，大模型可能需數十秒。可先用 `manage_model` 預載，或用 `simulate_dispatch` 確認。

**`unknown` 狀態**

- 主機在執行期間失聯、未在租約時間內回報時，任務會變成 `unknown`。
- `unknown` 任務**會繼續佔用該主機的工作槽**，直到主機回報結果為止，系統不會自動重新派送，以免重複執行。唯一的例外是主機從未收到的派工：任務沒有執行過，會自動退回佇列。
- 主機離線不代表任務已停止；請勿假設它已結束。

**思考模型**

- 會思考的模型（如 Qwen3.5、GPT-OSS）的思考內容也會消耗 `max_tokens`。`max_tokens` 太小時，可能在給出答案前就用完，導致 `text` 為空、`result.thinking` 有內容。
- 不需要思考過程時，請設 `think=False` 或 `reasoning_effort="off"`；需要思考時，請把 `max_tokens` 調大（建議 1000 以上）。

**模型類型**

- 只有 `model_type="llm"` 的模型能做文字推論；`embedding`、`reranker`、`audio` 模型只能載入或卸載。
- 自動挑選模型時只會挑 `llm`，且會略過隱藏的模型。

**取消**

- 執行中的任務要等主機在生成邊界確認停止，才會釋放工作槽。
- 模型載入／卸載操作一旦送出就無法取消。

**資料量與時間上限**

- 推論與等待的 `timeout_seconds` 上限為 600 秒；逾時後任務仍會繼續，可再用 `wait_for_job` 等待。
- `get_artifact` 直接回傳的圖片上限為 8 MB。
- 提示詞上限 32000 字，系統提示詞上限 16000 字，對話最多 200 則訊息。

**模擬數據**

- Demo 模式的數據與執行結果都會明確標記為模擬（`simulated`）。能耗與硬體工具預設排除模擬數據，需要時設 `include_simulated=True`。

---

## 7. 常見錯誤

| 錯誤訊息 | 原因 | 處理方式 |
| --- | --- | --- |
| `Permission denied: this action requires 'infer' role` | Token 權限不足 | 換用較高權限的 Token |
| `Unknown model; select one from /api/models` | 模型 ID 不存在或主機離線 | 用 `list_models` 取得正確 ID |
| `此模型不支援文字推論，僅提供載入與卸載。` | 對非 LLM 模型做推論 | 改用 `model_type="llm"` 的模型 |
| `No available LLM model to auto-select` | 沒有在線且可用的 LLM | 檢查主機狀態，或明確指定 `model` |
| `job_id must be a UUID returned by submit_job` | `job_id` 格式錯誤 | 使用工具回傳的完整 UUID |
| `Invalid node_id` | 主機 ID 格式錯誤 | 用 `list_nodes` 取得正確 ID |
| `Central API returned HTTP 403` | 主機有操作密碼保護 | `manage_model` 帶入 `host_password` |
| `Central API returned HTTP 429` | 該來源超過佇列配額 | 稍後再送，或降低送出頻率 |
| `Central API is unavailable` | 中央 API 無法連線 | 檢查服務狀態；此時沒有任何新任務被建立 |
| 回傳 `timed_out: true` | 等待超過 `timeout_seconds` | 任務仍在進行，用 `wait_for_job` 繼續等待 |
| `text` 為空但 `completed: true` | 思考內容用完 `max_tokens` | 設 `think=False` 或加大 `max_tokens` |

---

## 8. 命令列工具與 Skill

### 8.1 `gpucc` 命令列工具

`gpucc` 隨 `mcp-package` 一起安裝。它呼叫的就是本手冊的 MCP 工具，因此 Token 權限、來源標記與佇列完全相同。

```bash
# 免安裝直接執行
uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc nodes
# 或安裝成常駐指令
uv tool install "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package"

export GPU_CONTROL_CENTER_MCP_URL=http://<host>:8090/mcp   # 預設 http://localhost:8090/mcp
export GPU_CONTROL_CENTER_MCP_TOKEN=gcc_mcp_YOUR_TOKEN
```

| 指令 | 對應工具 | 說明 |
| --- | --- | --- |
| `gpucc nodes` | `list_nodes` | 主機、每張 GPU 的顯存／使用率／溫度／功耗、佔用工作槽的任務 |
| `gpucc models [--llm] [--runtime lmstudio]` | `list_models` | 模型目錄 |
| `gpucc ask "提示詞" [-m 模型] [--no-think]` | `run_inference` | 單輪問答；從 stdin 輸入的內容會附加在提示詞後 |
| `gpucc chat [-m 模型]` | `chat` | 互動式多輪對話，`/reset` 清除歷史、`/exit` 離開 |
| `gpucc image "提示詞" -o out.png` | `generate_image` ＋ `get_artifact` | 生圖並存檔 |
| `gpucc artifact ID -o 檔名` | `get_artifact` | 儲存成品 |
| `gpucc jobs [--status queued]` | `list_jobs` | 近期任務 |
| `gpucc show ID` | `get_job` | 任務詳情與事件時間軸 |
| `gpucc wait ID` / `explain ID` / `cancel ID` / `retry ID` | 對應任務工具 | 只要輸入能唯一辨識的 ID 前綴即可 |
| `gpucc energy [--range 7d]` | `get_energy_analytics` | 功耗與電費 |
| `gpucc hw events [--unacked]` / `gpucc hw stats` | `get_hardware_events` / `get_hardware_analytics` | 硬體告警與歷史摘要 |
| `gpucc tools` | — | 列出伺服器提供的所有工具 |
| `gpucc call 工具 key=value ...` | 任一工具 | 直接呼叫任何工具，值會盡量以 JSON 解析 |

範例：

```bash
gpucc ask "解釋 KV cache" --no-think
cat app.log | gpucc ask "用三點整理錯誤原因" -m lmstudio:qwen3.5-9b
gpucc image "isometric server room, soft light" --seed 7 -o room.png
gpucc call simulate_dispatch model=lmstudio:qwen3.8-27b sla_class=interactive
gpucc jobs --status unknown --json | jq '.jobs[].id'
```

- 所有指令都可加 `--json` 輸出原始 JSON，方便寫腳本。
- 結束碼：`0` 成功；`1` 錯誤或任務失敗；`2` 超過 `--timeout` 仍在執行（任務會繼續，可用 `gpucc wait ID` 接著等）。
- `ask` / `chat` 預設 `--max-tokens 1024`、`--timeout 300`。只要答案不要思考過程時請加 `--no-think`。

### 8.2 Claude Code Skill

Repo 內的 [`skills/gpu-control-center/SKILL.md`](../skills/gpu-control-center/SKILL.md) 教 Claude 何時、如何使用這套工具：選對模型、處理思考模型的 `max_tokens`、多輪對話沿用 `session_id`、不擅自取消他人任務、管理操作先確認、不虛構 ETA 等。已連上 MCP 時它會用 MCP 工具，沒連上時改用 `gpucc`。

安裝（擇一）：

```bash
# 所有專案都可用（個人層級）
mkdir -p ~/.claude/skills && cp -r skills/gpu-control-center ~/.claude/skills/

# 只在某個專案使用
mkdir -p <專案>/.claude/skills && cp -r skills/gpu-control-center <專案>/.claude/skills/
```

安裝後直接用自然語言即可，例如「用本機 qwen 幫我摘要這份文件」、「GPU 現在狀況如何」、「我的任務為什麼還沒跑」。
