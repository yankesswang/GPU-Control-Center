<div align="center">

# GPU Control Center

### 別再讓 Claude Code、聊天機器人與 ComfyUI 互搶你的本機顯卡了。

**免搬模型、直連既有 Ollama / LM Studio / ComfyUI / vLLM / llama.cpp — 跨 Linux、macOS Apple Silicon 與 Windows 的自託管 OpenAI（`/v1`）＋ Anthropic（`/v1/messages`）＋ MCP 中央排程、`gpucc` CLI，以及真實電費 vs. 雲端省錢儀表板。**

[![CI](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml/badge.svg)](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![APIs](https://img.shields.io/badge/API-OpenAI%20%2Fv1%20%2B%20Anthropic%20%2Fv1%2Fmessages-10A37F)](docs/external-api.md)
[![MCP Ready](https://img.shields.io/badge/MCP-23%20Tools%20%7C%20gpucc%20CLI%20%2B%20Skill-6E56CF)](docs/mcp.md)
[![Observability](https://img.shields.io/badge/Observability-TOU%20電費%20%2B%20Grafana-F46800)](deploy/grafana/dashboard.json)
[![Python + React](https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%20%2B%20PG17-3776AB)](backend/requirements.txt)

[English](README.md) | **繁體中文**

[30 秒免顯卡體驗](#30-秒立即體驗免-gpu) · [30 秒上手範例](#三種最順手的接入方式) · [動態排程演算法](#動態排程演算法怎麼自動幫你派工) · [壓測實測](#可重現多應用搶卡基準測試) · [工具比較](#與其他工具的差異) · [API 指南](docs/external-api.md) · [MCP 指南](docs/mcp.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — 20 秒完整功能導覽動畫" width="100%" />
</p>

### 介面一覽 — 5 大工作區完整畫面

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/overview-dashboard.png" alt="運算總覽儀表板 — 即時多卡遙測與執行中工作" width="100%" />
      <p align="center"><sub><strong>1. 運算總覽</strong> — 即時多卡負載、功耗瓦數、顯存、ComfyUI / LLM 常駐模型與磁碟用量</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/models-workspace.png" alt="模型工作區 — 跨執行器目錄、分類與顯存相容提示" width="100%" />
      <p align="center"><sub><strong>2. 模型管理</strong> — 整合 LM Studio / Ollama / ComfyUI 目錄、自動分類、拖曳指定 GPU 與顯存提醒</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/jobs-scheduler.png" alt="動態 Fair-Share 排程策略與主機健康監控" width="100%" />
      <p align="center"><sub><strong>3. 動態 Fair-Share 排程器</strong> — 7 種路由策略、SLA 分級、主機健康評分與公平壓力即時監控</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/scheduler-and-energy.png" alt="電費功耗分析與自架省錢試算儀表板" width="100%" />
      <p align="center"><sub><strong>4. 電費與省錢 ROI</strong> — 真實時間電價帳單、尖離峰圖表，以及實測電費 vs. 雲端 API 省錢試算</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/hardware-history.png" alt="硬體歷史趨勢 — 溫度曲線、顯存與異常告警" width="100%" />
      <p align="center"><sub><strong>5. 硬體歷史監控</strong> — 長期溫度、負載與顯存時間軸，內建警戒／臨界門檻與異常狀態卡片</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-and-api-hub.png" alt="API 與 MCP 接入中心 — RBAC Token 與一鍵複製設定" width="100%" />
      <p align="center"><sub><strong>6. API 與 MCP 接入中心</strong> — 18 個 API 端點、23 個 MCP 工具、RBAC Token 與一鍵複製設定</sub></p>
    </td>
  </tr>
</table>

---

## 為什麼需要 GPU Control Center？

當你在 1–3+ 台本機或區網機器（例如 **RTX Linux/Windows 工作站 ＋ Mac Studio**）上同時跑 **Ollama**、**LM Studio**、**ComfyUI**、**vLLM** 與 **llama.cpp**，單人使用都很順——直到 Claude Code、Cursor、聊天機器人與夜間 ComfyUI 批次任務同時湧入：

| 沒有 GPU Control Center | 使用 GPU Control Center |
| :--- | :--- |
| 本機 GPU 顯存衝上 95% 或正在跑 ComfyUI → 新請求直接卡死或 OOM | **動態評分演算法自動將任務溢流至空閒的遠端算力**，或自動降級至健康執行器／備援模型 |
| 批次生圖直接卡死即時對話與 Coding Agent | **PostgreSQL Fair-Share SLA 佇列** ＋ 選用**協作式顯存交接**，保住即時互動回應速度 |
| 多台主機到處硬編碼 `:11434`、`:1234`、`:8188`、`:8000`、`:8080` | **單一 `/v1` OpenAI ＋ `/v1/messages` Anthropic ＋ `/mcp` 閘道**，內建 `model: "auto"`、Tool Calling、Embeddings 與 KV-Cache 親和路由 |
| 為了管理模型得轉換格式、搬移權重或掛載 Docker socket | **完全保留既有執行器與模型目錄** — 跨平台原生 Agent（Linux / macOS / Windows）或免安裝區網／SSH 納管 |
| 任務卡住找不到原因，也不知道 4090 / Mac Studio 每月燒了多少電費 | **可解釋排程**（`/explain`、Dry-Run 試算）、**TOU 電費與雲端 API 省錢 ROI**，並附一鍵匯入 **Grafana** 儀表板 |

---

## 三種最順手的接入方式

### 1. 讓 Claude Code 直連全家本機 GPU（`/v1/messages`）
```bash
# 開箱即用 — 本機未安裝的 claude-* 模型別名會自動路由至最佳可用本機 LLM
ANTHROPIC_BASE_URL=http://localhost:5180 \
ANTHROPIC_API_KEY=gcc_api_YOUR_TOKEN \
claude
```

### 2. 給 AI Agent 用：23 個 MCP 工具 ＋ 原生 Agent Skill ＋ `gpucc` CLI

| 你想做什麼（直接對 Agent 下口語指令，或在終端機執行） | MCP 工具（含 `read` / `infer` / `admin` 權限） | `gpucc` 終端機 CLI |
| :--- | :--- | :--- |
| **查機隊狀態**：各卡 VRAM、溫度、功耗、常駐模型與誰佔著工作槽 | `list_nodes`、`list_models`（`read`） | `gpucc nodes`、`gpucc models --llm` |
| **跑本機 LLM**：單輪問答或帶 KV-Cache 黏著的多輪對話 | `run_inference`、`chat`（`infer`） | `cat err.log \| gpucc ask "找根因" --no-think` |
| **呼叫 ComfyUI 生圖並直接看圖**：生圖並以 MCP 影像回傳檢視 | `generate_image` → `get_artifact`（`infer` / `read`） | `gpucc image "homelab rack, studio light" -o out.png` |
| **批次任務與佇列控制**：非同步送單、等待、取消或重試 | `submit_job`、`wait_for_job`、`cancel_job`、`retry_job` | `gpucc jobs`、`gpucc wait <id>`、`gpucc cancel <id>` |
| **排隊診斷與派工試算**：「我的任務為什麼還沒跑？會派到哪台？」 | `explain_wait`、`simulate_dispatch`、`get_scheduler_state` | `gpucc explain <id>` |
| **電費、省錢 ROI 與硬體告警**：用電度數、電費估算與過熱事件 | `get_energy_analytics`、`get_hardware_events`、`get_hardware_analytics` | `gpucc energy --range 7d`、`gpucc hw events` |
| **機隊維運管理**：載入／卸載模型、切換預設執行器、維護模式 | `manage_model`、`set_default_runtime`、`set_node_maintenance`（`admin`） | `gpucc call manage_model ...` |

- **MCP Server（23 工具 · 3 Resources · 2 Prompts）** — 讓 Claude Code、Cursor、Windsurf、Codex 與 Claude Desktop 透過 RBAC 分級 Token（`read` / `infer` / `admin`）直接操作你的 GPU 機隊：
  ```bash
  claude mcp add --transport http gpu-control-center \
    http://<host>:8090/mcp \
    --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"
  ```
- **內建 Agent Skill（[`skills/gpu-control-center/SKILL.md`](skills/gpu-control-center/SKILL.md)）** — 放進 Claude Code / Codex 的 skills 目錄，教會 Agent **正確操作共享顯卡的紀律**：絕不繞過中央佇列直打 `:11434`/`:8188`、避免思考模型把 `max_tokens` 吃光（自動帶 `think=False`）、多輪重用 `session_id` 提升 KV-Cache 命中、生圖後主動調 `get_artifact` 看圖，以及在卸載別人正在用的模型前先向你確認。
- **`gpucc` CLI（[`mcp-package/`](mcp-package/)）** — 免安裝（`uvx`）終端機工具，適合 Shell 管線、排程腳本、CI 或未接 MCP 的環境：
  ```bash
  alias gpucc='uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc'
  cat error.log | gpucc ask "用 3 點說明根本原因" --no-think
  gpucc image "isometric homelab server rack, glowing emerald LEDs" -o rack.png
  gpucc energy --range 7d
  gpucc explain <job_id>
  ```

### 3. 標準 OpenAI SDK 無痛切換（對話 ＋ Tool Calling ＋ Embeddings ＋ ComfyUI 生圖）
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

# 文字對話與 Tool Calling（透過 Fair-Share SLA 與 KV-Cache 工作階段親和排程）
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "用兩句話解釋什麼是 Fair-Share GPU 排程。"}],
    extra_headers={"X-GCC-SLA": "realtime", "X-GCC-Session-ID": "sess-demo"},
)

# 跨 Ollama / LM Studio / vLLM / llama.cpp 計算向量嵌入
vec = client.embeddings.create(model="auto", input="本機 RAG 文件切片")

# 透過 ComfyUI 生成圖片
img = client.images.generate(model="comfyui:auto", prompt="minimalist dark workstation", size="1024x1024")
```

---

## 核心功能

- **統一閘道（`/v1` ＋ `/api/v1` ＋ `/mcp`）**：
  - **OpenAI 相容**：`/v1/models`、`/v1/chat/completions`（SSE 串流、多模態視覺、`json_object`/`json_schema`、**Tool Calling** `tools`/`tool_choice`、`"model": "auto"` 與智慧能力別名 `auto:coding` / `auto:reasoning` / `auto:vision` / `auto:fast`）、**`/v1/embeddings`**（`float` 與 `base64`），以及由 ComfyUI 執行的 `/v1/images/generations`。
  - **Anthropic 相容**：**`POST /v1/messages`**（同步與 SSE 串流、`thinking`、`tool_use`/`tool_result`，以及 `claude-*` 別名自動對應本機 `auto`）與 `/v1/messages/count_tokens`。
  - **生產級原生 REST**：非同步任務（`wait: false`）、自訂 ComfyUI API Workflow（`input_images` ＋ `overrides`）、即時 SSE（`/api/v1/jobs/{id}/stream`）、`Idempotency-Key` 冪等防重送與 **HMAC-SHA256 簽章 Webhook**（`X-GCC-Signature`）。
  - **Agent 原生 MCP 中心**：**23 個 RBAC 分級工具**（`read`/`infer`/`admin`）、3 個 Resources（`gpu://overview`、`gpu://nodes`、`gpu://models`）、2 個 Prompts、Streamable HTTP ＋ `uvx` stdio 橋接（`mcp-package/`）、`gpucc` CLI 與內建 Agent Skill。
- **動態 Fair-Share 排程引擎（單一 PostgreSQL 佇列）**：
  - 綜合 **5 級 SLA**（`realtime` → `background`）、**多來源 Fair-Share 權重**、等待老化、期限急迫度、短任務優先、**Peak-EWMA TTFT 與吞吐學習**、**KV-Cache 前綴／工作階段局部性**、**逐節點與逐模型熔斷器**、**主機回應性保護**（RAM / Linux PSI / 逐卡 VRAM / 顯示輸出卡 / 高溫）、**有界自動閒置模型回收**與 **Dry-Run 試算模擬**（`/explain`）。
- **跨平台多執行器工作台**：
  - 直接納管既有 **Ollama**、**LM Studio**（含 Agent 直接管理 `llama-server` GGUF 推論）、**ComfyUI**、**vLLM** 與 **llama.cpp**，支援 **Linux**、**macOS Apple Silicon** 與 **Windows**；內建零安裝區網探測、**持久化 Ed25519 SSH Key 遠端遙測**、拖曳指定 GPU 載入、安全的**磁碟與模型檔案空間清理**、選用**協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**與每主機 `scrypt` 操作密碼鎖。
- **真實時間電價帳單、自架省錢 ROI 與 Grafana**：
  - **彈性電價引擎**：支援單一固定電價、台電 6 級累進、2/3 段時間電價（TOU），內建 `TW / US / EU / UK / JP / CN` 預設方案、基本月費、稅率、7×24 熱力圖、逐卡／逐模型成本歸因與 CSV 匯出。
  - **實測電費 vs. 雲端 API 省錢試算**：自動彙整區間內完成的本機 LLM tokens、embeddings 與 ComfyUI 生圖數量，對照可在電價設定中選擇範本（OpenAI／Anthropic／Google 官方定價）或自訂的 USD 雲端參考費率，於監控面板與 MCP `get_energy_analytics` 即時呈現淨省金額與節省倍率。
  - **Prometheus `/metrics` ＋ 開箱即用 Grafana 儀表板**：直接匯入 [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json) 即可上線監控。

---

## 動態排程演算法怎麼自動幫你派工？

GPU Control Center **不是**單純的輪詢代理（round-robin）或靜態監控面板。每一筆進來的請求都會依即時叢集遙測，經過**三階段動態排程演算法**決定要派給本機還是遠端主機：

```text
收到請求（/v1、/v1/messages、/api/v1、/mcp）
  │
  ├─ 第一階段 · 安全與健康保護閘（Admission Guards）
  │    派工前先濾除過載或不安全主機：PostgreSQL 單槽鎖（FOR UPDATE SKIP LOCKED）、
  │    RAM / Linux 記憶體 PSI、逐卡 VRAM 冷載入保護（若開啟 AUTO_VRAM_HANDOFF 且有閒置跨執行器
  │    顯存可讓出則自動放行）、GPU 硬性高溫上限、逐節點／逐模型熔斷器，以及尖峰電價延後（快過期時自動放行）。
  │
  ├─ 第二階段 · 多因子動態評分（總分 = 任務急迫度 + 節點適配度）
  │    • 任務急迫度：SLA 等級（realtime → background）＋ 優先權 ＋ 防飢餓等待老化
  │                  ＋ Deadline EDF 急迫度 − 多服務 Fair-Share 公平壓力 ＋ 短任務優先（SJF）
  │    • 節點適配度：常駐模型熱命中 / 單卡顯存容納 ＋ KV-Cache 與對話階段黏著
  │                  ＋ Peak-EWMA TTFT 與實測 tok/s ＋ 真實閒置度 ＋ 溫控健康度 ＋ 穩定度
  │    （介面提供 7 種策略一鍵切換：動態均衡、算力優先、閒置分散、低延遲、公平分配、熱模型、溫控節能）
  │
  └─ 第三階段 · 跨主機自動溢流、讓位與故障轉移
       • 本機滿載／顯存滿／過熱？優先自動轉派給空閒的遠端主機執行（有別台能跑就絕不隨便卸載本機模型）。
       • 較慢的主機先輪詢到？在 `route_reservation_s` 視窗內主動 `yield` 讓位給適配度更高的空閒主機。
       • 主模型不存在或熔斷？自動跨 `candidate_models` 或 `X-GCC-Fallback-Models` 故障轉移，
         每一筆派工評分與阻擋原因都能透過 `/explain` 與 Dry-Run 完整檢視。
```

| 常見真實場景 | 動態排程演算法會自動做什麼 |
| :--- | :--- |
| **本機 RTX 顯存滿了（≥94%）或正在跑 ComfyUI** | 立刻把新的 LLM 請求**自動溢流到空閒的遠端主機**（例如 Mac Studio 或第二台工作站），不卡隊也不強制清空本機模型。 |
| **多輪對話（`X-GCC-Session-ID`）或共用長系統提示詞** | 自動提高 KV-Cache 前綴與對話黏著分數，讓後續輪次優先回到還留有熱快取的同一台主機。 |
| **某個執行器或模型連續失敗 3 次** | 觸發**逐模型熔斷器**（冷卻 60 秒 → 半開探測），自動把流量切到同主機其他健康執行器或 `fallback_models`。 |
| **夜間批次洪水湧入，同時 Claude Code 在即時互動** | 透過 SLA 與 Fair-Share 讓 `realtime` / `interactive` 插隊先跑，同時以防飢餓老化確保批次任務最終一定完成。 |

---

## 可重現多應用搶卡基準測試

使用 `python3 scripts/benchmark_contention.py` 在單工作槽 **模擬 Demo 模式** 下實測（`model: demo.progress`、`balanced` 策略，同時併發 13 筆混合 SLA 任務：3 筆 `realtime` ＋ 4 筆 `interactive` ＋ 6 筆 `batch`，每筆 8 步 — *明確標記為模擬執行，非真實 GPU 推論*）：

| 應用來源 | SLA 等級 | 優先權 | 送出數 | 完成數 | 失敗數 | 排隊等待 p50 | 排隊等待 p95 | 端到端 p50 | 端到端 p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app-chat` | `realtime` | 9 | 3 | 3 | 0 | **3.72 s** | **3.75 s** | 7.77 s | 7.79 s |
| `app-image` | `interactive` | 5 | 4 | 4 | 0 | **3.82 s** | **4.53 s** | 7.86 s | 8.57 s |
| `app-nightly` | `batch` | 1 | 6 | 6 | 0 | 39.15 s | 48.24 s | 43.19 s | 52.28 s |

> 在多應用高壓搶卡下，即時互動（`realtime`）排隊等待中位數比背景批次洪水（`batch`）快了 **10.5 倍**，零失敗。60 秒內即可本機重現：`./scripts/demo.sh && python3 scripts/benchmark_contention.py`（亦可帶 `--model ollama:<模型名>` 實測真實顯卡）。

---

## 與其他工具的差異

| 功能項目 | **GPU Control Center** | llama-swap | LiteLLM | GPUStack | gpuq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 直連既有 Ollama / LM Studio / ComfyUI / vLLM（免搬模型） | ✅ | ✅ | ⚠️ *(僅代理)* | ❌ *(集中託管)* | ✅ |
| 多主機跨平台（Linux ＋ macOS ＋ Windows） | ✅ | ❌ | ❌ | ✅ | ❌ *(僅 Linux)* |
| OpenAI `/v1` ＋ Anthropic `/v1/messages` ＋ ComfyUI API | ✅ | ⚠️ *(OpenAI)* | ⚠️ *(僅 LLM)* | ⚠️ *(OpenAI)* | ❌ *(透傳原服務)* |
| 動態 Fair-Share 排程、SLA、KV-Cache 與跨機自動溢流 | ✅ *(每機 1 槽)* | ❌ | ⚠️ *(限流轉發)* | ✅ | ⚠️ *(逐卡租約)* |
| 內建 RBAC MCP Server（23 工具）＋ `gpucc` CLI ＋ Skill | ✅ | ❌ | ⚠️ *(MCP 閘道)* | ❌ | ❌ |
| 可解釋派工（`/explain` 與 Dry-Run 模擬器） | ✅ | ❌ | ❌ | ❌ | ❌ |
| 真實時間電價帳單、雲端省錢 ROI 與 Grafana 儀表板 | ✅ | ❌ | ⚠️ *(API 花費)* | ⚠️ *(GPU 監控)* | ❌ |
| 單機多槽硬性 VRAM 預留 / 併發塞卡 | ❌ *(每機 1 槽)* | ❌ | ❌ | ✅ | ✅ |

> **圖示說明**：✅ 原生支援 · ⚠️ 部分支援或定位不同層 · ❌ 非主打項目。  
> **最適合情境**：你已經在 1–3+ 台機器上跑著 Ollama / LM Studio / ComfyUI / vLLM / llama.cpp，想保留既有模型與執行器，直接加上統一 AI 閘道、動態排程與電費成本可視化，而不想搬家到重型叢集平台。

---

## 30 秒立即體驗（免 GPU）

不需 NVIDIA 顯卡，立刻啟動完整 Web Console、動態排程、電費與省錢試算、API/MCP 中心與 `/metrics`：

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/demo.sh    # 或：make demo
```

開啟 **`http://localhost:5180`**。*（Demo 模式會啟用 `ENABLE_DEMO=true`，所有模擬節點、指標與執行結果均明確標記 `simulated: true`。停止請執行 `./scripts/stop.sh`。）*

---

## 自託管快速開始（真實 GPU）

### 1. 啟動中央服務
需求：Docker Compose v2+ 與 Python 3.10+（不需在宿主機安裝 Node.js）。

```bash
# 方案 A — 從原始碼建置啟動
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/start.sh

# 方案 B — 拉取 GHCR 預建映像（最快啟動）
python3 scripts/ensure_env.py
docker compose -f compose.ghcr.yaml pull
docker compose -f compose.ghcr.yaml up -d
```

| 服務 | 預設網址 | 說明 |
| :--- | :--- | :--- |
| **Web Console（介面）** | `http://localhost:5180` | 雙語（`繁體中文` / `EN`）5 大工作區 |
| **OpenAI / Anthropic / REST** | `http://localhost:5180/v1` · `:5180/api/v1` | 同源 Nginx 代理（直連 API `:8088`） |
| **Swagger / OpenAPI 文件** | `http://localhost:5180/docs` | 互動式 API 測試文件 |
| **MCP 端點** | `http://localhost:8090/mcp` 或 `:5180/mcp` | Streamable HTTP（`GET :8090/health`） |
| **Prometheus 指標** | `http://localhost:8088/metrics` 或 `:5180/metrics` | 可直接匯入 [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json) |

### 2. 安裝跨平台原生 Host Agent（Linux / macOS Apple Silicon / Windows）
確認 `.env` 中的本機執行器網址（`OLLAMA_URL`、`LMSTUDIO_URL`、`COMFYUI_URL`、選用 `VLLM_URL`、`LLAMACPP_URL`、`AUTO_VRAM_HANDOFF`），執行對應平台的安裝腳本（不需掛載 Docker socket）：

```bash
# Linux（NVIDIA ＋ systemd --user）
./scripts/install-host-agent.sh

# macOS Apple Silicon（LaunchAgent ＋ 統一記憶體遙測）
./scripts/install-host-agent-macos.sh
```
```powershell
# Windows（PowerShell ＋ 排程工作 ＋ NVIDIA 遙測）
.\scripts\install-host-agent-windows.ps1
```

**快速納管更多主機**：
- **零安裝區網探測**：Web Console → **運算主機 → 新增主機** → 輸入 IP（並行探測 `:1234`、`:11434`、`:8188`、`:8000`、`:8080`）。
- **免安裝 SSH Key 遠端遙測**：總覽頁 → **設定遠端連線**（集中管理 Ed25519 金鑰與 `known_hosts` 驗證，支援 Linux/macOS/Windows）。
- **跨主機原生 Agent**：透過 SSH 或 Tailscale 轉發 `:8088` 後執行 `./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02`。
- **單機安裝、集中監控**：只需在中央主機安裝 GPU Control Center。逐台透過「新增裝置」連線並完成 SSH 偵測，既有主機可從「管理應用」登入。中央端會在 SSH 連線期間定期讀取硬體，將每次成功掃描寫入歷史紀錄。有 GPU 功率讀值時才記錄用電。遠端不需安裝 GCC Agent，也不必啟動模型服務。只加入模型 API 的主機只能回報服務狀態。
  - Linux 需有 Python 3，Windows 使用 PowerShell 和 CIM。NVIDIA 詳細指標需能執行 `nvidia-smi`。macOS 使用系統工具讀取主機負載和可用的 Apple GPU 使用率。感測器未提供的數值會留空。
  - 未儲存登入的 SSH 連線有效期為 30 分鐘。在 macOS 中央主機可選擇記住登入，透過鑰匙圈自動重連。掃描失敗或超過 60 秒沒有更新時，舊讀值不再作為即時資料。
- **新增裝置**：在本機控制台開啟「運算總覽 → 新增裝置」，輸入主機名稱、區網 IPv4、帳號和密碼，按「建立連線」（SSH 連接埠 22）。與主機端核對指紋後登入，系統會辨識 Linux systemd、Windows 服務或 macOS launchd。選擇「啟動」可啟動已註冊且名稱受支援的服務，例如 ollama、comfyui。Linux 系統服務在一般啟動失敗時會嘗試 `sudo -n`，不會傳送密碼給 sudo。驗證成功就以指定名稱新增主機。主機連線狀態與可執行的模型服務分開判斷。預設不保存 SSH 密碼。遠端控制台需要 HTTPS 和控制台登入。

### 3. 常見客戶端與 Grafana 設定

<details>
<summary><strong>展開複製 Cursor / Windsurf、Claude Desktop（uvx）、Prometheus 與可選登入保護設定</strong></summary>

#### Cursor / Windsurf
```json
{
  "mcpServers": {
    "gpu-control-center": {
      "url": "http://<host>:8090/mcp",
      "headers": { "Authorization": "Bearer gcc_mcp_YOUR_TOKEN" }
    }
  }
}
```

#### Claude Desktop（`uvx` stdio 橋接 — 客戶端免 Docker）
```json
{
  "mcpServers": {
    "gpu-control-center": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package",
        "gpu-control-center-mcp"
      ],
      "env": {
        "GPU_CONTROL_CENTER_MCP_URL": "http://<host>:8090/mcp",
        "GPU_CONTROL_CENTER_MCP_TOKEN": "gcc_mcp_YOUR_TOKEN"
      }
    }
  }
}
```

#### Prometheus（`prometheus.yml`）＋ Grafana
```yaml
scrape_configs:
  - job_name: "gpu-control-center"
    metrics_path: /metrics
    scrape_interval: 15s
    # 可選：於 .env 設定 METRICS_API_KEY
    authorization:
      credentials: "your-metrics-api-key"
    static_configs:
      - targets: ["127.0.0.1:8088"]
```
接著於 Grafana 匯入 [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json) 即可使用。

#### 可選 Web Console 登入保護（`.env`）
```dotenv
WEB_AUTH_USERNAME=admin
WEB_AUTH_PASSWORD=change-me-to-a-strong-password
WEB_AUTH_TTL_SECONDS=43200
```
對區網或公網開放前，請先發行 RBAC Token（或設 `MCP_REQUIRE_AUTH=true`）、設定 `MCP_ALLOWED_HOSTS` 並開啟 `GCC_WEBHOOK_BLOCK_PRIVATE=true`。詳見 [SECURITY.md](SECURITY.md)。

</details>

---

## 系統架構

```text
┌────────────────────────────────────┐   ┌─────────────────────────────────────┐   ┌───────────────────────┐
│  應用程式與 Coding Agent           │   │  AI Agent 與終端機                  │   │  Prometheus / Grafana │
│  OpenAI (/v1) · Anthropic (/v1/    │   │  Claude Code · Cursor · Codex       │   │  GET /metrics +       │
│  messages) · REST /api/v1 · Hooks  │   │  MCP (23 Tools) · gpucc CLI · Skill │   │  dashboard.json       │
└─────────────────┬──────────────────┘   └──────────────────┬──────────────────┘   └───────────┬───────────┘
                  │ Bearer / X-API-Key (RBAC)               │ Streamable HTTP / uvx            │
                  ▼                                         ▼                                  ▼
┌──────────────────────────────┐       ┌──────────────────────────────────┐      ┌────────────────────┐
│  React + TS 雙語 Web Console │──────▶│  FastAPI 中央 API (:8088)        │◀─────│  MCP Server        │
│  (Nginx :5180 — 同源代理     │ /api  │  動態排程器 (EWMA / KV / 熔斷器) │ HTTP │  (:8090/mcp)       │
│   /api, /v1, /mcp, /metrics) │ /v1   │  OpenAI + Anthropic + REST ·     │      └────────────────────┘
│  5 大工作區 · 可選登入保護   │       │  電費與省錢 ROI · SSH · 磁碟空間 │
└──────────────────────────────┘       └────────────────┬─────────────────┘
                                                        │ SQLAlchemy + Alembic (0001–0022)
                                                        ▼
                                       ┌──────────────────────────────────┐
                                       │  PostgreSQL 17 (:5440)           │
                                       │  中央佇列 · 租約 · 遙測 ·        │
                                       │  Token (SHA-256) · 電費紀錄      │
                                       └────────────────┬─────────────────┘
                                                        │ Heartbeat / Claim / Report (X-Agent-Token)
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                       ┌──────────────────────────────────┐     ┌──────────────────────────────────┐
                       │  跨平台原生 Host Agent           │     │  遠端與區網主機                  │
                       │  Linux · macOS Apple Silicon ·   │     │  零安裝區網探測                  │
                       │  Windows — Ollama, LM Studio,    │     │  持久化 Ed25519 SSH 遙測         │
                       │  ComfyUI, vLLM, llama.cpp        │     │  或 SSH 通道原生 Agent           │
                       └──────────────────────────────────┘     └──────────────────────────────────┘
```

---

## 執行與安全邊界（誠實揭露）

我們明確交代系統的保證範圍，以及不宣稱的能力：

- **每主機單一受管工作槽（1 slot per host）**：確保模型載卸與推論互斥，不宣稱硬性 VRAM 預留或多槽併發塞卡。
- **選用協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**：預設關閉；僅在閒置時協助 Ollama 與 ComfyUI 讓出顯存，絕不中斷執行中的 ComfyUI 佇列。
- **主機回應性保護與有界閒置回收**：RAM / Linux PSI / 逐卡 VRAM / 顯示輸出卡 / 高溫保護與安全關閉（fail-closed）回收機制僅延後新派工或卸載閒置受管模型，不強殺執行中任務或外部程序。
- **雲端 API 省錢 ROI 為參考估算**：依實際完成的本機 tokens 與生圖張數對照電價設定中可調整的 USD 參考費率，預設排除維護與模擬任務。
- **模擬模式明確標記**：Demo 模式一律標註 `simulated: true`。
- **Linux 安全關機**：請一律使用 `./scripts/stop.sh`（`make down`），切勿重啟共用 Docker daemon。

完整細節請參閱：**[執行與安全邊界完整文件](docs/architecture-boundaries.zh-TW.md)** · **[SECURITY.md](SECURITY.md)** · **[外部 API 指南](docs/external-api.md)** · **[MCP 指南](docs/mcp.md)**。

---

## 開發、測試與專案結構

```bash
./scripts/start.sh                      # 啟動中央服務（若有原生 Agent 亦同步啟動）
./scripts/stop.sh                       # 安全停止服務並保留 PostgreSQL 資料
make test                               # 隔離 PostgreSQL 單元與整合測試
make test-mcp                           # 真實 MCP -> 中央 API -> Worker 端對端測試
python3 scripts/benchmark_contention.py # 可重現多應用 SLA 搶卡基準測試
```

<details>
<summary><strong>專案目錄結構</strong></summary>

```text
frontend/                          React + TypeScript + Vite 雙語 5 工作區 Web Console + Nginx 代理
backend/app/routers/               FastAPI 領域路由（nodes、jobs、scheduling、energy、hardware、mcp_tokens、agent_api、system）
backend/app/external_api/          OpenAI (/v1/*)、Anthropic (/v1/messages) 與原生 REST (/api/v1/*) 閘道套件
backend/app/scheduler/             動態 Fair-Share 排程引擎（dispatch、evaluation、policy、throughput、cache、node_state、insight）
backend/app/mcp_server.py          MCP Server（23 工具、3 Resources、2 Prompts、RBAC 權限）
backend/app/agent.py               跨平台原生 Host Agent（Linux / macOS / Windows）
backend/app/runtimes.py            Ollama 串流推論、Tool Calling、Embeddings 與常駐核對
backend/app/services.py            LM Studio 推論／Tool Calling／模型控制與 ComfyUI 執行／快取控制
backend/app/openai_runtimes.py     vLLM 與 llama.cpp (llama-server) 對話、Tool Calling 與向量嵌入轉接器
backend/app/local_runtime.py       磁碟 GGUF / ComfyUI 掃描與 Agent 納管 llama-server 推論
backend/app/energy.py              GPU 功耗採樣、TOU 電價帳單、雲端 API 省錢 ROI 與帳單核對
backend/app/metrics.py             Prometheus /metrics 指標輸出
backend/migrations/                Alembic PostgreSQL 遷移腳本（0001–0022）
mcp-package/                       獨立 MCP stdio 橋接與 `gpucc` CLI（`gpu-control-center-mcp`）
skills/gpu-control-center/         內建 Claude Code / Codex Agent Skill（`SKILL.md`）
deploy/grafana/dashboard.json      開箱即用 Grafana 儀表板（對應 `/metrics`）
integrations/comfyui/              選用 ComfyUI 內部顯存與已載入模型遙測擴充
scripts/                           啟停、Demo、Linux/macOS/Windows 安裝腳本與搶卡基準測試
docs/                              外部 API、MCP 與執行邊界完整文件（中英文）
```

</details>

歡迎提 Issue 與 PR，請先閱讀 **[CONTRIBUTING.md](CONTRIBUTING.md)**。

---

## 授權條款

採用 **[MIT License](LICENSE)** 釋出 — Copyright © 2026 yankesswang.
