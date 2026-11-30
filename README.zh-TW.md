<div align="center">

# GPU Control Center

**本機與區網 GPU 的自託管中央控制平面 — 跨 Linux、macOS Apple Silicon 與 Windows，整合 OpenAI 與 MCP 閘道、動態 Fair-Share 排程器，以及 Ollama / LM Studio / ComfyUI / vLLM / llama.cpp 功耗電費儀表板。**

[![CI](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml/badge.svg)](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](backend/requirements.txt)
[![React + TypeScript](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![MCP Ready](https://img.shields.io/badge/MCP-17%20Tools%20%7C%20Streamable%20HTTP%20%2B%20uvx-6E56CF)](docs/mcp.md)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI%20%2Fv1%20%2B%20ComfyUI-10A37F)](docs/external-api.md)

[English](README.md) | **繁體中文**

[快速開始](#快速開始) · [核心功能](#核心功能) · [工具比較](#與其他工具的差異) · [外部 API 指南](docs/external-api.md) · [MCP 接入指南](docs/mcp.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — 20 秒完整功能導覽動畫" width="100%" />
</p>

<details>
<summary><strong>高解析靜態截圖：運算總覽、電費功耗分析與 API / MCP 接入中心</strong></summary>
<br />
<p align="center">
  <img src="docs/assets/overview-dashboard.png" alt="GPU Control Center — 運算總覽儀表板" width="100%" />
</p>
<p align="center">
  <img src="docs/assets/scheduler-and-energy.png" alt="動態 Fair-Share 排程器與電費分析儀表板" width="100%" />
</p>
<p align="center">
  <img src="docs/assets/mcp-and-api-hub.png" alt="API 與 MCP 接入中心 — RBAC Token 與一鍵複製設定" width="100%" />
</p>
</details>

---

## 為什麼需要 GPU Control Center？

當你在 1–3+ 台本機／區網 GPU 工作站或混合機隊（例如 **RTX Linux/Windows 工作站 ＋ Mac Studio**）上同時跑 **Ollama**、**LM Studio**、**ComfyUI**、**vLLM** 與 **llama.cpp**，一開始單人使用很順利——直到多個應用與 AI Coding Agent 同時來搶卡：

- **終結多應用搶卡與佇列飢餓** — 讓聊天機器人、批次生圖管線與 Coding Agent（Claude Code、Cursor、Codex）統一進入**單一 PostgreSQL 中央佇列**，透過 SLA 分級、多服務 Fair-Share 權重、Peak-EWMA TTFT 與 KV-Cache 前綴親和路由、熔斷器、主機回應性保護、有界自動閒置模型回收，以及選用的**協作式顯存讓出（`AUTO_VRAM_HANDOFF=true`）**，避免背景批次任務卡死即時互動請求。
- **保留既有執行器與模型目錄** — 直接納管你原本跑著的 **Ollama**、**LM Studio**（另支援 Agent 直接管理 `llama-server` GGUF 推論）、**ComfyUI**、**vLLM** 與 **llama.cpp（`llama-server`）**（支援本機與區網，橫跨 Linux、macOS Apple Silicon 與 Windows），搭配**持久化 SSH Key 遠端遙測**與安全的**磁碟及模型檔案空間管理**；不需轉換模型格式、不搬移權重檔案，也不必掛載 Docker socket。
- **同時面向應用程式（`/v1`）與 AI Agent（`/mcp`）** — 外部應用使用標準 OpenAI 相容 API（含 ComfyUI 自訂工作流與 Webhook），AI Agent 使用 **17 個 RBAC 分級 MCP 工具**，全數共用同一套排程器與即時監控介面。
- **看清楚每一張 GPU 的真實成本與健康度** — 即時追蹤功耗瓦數、時間電價（TOU）電費、逐卡／逐模型成本歸因、高溫異常紀錄，並原生提供 Prometheus `/metrics` 端點銜接 Grafana。

---

## 核心功能

### 1. 統一 OpenAI（`/v1`）＋ ComfyUI ＋ 原生 REST API（`/api/v1`）
- **OpenAI SDK 無痛相容**：提供 `GET /v1/models`、`POST /v1/chat/completions`（SSE 串流、Base64 多模態視覺、`json_object` / `json_schema` 結構化輸出、跨執行器動態 `"model": "auto"` 與無前綴模型自動路由）與由 ComfyUI 執行的 `POST /v1/images/generations`。
- **完整原生 REST 工作流**：支援非同步批次任務（`wait: false`）、**自訂 ComfyUI API Workflow**（搭配 `input_images` 參考圖與動態 `overrides`）、SSE 即時進度串流（`/api/v1/jobs/{id}/stream`）、`Idempotency-Key` 冪等防重送，以及 **HMAC-SHA256 簽章 Webhook**（`X-GCC-Signature`）。
- **逐請求排程與快取親和標頭**：直接透過 OpenAI SDK 的 `extra_headers` 指定 `X-GCC-SLA`、`X-GCC-Priority`、`X-GCC-Deadline-Seconds`、`X-GCC-Preferred-Node`、`X-GCC-Fallback-Models` 與 `X-GCC-Session-ID`（對話工作階段固定／KV-Cache 前綴局部性）。
- 完整文件：**[外部 API 串接指南（繁體中文）](docs/external-api.md)** | **[English](docs/external-api.en.md)**。

### 2. Agent 原生 MCP Hub
- 內建 **17 個標準 MCP Tools**、**3 個 MCP Resources**（`gpu://overview`、`gpu://nodes`、`gpu://models`）與 **2 個 Prompts**（`cluster_health_check`、`run_local_llm`）。
- **多元傳輸協定**：支援 **Streamable HTTP（`/mcp` 與同源代理 `:5180/mcp`）**、**Legacy SSE（`/sse`）**，以及獨立可安裝的 **`uvx` stdio 橋接套件（[`mcp-package/`](mcp-package/) → `gpu-control-center-mcp`）**，讓 Claude Desktop 或純 stdio 客戶端免部署 Docker 即可連線。
- **分級 RBAC Bearer Token**：發行 `read` / `infer` / `admin` 角色與協定範圍（`api`、`mcp` 或兩者）；原始金鑰僅於建立時顯示一次，資料庫僅保存 **SHA-256 雜湊**，並自動鎖定任務 `source` 為對應 `source_tag` 以確保 Fair-Share 公平性。
- 完整文件：**[MCP 接入指南（繁體中文）](docs/mcp.md)** | **[English](docs/mcp.en.md)**。

### 3. 動態 Fair-Share 排程器
- **單一真相來源**：Web Console、OpenAI `/v1`、原生 REST `/api/v1`、MCP 與原生主機 Agent 全數共用中央 FastAPI 與 PostgreSQL 佇列。
- **多維度動態路由評分**：結合 **5 階 SLA 等級**（`realtime` / `interactive` / `standard` / `batch` / `background`）、**多服務 Fair-Share 權重**、**等待老化（Aging）**、**截止期限急迫度**、**短任務優先（SJF）**、**硬體算力評分 ＋ 實測 Peak-EWMA 吞吐與首字延遲（TTFT）**、**真實主機閒置度**（工作槽、單卡峰值／平均 GPU 使用率、外部顯存、CPU/RAM 壓力與 ComfyUI 佇列）、**三階模型與顯存容量適配**、**GPU 高溫保護**與**尖峰電價延後排程**。
- **工作階段固定與 KV-Cache 前綴局部性**：依據 `X-GCC-Session-ID` / `session_id` 與系統提示／對話前綴雜湊，自動將多輪對話與共享前綴請求導向 KV-Cache 仍常駐的主機（`weight_cache_affinity`）。
- **逐主機／逐模型熔斷器（Circuit Breaker）**：追蹤連續失敗次數（`closed` → `open` → `half_open`，預設連續失敗 3 次、冷卻 60 秒），自動避開異常主機或模型並在冷卻後探測恢復，同時絕不阻擋卸載／載入／刪除等控制操作。
- **主機回應性保護與自動閒置模型回收**：於系統 RAM、Linux 記憶體 PSI、單卡 VRAM、顯示輸出 GPU 或高溫達門檻時延後新推論／載入；開啟 `auto_resource_recovery=true` 時，等待中的受阻請求可於主機閒置達 `recovery_idle_s`（預設 30 秒）後，由中央排程器派發有界的 `scheduler-recovery` 釋放閒置 Agent 納管 `llama-server` 模型或閒置 ComfyUI 快取。
- **透明可解釋**：提供不實際入列的 **Dispatch 試算（Dry-Run）**（`simulate_dispatch`）與 `/api/jobs/{id}/explain`，如實呈現主機評分拆解、工作槽持有者與阻擋原因，不虛構 ETA。
- **安全租約與取消語意**：網路失聯或狀態不明時標記為 `unknown` 並保留工作槽，不盲目重派；執行中取消等待確認生成邊界與模型釋放。

### 4. 多主機、跨平台與多執行器工作台
- **5 大工作區極簡深色工作台**：雙語（繁體中文 / English）介面精簡整合為**運算總覽**、**模型管理**、**任務與排程**（佇列＋排程器）、**監控與電費**（硬體歷史＋電費）與 **API 與 MCP**，並支援**就地自訂主機顯示名稱**（心跳不覆蓋）與自訂主機排序。
- **支援 5 大執行器 ＋ Agent 直接納管 `llama-server`**：**Ollama**、**LM Studio**（含本機 GGUF 掃描與 Agent 直接啟動 `llama-server` 逐卡載入）、**ComfyUI**、**vLLM** 與 **llama.cpp（`llama-server`）** — 自動探索已安裝與常駐模型、**模型分類與排序、別名、可編輯模型用途備註與標籤**、批次隱藏、切換主機預設執行器，並提供 **LM Studio / ComfyUI 拖曳至 GPU 卡片與逐卡選擇器（`gpu_indices`）**載入卸載（vLLM 與外部 llama.cpp 則清楚標示為伺服器常駐管理端點）。
- **跨平台原生 Host Agent 與持久化 SSH 遙測**：支援 **Linux**（NVIDIA ＋ `systemd --user`）、**macOS Apple Silicon**（`./scripts/install-host-agent-macos.sh` 透過 LaunchAgent 安裝，含統一記憶體遙測）與 **Windows**（`scripts/install-host-agent-windows.ps1` 透過 PowerShell／工作排程器安裝）；遠端主機亦支援免裝 Agent 的**持久化 Ed25519 SSH Key 自動重連硬體監測**（支援 Linux / macOS / Windows）。
- **免安裝區網自動探索**：於 GUI 輸入主機 IP 即平行探測 `1234`（LM Studio）、`11434`（Ollama）、`8188`（ComfyUI）、`8000`（vLLM）與 `8080`（llama.cpp）。
- **系統磁碟與安全模型檔案管理**：點擊主機卡片的**「系統磁碟」**即可查看磁碟總容量、可用空間與按大小排序的 LM Studio / ComfyUI 模型檔案（本機由 Agent 掃描、遠端透過 SSH 讀取），刪除皆經中央佇列、確認視窗、解鎖檢查、執行器閒置確認與檔案 SHA-256 身分覆核。
- **選用協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**：在同主機執行 ComfyUI 前自動卸載閒置 Ollama 模型，或在執行 LLM 推論前釋放閒置 ComfyUI 顯存快取（絕不中斷進行中的 ComfyUI 佇列；屬於協作式閒置驅逐，而非硬性 VRAM 預留）。
- **逐主機操作密碼保護**：以 `scrypt` 雜湊、簽章 `HttpOnly` Cookie / Header Token 與防暴力破解限流保護模型載卸與磁碟刪除等高權限操作。

### 5. 電費核算、硬體歷史追蹤與 Prometheus `/metrics`
- **彈性電價計費引擎**：支援**單一固定電價（Flat）**、**累進級距電價（Progressive Tiered，支援單／雙月計費與其他家電基準度數）**、**二段式與三段式多時段時間電價（TOU，支援平日／週六／週日多時段與自訂夏月月份、非夏月獨立時段表）**，並可設定**固定月基本費**、**稅率／附加費（VAT）**、任意 **ISO-4217 幣別**、一鍵套用**多國地區範本**（台灣／美／歐／英／日／中）與 `.env` 初始預設（`TARIFF_PRESET`、`TARIFF_CURRENCY` 等）。結合即時 GPU 功耗、PUE 與主機基礎功耗核算度數、費用與 CO₂，提供 **7×24 熱圖**、逐卡／逐模型成本歸因、實際電費帳單對帳與 CSV 匯出。
- **長期硬體追蹤**：記錄 GPU 溫度、風扇、顯存、時脈、功耗與主機負載趨勢，自動偵測高溫／高顯存異常並保留維運日誌。
- **Prometheus `/metrics`**：原生提供 Prometheus 指標端點（`GET /metrics`，可選 `METRICS_API_KEY` 驗證），可直接串接 Grafana 與 Alertmanager。

---

## 與其他工具的差異

各開源專案聚焦在不同層級；以下依據各專案公開文件整理客觀對照：

| 專案 | 核心定位 | 本機執行器 | OpenAI `/v1` ＋ ComfyUI API | 內建 MCP Server（含 RBAC） | Fair-Share 排程與 Dry-Run 解釋 | 電費核算與 Prometheus |
| --- | --- | --- | --- | --- | --- | --- |
| **GPU Control Center** | 1–3+ 台本機／混合 GPU 主機（Linux / macOS / Windows）的多應用與多 Agent 控制平面 | Ollama、LM Studio、ComfyUI、vLLM、llama.cpp *（沿用既有安裝）* | OpenAI `/v1` ＋ 原生 ComfyUI Workflow 與 Webhook | 17 工具、3 資源、`read`/`infer`/`admin` ＋ `uvx` 橋接 | 中央 PG 佇列、SLA、Fair-Share、Peak-EWMA TTFT、KV-Cache 親和、熔斷器、主機保護與閒置回收 *（每主機 1 槽）* | 內建時間電價核算、熱圖與 `/metrics` |
| **llama-swap** | 輕量級按需啟停代理與模型切換器 | llama.cpp、Ollama、ComfyUI、任意 CLI 服務 | 代理既有後端 OpenAI 介面 | — | 模型互斥切換／TTL／分組（無跨機 Fair-Share 佇列） | — |
| **LiteLLM** | 多供應商 LLM API Gateway 與費用代理 | 雲端 API ＋ 本機 OpenAI 相容端點 | 完整 LLM API 閘道（不含實體 GPU／ComfyUI 納管） | 具 MCP 閘道能力 | 限流／路由／Fallback（無實體 GPU 租約與溫控） | Token 費用統計與 Prometheus |
| **GPUStack** | 完整 GPU 叢集與模型部署平台 | 託管 vLLM、llama-box、VoxBox 等 | OpenAI 相容 API | — | 多節點配置與自動擴縮（叢集架構較重） | 叢集 GPU 監控 |
| **gpuq** | Linux 多 GPU 顯存租約與 HTTP 閘門 | 透過 HTTP Gate / Lease API 接管 Ollama、vLLM、ComfyUI | 透傳至原服務 | — | 逐卡 VRAM 記帳、優先級與協作式讓出 | — |

---

## 系統架構

```text
┌──────────────────────────────────┐   ┌──────────────────────────────────┐   ┌───────────────────────┐
│  外部應用與內容管線               │   │  AI Agent 與開發工具              │   │  Prometheus / Grafana │
│  OpenAI SDK (/v1) · REST /api/v1 │   │  Claude Code · Cursor · Codex ·  │   │  GET /metrics         │
│  Webhooks · SSE · Idempotency    │   │  Claude Desktop (uvx 橋接)       │   │  (METRICS_API_KEY)    │
└────────────────┬─────────────────┘   └────────────────┬─────────────────┘   └───────────┬───────────┘
                 │ Bearer / X-API-Key                   │ Streamable HTTP (/mcp)          │
                 │ (RBAC: read / infer / admin)         │ 或 stdio 橋接                    │
                 ▼                                      ▼                                 ▼
┌──────────────────────────────┐       ┌──────────────────────────────────┐      ┌────────────────────┐
│  React + TS 雙語 Web Console │──────▶│  FastAPI 中央 API (:8088)        │◀─────│  MCP Server        │
│  (Nginx :5180 同源代理        │ /api  │  動態排程器 (EWMA/KV/CB) · SSH   │ HTTP │  (:8090/mcp)       │
│   /api, /v1, /mcp, /metrics) │ /v1   │  遙測 · 儲存管理 · /v1 · /api/v1 │      └────────────────────┘
│  5 大工作區 · 可選登入驗證    │       │  /metrics · 電費與硬體歷史        │
└──────────────────────────────┘       └────────────────┬─────────────────┘
                                                        │ SQLAlchemy + Alembic (0001–0021)
                                                        ▼
                                       ┌──────────────────────────────────┐
                                       │  PostgreSQL 17 (:5440)           │
                                       │  佇列 · 租約 · 遙測 · Token · 能耗 │
                                       └────────────────┬─────────────────┘
                                                        │ Heartbeat / Claim / Report (X-Agent-Token)
                                       ┌────────────────┴────────────────┐
                                       ▼                                 ▼
                       ┌──────────────────────────────────┐     ┌──────────────────────────────────┐
                       │  跨平台原生 Host Agent            │     │  遠端主機 / 區網探索              │
                       │  Linux (systemd + NVIDIA)        │     │  免安裝 LAN 自動探測              │
                       │  macOS Apple Silicon (LaunchAgent│     │  (:1234/:11434/:8188/:8000/:8080)│
                       │  + 統一記憶體) · Windows PS1      │     │  持久化 SSH Key 遙測              │
                       │  Ollama / LM Studio / ComfyUI /  │     │  (Linux/macOS/Windows) 或         │
                       │  vLLM / llama.cpp · 磁碟儲存掃描  │     │  SSH Tunnel 原生 Agent            │
                       └──────────────────────────────────┘     └──────────────────────────────────┘
```

---

## 快速開始

### 路線一：30 秒免 GPU 體驗（Demo 模式）

沒有 NVIDIA GPU 也能立即體驗完整 Web Console、動態排程、Fair-Share 佇列、電費儀表板、API / MCP Hub 與 Prometheus `/metrics`：

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/demo.sh    # 或執行 make demo
```

開啟瀏覽器前往 **`http://localhost:5180`**。

> **誠實說明**：Demo 模式會啟用 `ENABLE_DEMO=true` 與 `demo-agent` 模擬工作節點；所有模擬主機、指標與推論執行結果皆在介面與 API 明確標記為 **`simulated`**。結束體驗請執行 `./scripts/stop.sh`。

---

### 路線二：標準自託管部署（真實 GPU）

#### 系統需求
- Docker 與 Docker Compose v2+
- Python 3.10+ 與 [uv](https://docs.astral.sh/uv/)（安裝原生主機 Agent 或使用 `uvx` 橋接時需要）
- 至少一個可連線的 **Ollama**、**LM Studio**、**ComfyUI**、**vLLM** 或 **llama.cpp（`llama-server`）**（模型由既有執行器提供，本平台不自動搬動權重）
- 主機端不需安裝 Node.js（前端於 Docker Node 22 映像中建置）

#### 方式 A — 從原始碼啟動（推薦開發使用）

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
./scripts/start.sh
```

#### 方式 B — 使用預建 GHCR 映像檔（快速拉取啟動）

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center
# 先建立 .env（權限 600）或由 .env.example 調整金鑰
docker compose -f compose.ghcr.yaml pull
docker compose -f compose.ghcr.yaml up -d
```

首次啟動會自動建立權限 `600` 的 `.env`、產生隨機資料庫密碼與 `AGENT_TOKEN`、套用全部 Alembic migrations，並驗證所有容器健康檢查。

| 服務 | 預設位址 | 說明 |
| --- | --- | --- |
| **Web Console（GUI）** | `http://localhost:5180` | 雙語（繁體中文 / English）5 大管理工作區（運算總覽・模型管理・任務與排程・監控與電費・API 與 MCP） |
| **OpenAI 與原生 API** | `http://localhost:5180/v1` · `:5180/api/v1` | Nginx 同源代理（直連 API 埠為 `:8088`） |
| **OpenAPI / Swagger 文件** | `http://localhost:5180/docs` | 互動式 API 文件 |
| **MCP 端點** | `http://localhost:8090/mcp` 或 `:5180/mcp` | Streamable HTTP（健康檢查 `GET :8090/health`） |
| **Prometheus 指標** | `http://localhost:8088/metrics` 或 `:5180/metrics` | Prometheus 標準指標格式 |
| **PostgreSQL** | `127.0.0.1:5440` | 帳密見本機 `.env` |

#### 安裝原生 Host Agent（Linux、macOS Apple Silicon、Windows）

在 `.env` 確認本機執行器位址（與選用的協作式 VRAM 交接）：

```dotenv
OLLAMA_URL=http://127.0.0.1:11434
LMSTUDIO_URL=http://127.0.0.1:1234
# LMSTUDIO_API_TOKEN=若 LM Studio 開啟認證再設定
COMFYUI_URL=http://127.0.0.1:8188
# 選用 vLLM 與 llama.cpp (llama-server) 執行器
# VLLM_URL=http://127.0.0.1:8000
# VLLM_API_KEY=optional-vllm-api-key
# LLAMACPP_URL=http://127.0.0.1:8080
# LLAMACPP_API_KEY=optional-llamacpp-api-key
# 選用模型目錄（供磁碟空間盤點與本機 GGUF 直接探索使用）
# LMSTUDIO_MODELS_DIR=/path/to/lmstudio/models
# COMFYUI_MODELS_DIR=~/ComfyUI/models
# 選用協作式閒置 VRAM 交接（Ollama <-> ComfyUI）
# AUTO_VRAM_HANDOFF=false
```

依作業系統執行對應安裝腳本（直接讀取本機硬體遙測與執行器，不需掛載 Docker socket）：

```bash
# Linux（NVIDIA ＋ systemd --user）
./scripts/install-host-agent.sh

# macOS Apple Silicon（LaunchAgent ＋ 統一記憶體遙測）
./scripts/install-host-agent-macos.sh
```

```powershell
# Windows（PowerShell ＋ 工作排程器 ＋ NVIDIA 遙測）
.\scripts\install-host-agent-windows.ps1
```

#### 新增其他運算主機
- **透過 SSH Key 自動監測硬體**：在 **「運算總覽」** 的遠端主機卡片點選 **「設定遠端連線」**。中央 API 會在持久化磁碟 `/app/data/ssh/id_ed25519`（可用 `GCC_SSH_PRIVATE_KEY_PATH` 指定）自動維護專屬 Ed25519 金鑰組。初次設定可輸入一次性遠端密碼選擇 **「首次設定：自動安裝公鑰」**（密碼不會儲存，安裝並驗證金鑰登入成功後立即丟棄），或複製畫面上的公鑰手動加入遠端 `authorized_keys` 後選擇 **「公鑰已安裝：金鑰直連」**。中央 API 會用 `GCC_SSH_KNOWN_HOSTS` 驗證主機金鑰、自動辨識 Linux / Windows / macOS，啟用後無 1 小時限制，斷線或 API 重啟皆會自動重連。Linux 與 macOS 需要 Python 3，Windows 使用 PowerShell 與 CIM，NVIDIA GPU 感測資料則需要 `nvidia-smi`。
- **GUI 免安裝區網探索（最快）**：前往 **「運算主機 → 新增主機」** 輸入名稱與 IP（如 `10.8.22.92`），系統平行探測 `1234`（LM Studio）、`11434`（Ollama）、`8188`（ComfyUI）、`8000`（vLLM）與 `8080`（llama.cpp）並即時納入中央管理。
- **混合機隊／遠端原生 Host Agent（含完整 GPU／統一記憶體／功耗監控）**：透過 SSH Tunnel 或 Tailscale 指向中央 API，即可把 Linux、macOS Apple Silicon（如 Mac Studio）或 Windows RTX 工作站納入同一機隊：
  ```bash
  ssh -N -L 8088:127.0.0.1:8088 使用者@中央主機
  ./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02
  ```

---

### 路線三：60 秒接入你的工具

於 Web Console **「API 與 MCP 接入」** 發行 Token（一般應用與 Agent 建議選 `infer` 角色），複製下列任一設定即可：

#### Claude Code（Streamable HTTP）

```bash
claude mcp add --transport http gpu-control-center \
  http://<host>:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"
```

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

#### Claude Desktop（`uvx` stdio 橋接，客戶端免部署 Docker）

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

#### OpenAI Python SDK（文字推論 ＋ ComfyUI 生圖）

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

# 透過動態排程器執行文字推論
reply = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "用兩句話說明集中式 Fair-Share GPU 排程的好處。"}],
    extra_headers={"X-GCC-SLA": "realtime"},
)
print(reply.choices[0].message.content)

# 透過 ComfyUI 生成圖片
img = client.images.generate(
    model="comfyui:auto",
    prompt="isometric minimalist homelab server rack with glowing teal LEDs, studio lighting",
    size="1024x1024",
)
print(img.data[0].url)
```

---

## 可觀測性與安全性

### Prometheus `/metrics` 與 Grafana

從 `GET /metrics` 擷取即時叢集、GPU、佇列、排程器與功耗指標：

```yaml
# prometheus.yml
scrape_configs:
  - job_name: "gpu-control-center"
    metrics_path: /metrics
    scrape_interval: 15s
    # 可選：於 .env 設定 METRICS_API_KEY 啟用 Bearer 驗證
    authorization:
      credentials: "your-metrics-api-key"
    static_configs:
      - targets: ["127.0.0.1:8088"]
```

### 可選 Web Console 登入保護

預設關閉以利單人本機快速使用。若需將 `:5180` 開放給區網或掛在反向代理後方，請於 `.env` 啟用內建登入保護（採用 **HMAC 簽章 `HttpOnly` Cookie** 與防暴力破解限流）：

```dotenv
WEB_AUTH_USERNAME=admin
WEB_AUTH_PASSWORD=change-me-to-a-strong-password
WEB_AUTH_TTL_SECONDS=43200
```

### 區網與對外開放檢查清單
- 調整 `API_BIND_HOST=0.0.0.0` 或 `MCP_BIND_HOST=0.0.0.0` 前，請先發行至少一組 RBAC Token（或設 `MCP_REQUIRE_AUTH=true`）。
- 對外開放 MCP 時請同步設定 `MCP_ALLOWED_HOSTS`。
- 多租戶或公網部署請設 `GCC_WEBHOOK_BLOCK_PRIVATE=true` 防範 Webhook SSRF。
- 完整安全架構與漏洞通報管道請見 [SECURITY.md](SECURITY.md)。

---

## 執行與安全邊界

- **每主機單一受管工作槽（1 slot per host）**：目前每台受管主機維持單一工作槽以確保模型載卸與推論互斥，不對外宣稱硬性 VRAM 預留或多槽併發塞卡。
- **選用協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**：預設關閉。開啟後，主機 Agent 會在執行 ComfyUI 前盡力卸載閒置 Ollama 模型，或在 LLM 推論前釋放閒置 ComfyUI 顯存快取；**絕不**中斷執行中的 ComfyUI 佇列，且明確屬於協作式閒置驅逐而非硬性 VRAM 預留。
- **執行器 GPU 指定與伺服器常駐差異**：**LM Studio** 與 **ComfyUI** 支援載入時指定目標 GPU（`gpu_indices`）；**Ollama** 由服務自行分配 GPU；**vLLM** 與 **llama.cpp（`llama-server`）** 由推論伺服器本身常駐管理模型，不提供介面動態載入／卸載。
- **Apple Silicon 統一記憶體遙測**：macOS Apple Silicon 主機回報統一記憶體容量／使用量與 GPU 核心數；未開放免權限感測器的溫度、功耗與逐程序使用率會誠實顯示為 `—`。
- **不強制中止外部直連流量**：本平台僅序列化經中央 API／MCP 送入的請求；若外部程序直接呼叫 Ollama 或 ComfyUI，排程器會偵測 GPU 壓力與 ComfyUI 佇列進行避讓，但不會強殺非受管程序。
- **主機回應性保護（Host Responsiveness Guards）**：當系統 RAM 使用率達 92%、可用 RAM 低於 4 GiB、Linux 記憶體 PSI `some avg10` 達 20%，或任一 GPU 達硬性溫度上限（預設 88°C）時，中央排程器會延後所有新的推論與模型載入請求。此保護適用於所有 SLA（包含 `realtime` 與 `allow_defer=false`），但當主機工作槽空閒時仍允許執行模型卸載。排程器面板與 API 可調整 RAM／PSI 門檻與顯示輸出 GPU 保護開關；PSI 門檻設為 0 可停用 PSI 檢查，可用 RAM 保留量設為 0 可停用絕對餘量檢查。
- **逐卡顯存與顯示輸出保護**：當任一張 GPU 達 `vram_guard_pct`（預設 94%）時，即使另一張 GPU 閒置，新的冷載入與推論仍會延後；僅常駐熱命中模型可略過冷載入顯存檢查。啟用顯示輸出 GPU 保護時，若負責顯示輸出的 GPU 使用率達 90% 或觸及顯存上限，亦會延後新工作；偵測到外部進行中的 ComfyUI 佇列時同樣會延後派工。這些屬於保守的整機準入檢查，而非 GPU 落點配置或硬性 VRAM 預留。
- **自動閒置模型回收（Automatic Idle-Model Recovery）**：啟用 `auto_resource_recovery=true`（預設開啟）時，受資源壓力阻擋的請求在主機無受管工作達 `recovery_idle_s`（預設 30 秒）後，中央排程器可觸發一次 `scheduler-recovery` 卸載任務。回收任務共用主機單一工作槽，僅針對未使用的 Agent 納管 `llama-server` 模型或閒置 ComfyUI 快取，並在釋放前再次核對執行器閒置狀態；手動釘選模型、正在請求的目標模型、忙碌或排隊中的 ComfyUI、設密碼保護的主機、遠端服務與不支援的 Agent 皆會排除。系統會優先轉派至其他健康主機而非驅逐模型，每次僅釋放一個目標，遵守 `recovery_cooldown_s`（預設 60 秒）冷卻且每筆等待請求最多嘗試 3 次；釋放完成後仍需等待下一次心跳回報最新遙測才會恢復派工。
- **支援的回收範圍與遙測限制**：自動回收僅清除閒置 ComfyUI 快取並卸載 `/slots` 確認無處理中工作的本機 Agent 納管 `llama-server` 實例，遙測不明或不支援時一律採安全關閉（fail-closed）；外部 Ollama / LM Studio App / vLLM / llama.cpp 服務因缺乏獨佔閒置生命週期契約，不會自動卸載。準入保護與回收不會搬移執行中模型、不會中止現有工作或外部程序，也不保證新準入請求必定裝得下。原生 Agent 會回報可用 RAM（含可回收快取）、Swap 與 Linux PSI（不支援指標維持未知而非 0）；舊版或純服務探測節點維持相容，升級原生 Agent 後即可啟用完整保護。
- **磁碟與模型檔案管理**：點擊主機的「系統磁碟」可查看總容量、已使用與可用空間，以及按佔用大小排列的模型檔案。Linux 檔案優先顯示實際配置的磁碟空間；其他平台回報檔案大小；檔案系統保留空間會另外說明；Ollama 模型可能共用 blobs，清單大小不等於可釋放容量。原生 Agent 掃描 `LMSTUDIO_MODELS_DIR`（未設定時使用 LM Studio 的 `downloadsFolder`）及 `COMFYUI_MODELS_DIR`（預設 `~/ComfyUI/models`），每分鐘更新並於刪除後重新掃描；遠端檔案透過已連線的 SSH 工作階段讀取（Linux/macOS 使用 Python 3，Windows 使用 PowerShell）；未掃描目錄與無權讀取的檔案不計入合計。刪除前需在視窗內確認模型名稱、路徑與容量；主機需在線、非維護模式、已解鎖且無待處理工作，對應執行器的模型必須全部卸載並能確認狀態。刪除由中央 API 建立工作、使用同一主機工作槽，並於 `unlink` 前再次覆核檔案身分（路徑、裝置、inode、大小與修改時間）；絕不會將「卸載 VRAM」當成「刪除磁碟檔案」，刪除後須重新下載。
- **Ollama 常駐語意**：預設推論帶 `keep_alive=0`；經平台手動載入的模型維持 `keep_alive=-1` 直到卸載，生成結束後會核對 `/api/ps` 才釋放工作槽。
- **模擬模式明確標記**：預設 `ENABLE_DEMO=false`；Demo 模式（`./scripts/demo.sh`）的所有模擬節點、指標與任務執行皆明確標記 `simulated: true`。
- **Linux 安全關機提醒**：請一律使用 `./scripts/stop.sh`（`make down`；僅需重啟前端時可加 `--web-only`）停止服務，`./scripts/start.sh` 在重建既有容器前亦會自動先呼叫 `./scripts/stop.sh`。部分 Linux 主機環境下 Docker daemon 直接送出停止訊號可能權限受限，**切勿重啟共用 Docker daemon**。

---

## 測試、壓測基準與貢獻

```bash
# 日常啟停
./scripts/start.sh          # 建置並啟動中央服務（若已安裝原生 Agent 會一併啟動）
./scripts/demo.sh           # 啟動免 GPU 模擬體驗環境
./scripts/stop.sh           # 安全停止 Agent 與容器並保留 PostgreSQL 資料
make logs                   # 檢視容器即時日誌

# 自動化測試
make test                   # 隔離 PostgreSQL 單元與整合測試
make test-mcp               # 真實 MCP → 中央 API → Worker 端對端協議測試

# 多應用搶卡基準測試（比較即時 SLA 與背景批次流量混跑表現）
python3 scripts/benchmark_contention.py
```

歡迎參與貢獻！請參閱 **[CONTRIBUTING.md](CONTRIBUTING.md)** 了解架構不變量與 PR 檢查清單，安全問題請依 **[SECURITY.md](SECURITY.md)** 私下通報。

---

## 專案結構

```text
frontend/                          React + TypeScript + Vite 5 大工作區雙語 Web Console，Nginx 同源代理（/api、/v1、/mcp、/metrics）
frontend/tests/                    前端單元測試（模型分類與錯誤提示消除狀態）
backend/app/main.py                FastAPI 中央 API、佇列狀態機、儲存／SSH／Agent／Metrics／Web Auth 端點
backend/app/external_api.py        OpenAI 相容（/v1/*）與原生 REST（/api/v1/*）閘道（含動態模型解析）
backend/app/scheduler.py           動態 Fair-Share 排程引擎（SLA、老化、SJF、Peak-EWMA TTFT、KV-Cache 親和、熔斷器、保護門檻、Dry-Run）
backend/app/resource_recovery.py   安全關閉（fail-closed）有界自動閒置模型與 ComfyUI 快取回收
backend/app/mcp_server.py          MCP Server（17 Tools、3 Resources、2 Prompts、RBAC 驗證中介層）
backend/app/mcp_auth.py            API / MCP Token 發行、SHA-256 驗證與工具目錄定義
backend/app/agent.py               跨平台原生硬體監控（Linux/macOS/Windows）、模型探索、租約與執行迴圈
backend/app/local_runtime.py       本機 GGUF／ComfyUI 磁碟探索與 Agent 納管 llama-server 生命週期管理
backend/app/runtimes.py            Ollama 串流推論、模型控制與常駐驗證
backend/app/services.py            LM Studio 推論／模型控制與 ComfyUI 執行／快取控制
backend/app/openai_runtimes.py     vLLM 與 llama.cpp（llama-server）OpenAI 相容執行器配接層
backend/app/platform_telemetry.py  跨平台 GPU、主機 RAM/PSI、磁碟與 Apple Silicon 統一記憶體遙測擷取
backend/app/ssh_telemetry.py       持久化 Ed25519 SSH Key 自動重連遠端硬體遙測（Linux/macOS/Windows）
backend/app/ssh_probe.py           輕量跨平台 SSH 系統與 GPU 指標探測腳本
backend/app/model_storage.py       本機與 SSH 磁碟容量／模型檔案盤點與身分覆核刪除（含 Windows PS1 輔助腳本）
backend/app/vram_handoff.py        選用協作式閒置 VRAM 交接（Ollama ↔ ComfyUI）
backend/app/artifacts.py           影像成品保存與驗證下載服務
backend/app/webhooks.py            非同步 Webhook 通知（HMAC-SHA256 簽章與可選 SSRF 防護）
backend/app/placement.py           NVIDIA 逐卡程序顯存觀測與模型落點正規化
backend/app/energy.py              GPU 功耗採樣、時間電價估算、7×24 熱圖與帳單對帳
backend/app/hardware_history.py    長期硬體歷史遙測、異常告警與維運日誌
backend/app/host_auth.py           逐主機操作密碼（scrypt + 簽章 Cookie + 限流）
backend/app/web_auth.py            可選 HMAC 簽章 HttpOnly Web Console 登入驗證
backend/app/metrics.py             Prometheus /metrics 指標匯出器
backend/app/connections.py         免安裝區網主機自動服務探測與遠端監督
backend/app/remote_connections.py  遠端連線持久化管理與自動重連
backend/migrations/                Alembic PostgreSQL schema migrations（0001–0021）
backend/tests/                     隔離 PostgreSQL 整合測試與即時 MCP smoke test
mcp-package/                       獨立可安裝 stdio↔HTTP MCP 橋接 CLI 套件（`gpu-control-center-mcp`）
integrations/comfyui/              選用 ComfyUI 內部模型顯存與常駐遙測擴充
scripts/                           啟停、Demo、Linux/macOS/Windows Host Agent 安裝與多應用搶卡壓測腳本
docs/                              外部 API 與 MCP 接入指南（英文與繁體中文）
compose.yaml / compose.ghcr.yaml   本機建置與預建 GHCR 映像 Docker Compose 定義
```

---

## 授權條款

本專案採用 **[MIT License](LICENSE)** 釋出 — Copyright © 2026 yankesswang。
