<div align="center">

# GPU Control Center

### 別再讓 Claude Code、聊天機器人與 ComfyUI 互搶你的本機顯卡了。

免搬模型、直連既有 **Ollama / LM Studio / ComfyUI / vLLM / llama.cpp** —— 一個自託管的 **OpenAI · Anthropic · MCP 閘道**、**Fair-Share 排程器**與**真實電費省錢儀表板**。

[![CI](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml/badge.svg)](https://github.com/yankesswang/GPU-Control-Center/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![APIs](https://img.shields.io/badge/API-OpenAI%20%2Fv1%20%2B%20Anthropic%20%2Fv1%2Fmessages-10A37F)](docs/external-api.md)
[![MCP Ready](https://img.shields.io/badge/MCP-23%20Tools%20%7C%20gpucc%20CLI%20%2B%20Skill-6E56CF)](docs/mcp.md)
[![Observability](https://img.shields.io/badge/Observability-TOU%20電費%20%2B%20Grafana-F46800)](deploy/grafana/dashboard.json)
[![Python + React](https://img.shields.io/badge/Stack-FastAPI%20%2B%20React%20%2B%20PG17-3776AB)](backend/requirements.txt)

[English](README.md) | **繁體中文**

[快速開始](#快速開始) · [上手範例](#三種最順手的接入方式) · [核心功能](#核心功能) · [動態排程](#動態排程怎麼自動幫你派工) · [壓測實測](#可重現多應用搶卡基準測試) · [工具比較](#與其他工具的差異) · [API 指南](docs/external-api.md) · [MCP 指南](docs/mcp.md)

</div>

---

<p align="center">
  <img src="docs/assets/demo.gif" alt="GPU Control Center — 完整功能導覽動畫" width="100%" />
</p>

<details>
<summary><strong>📸 介面一覽 — 展開查看全部 6 張高解析畫面（5 大工作區）</strong></summary>
<br />
<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/overview-dashboard.png" alt="運算總覽儀表板 — 即時多卡遙測與執行中工作" width="100%" />
      <p align="center"><sub><strong>1. 運算總覽</strong> — 即時多卡負載、功耗瓦數、顯存、常駐工作與磁碟用量</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/models-workspace.png" alt="模型工作區 — 跨執行器目錄、分類與顯存相容提示" width="100%" />
      <p align="center"><sub><strong>2. 模型管理</strong> — 整合 LM Studio / Ollama / ComfyUI 目錄、拖曳指定 GPU 與顯存提醒</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/jobs-scheduler.png" alt="動態 Fair-Share 排程策略與主機健康監控" width="100%" />
      <p align="center"><sub><strong>3. 任務與排程</strong> — Dispatch Floor、7 種策略、SLA 分級與公平壓力即時監控</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/scheduler-and-energy.png" alt="電費功耗分析與自架省錢試算儀表板" width="100%" />
      <p align="center"><sub><strong>4. 電費與省錢 ROI</strong> — 真實時間電價帳單與實測電費 vs. 雲端 API 省錢試算</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/assets/hardware-history.png" alt="硬體歷史趨勢 — 溫度曲線、顯存與異常告警" width="100%" />
      <p align="center"><sub><strong>5. 硬體歷史監控</strong> — 長期溫度、負載與顯存時間軸，內建警戒／臨界門檻與 Ops Log</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/assets/mcp-and-api-hub.png" alt="API 與 MCP 接入中心 — RBAC Token 與一鍵複製設定" width="100%" />
      <p align="center"><sub><strong>6. API 與 MCP 接入中心</strong> — 20+ API 端點、23 個 MCP 工具、RBAC Token 與一鍵設定</sub></p>
    </td>
  </tr>
</table>
</details>

---

## 為什麼需要 GPU Control Center？

在 1–3+ 台本機或區網機器上跑 **Ollama**、**LM Studio**、**ComfyUI**、**vLLM** 與 **llama.cpp** 單人使用都很順——直到 Claude Code、Cursor、聊天機器人與夜間 ComfyUI 批次任務同時湧入：

| 沒有 GPU Control Center | 使用 GPU Control Center |
| :--- | :--- |
| 本機 GPU 顯存滿載或跑 ComfyUI → 新請求直接卡死或 OOM | **動態評分自動將任務溢流至空閒遠端算力**或健康備援模型 |
| 批次生圖直接卡死即時對話與 Coding Agent | **PostgreSQL Fair-Share SLA 佇列** ＋ 選用**協作式顯存交接**，保住互動回應速度 |
| 多台主機到處硬編碼 `:11434`、`:1234`、`:8188`、`:8000`、`:8080` | **單一 `/v1` OpenAI ＋ `/v1/messages` Anthropic ＋ `/mcp` 閘道**，內建 `model: "auto"` 與 KV-Cache 黏著 |
| 為了納管得轉換權重或掛載 Docker socket | **保留既有執行器與模型目錄** — 跨平台原生 Agent（Linux / macOS / Windows）或免安裝 SSH |
| 任務卡住找不到原因，也不知顯卡每月燒多少電費 | **可解釋排程**（`/explain`、Dry-Run）、**TOU 電費與雲端省錢 ROI**，附開箱即用 **Grafana** 儀表板 |

---

## 快速開始

需求：Docker Compose v2+ 與 Python 3.10+（宿主機不需安裝 Node.js）。

```bash
git clone https://github.com/yankesswang/GPU-Control-Center.git
cd GPU-Control-Center

# 方案 1 — 30 秒免 GPU 體驗（內建模擬 Worker，所有指標標註 simulated: true）
./scripts/demo.sh

# 方案 2 — 自託管真實 GPU（從原始碼建置啟動）
./scripts/start.sh

# 方案 3 — 拉取 GHCR 預建映像（最快啟動）
python3 scripts/ensure_env.py && docker compose -f compose.ghcr.yaml pull && docker compose -f compose.ghcr.yaml up -d
```

開啟 **`http://localhost:5180`**（雙語介面；API 於 `:5180/v1`、Swagger 於 `:5180/docs`、MCP 於 `:8090/mcp`、Prometheus 於 `:8088/metrics`）。停止服務請用 `./scripts/stop.sh`。

### 接上你的真實 GPU（Linux / macOS Apple Silicon / Windows）

確認 `.env` 中的執行器網址（`OLLAMA_URL`、`LMSTUDIO_URL`、`COMFYUI_URL`、選用 `VLLM_URL`、`LLAMACPP_URL`），再安裝原生 Host Agent（不需掛載 Docker socket）：

```bash
./scripts/install-host-agent.sh        # Linux（NVIDIA ＋ systemd --user）
./scripts/install-host-agent-macos.sh  # macOS Apple Silicon（LaunchAgent ＋ 統一記憶體）
```
```powershell
.\scripts\install-host-agent-windows.ps1  # Windows（PowerShell ＋ 排程工作 ＋ NVIDIA）
```

- **納管更多主機**：支援**零安裝區網探測**（總覽頁 → 新增主機）、**免安裝 SSH 遠端遙測與服務啟動**（總覽頁 → 新增裝置 / Ed25519 金鑰，支援 Linux/macOS/Windows），或**通道轉發原生 Agent**（`./scripts/connect-host.sh http://127.0.0.1:8088 gpu-worker-02`）。

<details>
<summary><strong>展開複製：Cursor / Windsurf、Claude Desktop（uvx）、Prometheus 與可選登入保護設定</strong></summary>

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
    authorization:
      credentials: "your-metrics-api-key" # 可選：於 .env 設定 METRICS_API_KEY
    static_configs:
      - targets: ["127.0.0.1:8088"]
```
接著於 Grafana 匯入 [`deploy/grafana/dashboard.json`](deploy/grafana/dashboard.json)。

#### 可選 Web Console 登入保護（`.env`）
```dotenv
WEB_AUTH_USERNAME=admin
WEB_AUTH_PASSWORD=change-me-to-a-strong-password
WEB_AUTH_TTL_SECONDS=43200
```
對區網或公網開放前，請先發行 RBAC Token（或設 `MCP_REQUIRE_AUTH=true`）、設定 `MCP_ALLOWED_HOSTS` 並開啟 `GCC_WEBHOOK_BLOCK_PRIVATE=true`。詳見 [SECURITY.md](SECURITY.md)。

</details>

---

## 三種最順手的接入方式

### 1. 讓 Claude Code 直連全家本機 GPU（`/v1/messages`）
```bash
# 本機未安裝的 claude-* 別名會自動路由至最佳可用本機 LLM
ANTHROPIC_BASE_URL=http://localhost:5180 ANTHROPIC_API_KEY=gcc_api_YOUR_TOKEN claude
```

### 2. 給 AI Agent 用：23 個 RBAC MCP 工具 ＋ Agent Skill ＋ `gpucc` CLI
```bash
# 將 Streamable HTTP MCP Server 加入 Claude Code
claude mcp add --transport http gpu-control-center http://<host>:8090/mcp \
  --header "Authorization: Bearer gcc_mcp_YOUR_TOKEN"

# 或在任何終端機／排程腳本直接使用免安裝 gpucc CLI
alias gpucc='uvx --from "git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package" gpucc'
cat error.log | gpucc ask "用 3 點說明根本原因" --no-think
gpucc image "isometric homelab server rack, glowing emerald LEDs" -o rack.png
gpucc energy --range 7d
```

- 內建 **Agent Skill**（[`skills/gpu-control-center/SKILL.md`](skills/gpu-control-center/SKILL.md)），教會 Coding Agent 遵守共享顯卡紀律：一律走中央佇列、思考模型自動帶 `think=False` 避免耗盡 `max_tokens`、多輪重用 `session_id` 命中 KV-Cache，以及卸載他人模型前先確認。

<details>
<summary><strong>展開查看完整 23 個 MCP 工具與 <code>gpucc</code> CLI 對照表</strong></summary>

| 操作目的 | MCP 工具（`read` / `infer` / `admin`） | `gpucc` 終端機 CLI |
| :--- | :--- | :--- |
| **查機隊狀態** | `list_nodes`、`list_models`（`read`） | `gpucc nodes`、`gpucc models --llm` |
| **跑本機 LLM** | `run_inference`、`chat`（`infer`） | `cat err.log \| gpucc ask "找根因" --no-think` |
| **ComfyUI 生圖** | `generate_image` → `get_artifact`（`infer` / `read`） | `gpucc image "homelab rack" -o out.png` |
| **佇列與批次** | `submit_job`、`wait_for_job`、`cancel_job`、`retry_job` | `gpucc jobs`、`gpucc wait <id>`、`gpucc cancel <id>` |
| **排隊診斷** | `explain_wait`、`simulate_dispatch`、`get_scheduler_state` | `gpucc explain <id>` |
| **電費與告警** | `get_energy_analytics`、`get_hardware_events`、`get_hardware_analytics` | `gpucc energy --range 7d`、`gpucc hw events` |
| **機隊維運** | `manage_model`、`set_default_runtime`、`set_node_maintenance`（`admin`） | `gpucc call manage_model ...` |

</details>

### 3. 標準 OpenAI SDK 無痛切換（對話 ＋ Tools ＋ Embeddings ＋ ComfyUI 生圖）
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5180/v1", api_key="gcc_api_YOUR_TOKEN")

reply = client.chat.completions.create(
    model="auto",  # 也支援 auto:coding / auto:reasoning / auto:vision / auto:fast
    messages=[{"role": "user", "content": "用兩句話解釋什麼是 Fair-Share GPU 排程。"}],
    extra_headers={"X-GCC-SLA": "realtime", "X-GCC-Session-ID": "sess-demo"},
)
vec = client.embeddings.create(model="auto", input="本機 RAG 文件切片")
img = client.images.generate(model="comfyui:auto", prompt="minimalist dark workstation", size="1024x1024")
```

---

## 核心功能

- **統一 AI 閘道**：OpenAI（`/v1/chat/completions`、`/v1/embeddings`、`/v1/images/generations`）、Anthropic（`/v1/messages` 含 `thinking` 與 `tool_use`）、原生非同步 REST（`/api/v1/*`、SSE、`Idempotency-Key`、HMAC-SHA256 Webhook），以及輕量 Python SDK（[`client-package/`](client-package/)）。
- **Agent 原生 MCP 中心**：23 個 RBAC 分級工具（`read` / `infer` / `admin`）、3 Resources、2 Prompts、`uvx` stdio 橋接、`gpucc` CLI 與內建 Agent Skill。
- **動態 Fair-Share 排程引擎**：5 級 SLA ＋ 優先級分帶、Fair-Share 公平權重、Peak-EWMA 延遲／吞吐學習、KV-Cache 黏著路由、逐模型熔斷器、載入故障轉移、主機／磁碟／溫控保護閘，以及 `/explain` Dry-Run 試算。
- **即時 2D/3D Dispatch Floor 與引導式策略面板**：視覺化檢視機隊即時派工、查詢派工日誌，並用白話目標微調 7 種排程策略。
- **跨平台多執行器工作台**：直連既有 Ollama、LM Studio（含 Agent 納管多卡 `llama-server` GGUF 副本、實測 VRAM 紀錄與選用 MTP 解碼）、ComfyUI、vLLM 與 llama.cpp——支援單卡**「為我保留（Reserve for me）」**、拖曳載入、隨時手動卸載、協作式 VRAM 交接、安全磁碟清理與每主機 `scrypt` 密碼鎖。
- **時間電價帳單、雲端省錢 ROI 與硬體監控**：支援固定／累進／TOU 電價（`TW / US / EU / UK / JP / CN`）、本機電費 vs. 雲端 API 省錢試算、GPU/CPU 溫度與感測器歷史曲線、系統通知與 Ops Log，以及 Prometheus `/metrics` ＋ Grafana JSON。

---

## 動態排程怎麼自動幫你派工？

每一筆請求都會依即時遙測動態評分，**不是**靜態輪詢。完整演算法規格見 [`docs/scheduler-algorithm.md`](docs/scheduler-algorithm.md)。

| 常見真實場景 | 排程演算法會自動做什麼 |
| :--- | :--- |
| **本機 RTX 顯存滿了（≥94%）或正在跑 ComfyUI** | 立刻將新的 LLM 請求**自動溢流到空閒遠端主機**，不卡隊也不強制清空本機模型。 |
| **多輪對話（`X-GCC-Session-ID`）或共用長系統提示詞** | 提高 KV-Cache 前綴與對話黏著分數，讓後續輪次優先回到熱快取主機。 |
| **某個執行器或模型連續失敗 3 次** | 開啟**逐模型熔斷器**（冷卻 60 秒 → 半開探測），自動轉派至健康備援模型。 |
| **夜間批次洪水湧入，同時 Claude Code 在互動** | 透過 SLA 與 Fair-Share 讓 `realtime` / `interactive` 先跑，同時以防飢餓老化確保批次任務必完成。 |

<details>
<summary><strong>展開查看三階段派工管線（保護閘 → 多因子動態評分 → 跨主機溢流與故障轉移）</strong></summary>

```text
收到請求（/v1、/v1/messages、/api/v1、/mcp）
  ├─ 第一階段 · 安全與健康保護閘：PG 單槽鎖（SKIP LOCKED）、RAM / Linux PSI、逐卡 VRAM、
  │            GPU 硬性高溫上限、磁碟保護、熔斷器與尖峰電價延後。
  ├─ 第二階段 · 多因子動態評分：任務急迫度（SLA、優先級分帶、老化、EDF 期限、Fair-Share、SJF）
  │            ＋ 節點適配度（常駐熱命中、顯存容納、KV-Cache 黏著、Peak-EWMA TTFT 與 tok/s、閒置度、溫控）。
  └─ 第三階段 · 溢流與故障轉移：自動溢流至空閒遠端主機、在 `route_reservation_s` 內讓位給更佳主機，
               並自動跨 `fallback_models` 故障轉移——每筆決策皆可透過 `/explain` 完整檢視。
```

</details>

---

## 可重現多應用搶卡基準測試

使用 `python3 scripts/benchmark_contention.py` 在單工作槽 **模擬 Demo 模式** 實測（`model: demo.progress`、`balanced` 策略，13 筆混合 SLA 併發任務 — *明確標記為模擬執行，非真實 GPU 推論*）：

| 應用來源 | SLA 等級 | 優先權 | 送出數 | 完成數 | 失敗數 | 排隊等待 p50 | 排隊等待 p95 | 端到端 p50 | 端到端 p95 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `app-chat` | `realtime` | 9 | 3 | 3 | 0 | **3.72 s** | **3.75 s** | 7.77 s | 7.79 s |
| `app-image` | `interactive` | 5 | 4 | 4 | 0 | **3.82 s** | **4.53 s** | 7.86 s | 8.57 s |
| `app-nightly` | `batch` | 1 | 6 | 6 | 0 | 39.15 s | 48.24 s | 43.19 s | 52.28 s |

> 即時互動排隊等待中位數比批次洪水快 **10.5 倍**、零失敗。60 秒本機重現：`./scripts/demo.sh && python3 scripts/benchmark_contention.py`（亦可帶 `--model ollama:<模型名>` 實測真實顯卡）。

---

## 與其他工具的差異

| 功能項目 | **GPU Control Center** | llama-swap | LiteLLM | GPUStack | gpuq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 直連既有 Ollama / LM Studio / ComfyUI / vLLM（免搬模型） | ✅ | ✅ | ⚠️ *(代理)* | ❌ *(託管)* | ✅ |
| 多主機跨平台（Linux ＋ macOS ＋ Windows） | ✅ | ❌ | ❌ | ✅ | ❌ *(Linux)* |
| OpenAI `/v1` ＋ Anthropic `/v1/messages` ＋ ComfyUI API | ✅ | ⚠️ *(OpenAI)* | ⚠️ *(僅 LLM)* | ⚠️ *(OpenAI)* | ❌ |
| 動態 Fair-Share 排程、SLA、KV-Cache 與跨機溢流 | ✅ *(每機 1 槽)* | ❌ | ⚠️ *(限流)* | ✅ | ⚠️ *(逐卡租約)* |
| 內建 RBAC MCP Server（23 工具）＋ `gpucc` CLI ＋ Skill | ✅ | ❌ | ⚠️ *(MCP 閘道)* | ❌ | ❌ |
| 可解釋派工（`/explain` 與 Dry-Run 模擬器） | ✅ | ❌ | ❌ | ❌ | ❌ |
| 真實時間電價帳單、雲端省錢 ROI 與 Grafana 儀表板 | ✅ | ❌ | ⚠️ *(API 花費)* | ⚠️ *(指標)* | ❌ |
| 單機多槽硬性 VRAM 預留 / 併發塞卡 | ❌ *(每機 1 槽)* | ❌ | ❌ | ✅ | ✅ |

> **最適合情境**：你已經在 1–3+ 台機器上跑著 Ollama / LM Studio / ComfyUI / vLLM / llama.cpp，想保留既有模型與執行器，直接加上統一 AI 閘道、動態排程與電費成本可視化，而不想搬家到重型叢集平台。

---

## 執行與安全邊界（誠實揭露）

- **每主機單一受管工作槽（1 slot per host）**：確保模型載卸與推論互斥，不宣稱硬性 VRAM 預留或多槽併發塞卡。
- **選用協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**：預設關閉；僅在閒置時協助 Ollama 與 ComfyUI 讓出顯存，絕不中斷執行中佇列。
- **主機保護閘與有界閒置回收**：僅延後新派工或卸載閒置受管模型，不強殺執行中任務或外部程序。
- **雲端省錢 ROI 為參考估算**：依完成的本機 tokens 與生圖張數對照可自訂的 USD 參考費率，預設排除維護與模擬任務。
- **模擬模式明確標記**：Demo 模式一律標註 `simulated: true`。
- **Linux 安全關機**：請一律使用 `./scripts/stop.sh`（`make down`），切勿重啟共用 Docker daemon。

完整文件：**[執行與安全邊界](docs/architecture-boundaries.zh-TW.md)** · **[SECURITY.md](SECURITY.md)** · **[外部 API 指南](docs/external-api.md)** · **[MCP 指南](docs/mcp.md)**。

---

## 開發、測試與專案結構

```bash
./scripts/start.sh                      # 啟動中央服務（若有原生 Agent 亦同步啟動）
./scripts/stop.sh                       # 安全停止服務並保留 PostgreSQL 資料
make test                               # 隔離 PostgreSQL 單元與整合測試
make test-mcp                           # 真實 MCP -> 中央 API -> Worker 端對端測試
```

<details>
<summary><strong>展開查看系統架構圖</strong></summary>

```text
應用程式與 Coding Agent (/v1, /v1/messages) ──┐                      ┌── Prometheus / Grafana (/metrics)
AI Agent 與 CLI (MCP 23 工具, gpucc, Skill) ──┼─▶ FastAPI 中央 API ◀─┼── MCP Server (:8090/mcp)
React + TS 雙語 Web Console (Nginx :5180) ───┘      (:8088)          └── Web 登入保護 + RBAC Token (SHA-256)
                                                       │
                                                       ▼
                                          PostgreSQL 17 (:5440, Alembic 0001–0034)
                                                       │ Heartbeat / Claim / Report
                                       ┌───────────────┴───────────────┐
                                       ▼                               ▼
                         跨平台原生 Host Agent               遠端與區網主機
                         (Linux · macOS · Windows)           (區網探測 · 免安裝 SSH)
```

</details>

<details>
<summary><strong>展開查看專案目錄結構</strong></summary>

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
backend/migrations/                Alembic PostgreSQL 遷移腳本（0001–0034）
mcp-package/                       獨立 MCP stdio 橋接與 `gpucc` CLI（`gpu-control-center-mcp`）
client-package/                    輕量 Python Client SDK（`gpu-control-center-client`），支援冪等送單與等待取消
skills/gpu-control-center/         內建 Claude Code / Codex Agent Skill（`SKILL.md`）
deploy/grafana/dashboard.json      開箱即用 Grafana 儀表板（對應 `/metrics`）
integrations/comfyui/              選用 ComfyUI 內部顯存與已載入模型遙測擴充
scripts/                           啟停、Demo、Linux/macOS/Windows 安裝腳本與搶卡基準測試
docs/                              外部 API、MCP、排程演算法與執行邊界完整文件（中英文）
```

</details>

歡迎提 Issue 與 PR，請先閱讀 **[CONTRIBUTING.md](CONTRIBUTING.md)**。採用 **[MIT License](LICENSE)** 釋出 © 2026 yankesswang.
