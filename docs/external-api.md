# 外部 API 串接指南（多應用與 AI 內容管線適用）

[English](external-api.en.md) | **繁體中文**

GPU Control Center 提供標準化的 **OpenAI 相容 API（`/v1/*`）** 與 **原生 REST API（`/api/v1/*`）**，讓外部應用系統——例如 **AI 內容生成管線**、**即時互動聊天機器人**、**客服與知識庫後台**、**批次視覺創作工作流**或自建微服務——直接透過 HTTP 存取本機叢集的 **文字推論（Ollama / LM Studio）**、**多模態視覺理解** 與 **ComfyUI 影像生成（含自訂 Workflow）**。

---

## MTP 推論加速

- **Ollama** 的「建立任務」表單、OpenAI 相容 Chat Completions、原生文字與統一任務 API，以及 MCP 的 `chat`、`run_inference` 和 `submit_job` 都可以傳入 `draft_num_predict`。請搭配支援 MTP 的 Ollama 版本及模型。可從 `1` 開始測試，`0` 停用草稿，留空沿用模型預設。這個欄位交由 Ollama 選擇模型配置的草稿機制。[Ollama 上游參數](https://github.com/ollama/ollama/blob/main/api/types.go)
- **LM Studio 原生服務**可在 GPU Control Center 的「載入參數」設定「MTP 草稿 token 數」，或在模型載入 API／MCP `manage_model` 傳入 `load_config.mtp_draft_tokens`。需要支援內嵌 MTP 的模型、LM Studio 引擎與本機 SDK 連線。若 LM Studio 提供 Engine Protocol 開關，請啟用後再載入。輸入 `0` 關閉，留空沿用預設。控制台偵測到缺少相容模型或引擎時會顯示確認視窗，經使用者選擇後開啟官方下載入口。[LM Studio MTP 版本說明](https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.14)
- **GPU Control Center 管理的 llama-server** 可在主機 Agent 的環境設定 `LLAMA_DIRECT_MTP_TOKENS=1`，重新啟動 Agent 後載入 GGUF。Agent 會檢查 GGUF 的內嵌 MTP 層 metadata，以及執行檔是否提供 MTP 啟動參數；也可在載入參數調整單一模型實例。[llama.cpp 說明](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- **外部服務** 請在 llama-server 啟動時使用 `--spec-type draft-mtp --spec-draft-n-max 1`，或在 vLLM 啟動時設定 `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`。請依模型及服務版本的支援情況設定。[llama.cpp 伺服器選項](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [vLLM MTP 文件](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)

## 1. 系統架構與中央排程特性

所有外部 API、MCP Agent 與 Web Console 的操作都進入**同一套中央 FastAPI + PostgreSQL 任務佇列與動態排程器**，絕不建立平行佇列或各自搶卡：

- **單一佇列與租約（One Slot per Host）**：每台運算主機由原生 Host Agent 輪詢領單，一次授予一個主機工作槽；排程器會綜合評分（SLA、優先級、等待老化、多服務 Fair-Share、熱模型親和度、主機健康度／溫度與電價時段）決定派送順序。
- **即時可視化與追蹤**：任何外部應用透過 API 提交的每一筆文字與 ComfyUI 生圖任務，都會即時出現在 Web Console 的「任務紀錄」頁面，並可在「任務詳情」直接預覽生成的圖片與排程評分。
- **零侵入相容**：已使用 OpenAI SDK（Python / Node.js / Go）的系統，只需更換 `base_url` 與 `api_key` 即可無痛接入。

---

## 2. 認證方式、RBAC 權限與協定範圍

建議於 Web Console 的 **「主機與接入 → API 與 MCP 接入」** 頁面為每個外部應用發行專屬 Token（例如為聊天服務發行 `chat-app` 金鑰、為批次生圖管線發行 `creative-pipeline` 金鑰）：

- **傳遞方式**（擇一即可）：
  - `Authorization: Bearer <token>`（OpenAI SDK 預設採用）
  - `X-API-Key: <token>`
- **金鑰安全**：原始金鑰僅於建立當下顯示一次，後端資料庫僅保存 SHA-256 雜湊值。
- **協定範圍（`allowed_apis`）**：
  - `['mcp', 'api']`（預設，前綴 `gcc_mcp_`）：同時允許呼叫 External API（`/v1`、`/api/v1`）與 MCP。
  - `['api']`（前綴 `gcc_api_`）：**推薦給一般後端應用與內容管線**，僅允許呼叫 `/v1/*` 與 `/api/v1/*`，無法連線 MCP。
  - `['mcp']`（前綴 `gcc_mcp_`）：僅允許 AI Agent 透過 MCP 連線。
- **來源自動鎖定與 Fair-Share 公平排程**：
  - 使用 Token 驗證後，中央 API 會自動將任務的 `source` 鎖定為該 Token 的 `source_tag`（例如 `api:content-pipeline` 或 `api:chatbot`），呼叫端無法偽造來源，確保多服務共用 GPU 時的 Fair-Share 權重（可在排程策略頁調整各 `source` 權重）與用量稽核精準有效。

### 角色權限（RBAC）

| 角色 | 允許端點與操作 | 建議用途 |
| --- | --- | --- |
| `read` | 查詢模型、主機、任務狀態與 SSE 進度串流、下載圖片成品、排程狀態 | 監控儀表板、唯讀查詢服務 |
| `infer` | 包含 `read` ＋ 文字對話／生成、ComfyUI 生圖／工作流、建立／取消／重試任務 | **聊天機器人、內容生成管線與大多數外部應用後端（推薦）** |
| `admin` | 包含 `infer` ＋ 遠端載入／卸載主機模型（`/api/v1/nodes/{node_id}/model-actions`） | 自動化部署與維運平台 |

> **本機開放與自動保護**：尚未發行任何有效 Token 且未設定 `MCP_API_KEY` / `MCP_REQUIRE_AUTH=true` 時，本機環境維持免密開放方便測試；只要發行第一組 Token，所有 `/v1/*`、`/api/v1/*` 與 `/mcp` 請求即自動強制驗證。

---

## 3. OpenAI 相容 API（`/v1/*`）

### 3.1 列出可用模型 — `GET /v1/models`

回傳目前叢集中已安裝的文字與影像模型（包含 `ollama:*`、`lmstudio:*`、`comfyui:*` 及自動路由代號 `auto`、`comfyui:auto`）。

### 3.2 文字對話、串流與視覺理解 — `POST /v1/chat/completions`

- **自動模型路由**：傳入 `"model": "auto"` 時，排程器會自動挑選目前在線主機偏好且熱命中的可用文字模型；亦可明確指定如 `"ollama:qwen3:8b"` 或 `"lmstudio:..."`。
- **同步與 SSE 串流**：
  - `stream: false`（預設）：等待推論完成並回傳標準 OpenAI `chat.completion` JSON。
  - `stream: true`：以標準 `text/event-stream` (`chat.completion.chunk`) 逐段回傳文字，適合即時互動聊天室或串流助手。
- **多模態視覺（Vision）**：在 `messages[].content` 陣列中傳入 `{ "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,..." } }`（安全限制：請使用 Base64 Data URL，不直接抓外部未知 HTTP URL）。
- **結構化輸出**：支援 `response_format: { "type": "json_object" }` 或 `json_schema`。

### 3.3 影像生成 — `POST /v1/images/generations`

透過 ComfyUI 工作節點執行生圖並自動將圖片成品保存於中央伺服器：

- `model`：傳入 `"comfyui:auto"` 自動選用可用 ComfyUI 主模型，或指定 `"comfyui:<checkpoint_or_diffusion>"`。
- `size`：如 `"1024x1024"`、`"768x1024"`、`"1024x768"`。
- `response_format`：
  - `"url"`（預設）：回傳可下載成品路徑（`/api/v1/artifacts/<artifact_id>`）。
  - `"b64_json"`：直接內嵌 Base64 圖片資料。

### 3.4 外部應用整合範例（Python & Node.js / TypeScript）

#### Python（`openai>=1.0`）

```python
import base64
from openai import OpenAI

client = OpenAI(
    base_url="http://<gcc-host>:5180/v1",  # 或直連 API 埠 http://<gcc-host>:8088/v1
    api_key="gcc_api_YOUR_TOKEN",
)

# 1. 即時互動聊天與文案生成（SSE 串流 + realtime SLA）
stream = client.chat.completions.create(
    model="auto",
    messages=[
        {"role": "system", "content": "你是專業的產品助理，擅長用簡潔清晰的繁體中文回覆。"},
        {"role": "user", "content": "幫我寫一段 100 字的新款無線降噪耳機產品亮點摘要。"},
    ],
    temperature=0.7,
    max_tokens=512,
    stream=True,
    extra_headers={
        "X-GCC-SLA": "realtime",
        "X-GCC-Priority": "10",
    },
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)

# 2. 多模態視覺分析（讀取商品或文件圖片產生重點摘要）
with open("product.jpg", "rb") as f:
    b64_img = base64.b64encode(f.read()).decode("utf-8")

vision = client.chat.completions.create(
    model="ollama:qwen2.5vl:7b",  # 換成叢集內已安裝的視覺模型
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "列出這張商品照片的三個視覺特色與適用場景。"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
            ],
        }
    ],
)
print(vision.choices[0].message.content)

# 3. 視覺海報與插圖生成（ComfyUI）
img_res = client.images.generate(
    model="comfyui:auto",
    prompt="minimalist studio product photography of sleek wireless headphones on matte slate, soft rim light, 8k",
    size="1024x1024",
    response_format="url",
    extra_headers={"X-GCC-SLA": "interactive"},
)
print("Generated image URL:", img_res.data[0].url)
```

#### Node.js / TypeScript（`openai` npm 套件）

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://<gcc-host>:5180/v1",
  apiKey: process.env.GCC_API_TOKEN!,
});

// 即時對話回覆（含自動備援模型）
const completion = await client.chat.completions.create(
  {
    model: "auto",
    messages: [
      { role: "system", content: "你是即時客服與內容助理，回覆精簡且有條理。" },
      { role: "user", content: "為明晚 8 點的線上發表會寫一則精簡的活動預告。" },
    ],
    max_tokens: 400,
  },
  {
    headers: {
      "X-GCC-SLA": "realtime",
      "X-GCC-Fallback-Models": "ollama:qwen3:8b,lmstudio:qwen3-8b",
    },
  },
);
console.log(completion.choices[0].message.content);

// ComfyUI 生圖
const image = await client.images.generate(
  {
    model: "comfyui:auto",
    prompt: "editorial architectural photo of a sunlit minimalist coffee shop in Tokyo, shallow depth of field",
    size: "1024x1024",
    response_format: "url",
  },
  { headers: { "X-GCC-SLA": "interactive" } },
);
console.log(image.data?.[0]?.url);
```

---

## 4. 原生 REST API（`/api/v1/*`）

當應用需要**非同步背景批次產圖**、**自訂 ComfyUI Workflow（如 LoRA、IP-Adapter、ControlNet、風格一致性管線）**、**SSE 即時進度條**或 **Webhook 完成回呼**時，請直接使用原生 REST API。

### 端點總覽

| Method | Path | 權限 | 說明 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/text/generate` | `infer` | 原生文字／多輪／視覺生成，支援 `wait: true/false`、排程參數、冪等與 Webhook |
| `POST` | `/api/v1/images/generate` | `infer` | 原生生圖：支援文生圖（txt2img）、圖生圖（img2img）與自訂 ComfyUI `workflow` + `overrides` + `input_images` |
| `POST` | `/api/v1/jobs` | `infer` | 通用非同步任務提交（文字或影像） |
| `GET` | `/api/v1/jobs` | `read` | 查詢任務清單（支援 `status`、`source`、`limit`） |
| `GET` | `/api/v1/jobs/{job_id}` | `read` | 查詢單一任務完整狀態、進度、生成結果、圖片成品清單與事件時間軸 |
| `GET` | `/api/v1/jobs/{job_id}/stream` | `read` | SSE 即時串流任務狀態、生成片段與終止事件 |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | `infer` | 取消排隊中任務，或向執行中任務請求安全停止 |
| `POST` | `/api/v1/jobs/{job_id}/retry` | `infer` | 以原提示詞與參數建立重試任務 |
| `GET` | `/api/v1/artifacts/{artifact_id}` | `read` | 下載影像生成任務產出的原始圖片檔案（PNG / JPEG / WebP / GIF） |
| `GET` | `/api/v1/models` | `read` | 查詢所有模型目錄與可用狀態 |
| `GET` | `/api/v1/nodes` | `read` | 查詢運算主機 GPU 顯存、負載、溫度與常駐模型 |
| `GET` | `/api/v1/scheduler/state` | `read` | 查詢動態排程策略、佇列計畫、公平壓力與主機健康評分 |
| `POST` | `/api/v1/nodes/{node_id}/model-actions` | `admin` | 載入或卸載指定主機上的模型 |

### 4.1 原生文字生成 — `POST /api/v1/text/generate`

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/text/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "system", "content": "你是內容編輯總監，擅長結構化輸出。"},
      {"role": "user", "content": "規劃本週三篇技術部落格主題，以 JSON 物件回傳。"}
    ],
    "response_format": {"type": "json_object"},
    "max_tokens": 600,
    "sla_class": "interactive",
    "wait": true
  }'
```

### 4.2 原生生圖與自訂 ComfyUI Workflow — `POST /api/v1/images/generate`

#### 模式 A：Prompt 文生圖（txt2img）

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/images/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "comfyui:auto",
    "prompt": "editorial street photography in Taipei at dusk, warm neon reflections, 35mm lens",
    "negative_prompt": "blurry, deformed hands, watermark, text",
    "width": 1024,
    "height": 1024,
    "steps": 24,
    "seed": 42026,
    "sla_class": "interactive",
    "wait": true
  }'
```

#### 模式 B：自訂 ComfyUI Workflow + `overrides` + `input_images`（如 img2img / ControlNet / IP-Adapter / LoRA）

批次創意工作流常需要固定角色或商品參考圖（IP-Adapter / ControlNet / 專屬 LoRA）或執行 img2img。只需把 ComfyUI 匯出的 **API 格式 JSON** 放在 `workflow`，並透過 `input_images` 上傳參考圖與 `overrides` 動態替換節點參數：

```bash
curl -sS -X POST "http://<gcc-host>:5180/api/v1/images/generate" \
  -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: creative-batch-20261128-shot01" \
  -d '{
    "model": "comfyui:auto",
    "name": "Creative Batch Shot 01",
    "input_images": [
      {
        "filename": "reference_subject.png",
        "b64_data": "<BASE64_ENCODED_PNG>"
      }
    ],
    "workflow": {
      "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
      "12": {"class_type": "LoadImage", "inputs": {"image": "reference_subject.png"}}
    },
    "overrides": {
      "6.inputs.text": "studio editorial portrait wearing autumn trench coat, softbox lighting",
      "3.inputs.seed": 991234
    },
    "sla_class": "batch",
    "webhook_url": "https://app.internal/api/hooks/gpu-job",
    "webhook_secret": "whsec_your_shared_secret",
    "wait": false
  }'
```

### 4.3 下載生成的圖片成品 — `GET /api/v1/artifacts/{artifact_id}`

任務完成後，`result.images` 會列出所有已落盤保存的成品中繼資料：

```json
{
  "simulated": false,
  "runtime": "comfyui",
  "task_type": "image_generate",
  "prompt_id": "a1b2c3d4-...",
  "seed": 42026,
  "total_duration_ms": 8420,
  "images": [
    {
      "artifact_id": "art_01J...",
      "url": "/api/artifacts/art_01J...",
      "api_url": "/api/v1/artifacts/art_01J...",
      "filename": "ComfyUI_00001_.png",
      "mime_type": "image/png",
      "size_bytes": 1482910,
      "width": 1024,
      "height": 1024
    }
  ]
}
```

外部系統請使用 `api_url`（搭配同一組 Bearer / `X-API-Key` Token）下載二進位圖片：

```bash
curl -sS -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  "http://<gcc-host>:5180/api/v1/artifacts/art_01J..." \
  -o output.png
```

### 4.4 非同步任務與 SSE 進度串流 — `GET /api/v1/jobs/{job_id}/stream`

```bash
# 訂閱單一任務的即時狀態與文字串流事件
curl -N -H "Authorization: Bearer gcc_api_YOUR_TOKEN" \
  "http://<gcc-host>:5180/api/v1/jobs/<job_id>/stream"
```

SSE 會推送狀態更新（`queued` → `running` → `completed` / `failed` / `cancelled`），於任務進入終止狀態時自動結束連線。

---

### 4.5 BreezyVoice — `POST /api/v1/dkol/tts/speech`

送出 `{"input":"你好","voice":"f3","speed":1.2}`，使用具推論權限的憑證。成功時回傳 HTTP 202 與 `job_id`。以相同來源查詢 `GET /api/v1/jobs/{job_id}`，完成後從 `GET /api/v1/artifacts/{result.audio.artifact_id}` 下載 24 kHz 單聲道 PCM16 WAV。主機需提供 `dkol:breezyvoice`。每次合成會啟動獨立程序，退出後才回傳音訊。

## 5. 動態排程控制標頭（HTTP Headers）

無論使用 **OpenAI SDK（`/v1/*`）** 或 **原生 REST API（`/api/v1/*`）**，皆可透過下列 HTTP Headers 微調排程行為（原生 REST API 亦可直接寫在 JSON Body 對應欄位中）：

| HTTP Header | JSON 欄位 | 可選值 / 格式 | 說明 |
| --- | --- | --- | --- |
| `X-GCC-SLA` | `sla_class` | `realtime`、`interactive`、`standard`、`batch`、`background` | 控制排程緊急度；例如即時對話用 `realtime`，夜間批次產圖用 `batch`（於尖峰電價可依策略自動延後） |
| `X-GCC-Priority` | `priority` | 整數（預設 `0`，越高越優先） | 同 SLA 等級內的相對權重 |
| `X-GCC-Deadline-Seconds` | `deadline_seconds` | 正整數秒數 | 設定截止時間，愈接近期限排程器會自動拉高緊急分數 |
| `X-GCC-Preferred-Node` | `preferred_node_id` | 主機 `node_id` | 偏好派送至特定運算主機（不強制鎖死，仍保留容錯彈性） |
| `X-GCC-Fallback-Models` | `fallback_models` | 逗號分隔模型 ID（如 `ollama:qwen3:8b,lmstudio:qwen3-8b`） | 當首選模型離線或主機忙碌時，允許排程器自動降級至備援模型 |

---

## 6. 冪等保護（Idempotency）與 Webhook 回呼

### 6.1 `Idempotency-Key` 防止重複扣算力

在 `POST /api/v1/jobs`、`POST /api/v1/text/generate` 或 `POST /api/v1/images/generate` 加上 `Idempotency-Key` Header（例如 `content-job-20261128-001`）：

- 若外部系統因網路抖動或逾時重送相同 `Idempotency-Key`，中央 API 會直接回傳**既有同一筆任務**而不會重複排入 GPU 佇列。
- 建議以業務唯一識別碼（如工單 ID + 步驟編號）作為鍵值。

### 6.2 Webhook 非同步通知與 HMAC-SHA256 驗簽

當任務進入終止狀態（`completed`、`failed`、`cancelled`），後端會以背景執行緒將結果 POST 至 `webhook_url`（遇到網路錯誤或 5xx 會自動重試，4xx 則不重試）。

**Webhook 請求標頭：**

- `Content-Type: application/json`
- `X-GCC-Event`: `job.completed` / `job.failed` / `job.cancelled`
- `X-GCC-Job-Id`: 任務 ID
- `X-GCC-Signature`: `sha256=<hmac_sha256_hex>`（當有提供 `webhook_secret` 時附帶）

**Webhook JSON Payload 範例：**

```json
{
  "event": "job.completed",
  "timestamp": "2026-11-28T15:30:00+00:00",
  "job_id": "3c7b...",
  "status": "completed",
  "name": "Creative Batch Shot 01",
  "source": "api:content-pipeline",
  "model": "comfyui:auto",
  "node_id": "node-trx50",
  "error": null,
  "result": {
    "runtime": "comfyui",
    "images": [
      {
        "artifact_id": "art_01J...",
        "api_url": "/api/v1/artifacts/art_01J...",
        "filename": "ComfyUI_00001_.png",
        "mime_type": "image/png",
        "width": 1024,
        "height": 1024
      }
    ]
  }
}
```

#### Python（FastAPI / Flask）驗簽範例

```python
import hashlib
import hmac

def verify_gcc_signature(raw_body: bytes, header_sig: str, secret: str) -> bool:
    expected = "sha256=" + hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, header_sig or "")
```

#### Node.js / TypeScript（Express / Fastify）驗簽範例

```ts
import crypto from "node:crypto";

export function verifyGccSignature(
  rawBody: Buffer,
  headerSig: string | undefined,
  secret: string,
): boolean {
  if (!headerSig) return false;
  const expected =
    "sha256=" + crypto.createHmac("sha256", secret).update(rawBody).digest("hex");
  const a = Buffer.from(expected, "utf8");
  const b = Buffer.from(headerSig, "utf8");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}
```

> **SSRF 防護選項**：若 GPU Control Center 暴露於多租戶或公網環境，可在 `.env` 設定 `GCC_WEBHOOK_BLOCK_PRIVATE=true`，阻止 Webhook 指向內網／loopback IP。於受信任的內網環境呼叫私有服務時保持預設 `false` 即可。

---

## 7. 區網與反向代理部署說明

GPU Control Center 提供兩種對外接入方式：

### 方式一：透過同源前端代理埠（`:5180`，推薦）

Web Console 的 Nginx 代理已將 `/v1/*`、`/api/v1/*`、`/api/*`、`/docs`、`/metrics` 與 `/mcp` 統一轉發至後端，外部系統只需記住單一入口：

- OpenAI SDK `base_url`：`http://<gcc-host>:5180/v1`
- Native REST API：`http://<gcc-host>:5180/api/v1/...`
- Swagger 互動文件：`http://<gcc-host>:5180/docs`

### 方式二：直連後端 API 埠（`:8088`）

若外部系統在區網內直接存取後端 FastAPI，請確認 `.env` 已開放監聽位址（預設為本機 `127.0.0.1`）並重啟服務：

```dotenv
API_BIND_HOST=0.0.0.0
API_PORT=8088

# 若需一啟動即強制驗證（即使尚未於 GUI 發行 Token）
MCP_REQUIRE_AUTH=true
```

若需跨網際網路提供服務，建議前方架設 HTTPS 反向代理（Nginx / Caddy / Tailscale Serve / Cloudflare Tunnel），啟用 `WEB_AUTH_PASSWORD` 保護 Web Console，並設定較長的代理讀取逾時（例如 `proxy_read_timeout 600s;`）以因應大型 ComfyUI 生圖與 SSE 長串流。
