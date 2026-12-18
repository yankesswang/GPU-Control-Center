# 優先級排程設計（不中斷版）

- 狀態：已實作（2026-12-09）；客戶端尚待帶上 priority（§2）
- 日期：2026-12-09
- 相關：`docs/scheduler-algorithm.md`、`backend/app/scheduler/dispatch.py`、`backend/app/scheduler/evaluation.py`

## 0. 目標

1. **高優先先做**：送單時帶優先級；槽位空出來時，排隊中的高優先任務一定先於低優先任務派送。
2. **不中斷**：執行中的任務一律跑完。高優先任務進來時不搶占、不取消，等目前任務完成後**下一個就換它**。
3. 範例：AI Digest 為高優先，Paper Atlas 為低優先。

---

## 1. 現況

| 項目 | 現況 | 問題 |
| :--- | :--- | :--- |
| 優先級欄位 | `Job.priority` 0–10；OpenAI／Anthropic 相容 API 接受 body `priority` 或 header `X-GCC-Priority`，REST v1 接受 body `priority` | 欄位夠用 |
| 實際送單 | 近 14 天 `ai-digest` 475 筆、`paper_pipeline` 309 筆、`paper-atlas-*` 數筆，**priority 全部是 0** | 兩邊目前分不出先後 |
| 排序 | `select_job_for_claim` 依加權總分排序，`S_task = w_pri·priority + w_age·wait/30s + …` | 優先級只是加分項：priority 0 等 5 分鐘得 +10，會追平剛進來的 priority 10 |
| 資源被擋時 | 高優先任務若在該主機被資源保護（VRAM 冷載入、RAM）擋住，同主機仍會持續派送可跑的低優先任務 | 低優先任務一直占著資源，高優先任務可能**永遠等不到**；自動資源回收只在主機完全沒有可跑任務時才觸發 |

---

## 2. 送單端：帶上優先級

各客戶端在請求中帶 priority（不需改 API，現已支援）：

| 系統 | source | 建議 priority | Band |
| :--- | :--- | :--- | :--- |
| AI Digest | `ai-digest` | `8` | high |
| Paper Atlas／paper pipeline | `paper_pipeline`、`paper-atlas-*` | `2` | low |
| 其他未指定 | — | `0`（預設） | low |

寫法（擇一）：

```http
POST /v1/chat/completions
X-GCC-Priority: 8
```

```json
{ "model": "...", "messages": [...], "priority": 8 }
```

注意：`/api/v1/dkol/...`（`rest_v1.py:97`）目前把 priority 寫死為 0，如有需要再開放。

---

## 3. 中央排程：Band 嚴格排序（不中斷）

### 3.1 分層

| Band | priority |
| :--- | :--- |
| `high` (2) | 8–10 |
| `normal` (1) | 4–7 |
| `low` (0) | 0–3 |

Band **只由 priority 決定**。SLA、等待時間、快取命中、SJF 等原有因素只在**同一層內**比較。

### 3.2 排序鍵（`dispatch.py` 的 `runnable_candidates.sort`）

```python
key=lambda c: (
    0 if is_control(c.job) else 1,        # 模型載入/卸載等控制任務仍最優先（不變）
    -effective_band(c.job, ts, policy),   # 新增：層級嚴格優先
    -c.score,                              # 層內：原加權分數
    created_at, c.job.id,
)
```

行為：主機 X 正在跑 Paper Atlas 的任務 L，佇列還有 200 筆 Paper Atlas；此時 AI Digest 的 H 進來。L **繼續跑完**；X 下一次 claim 時，H 排在全部 Paper Atlas 之前，所以下一個執行的就是 H。H 的最長等待時間約等於 L 的剩餘時間。

多推論槽的 LLM 主機（同模型可併行）：只要有一個槽空出來，H 就拿到，不需要等全部槽清空。

### 3.3 防飢餓（Band 晉升）

低層任務等超過 `band_promote_after_s`（預設 600 秒）晉升一層，**最多到 `normal`**，所以 `high` 永遠排在前面。只有 AI Digest 持續湧入時，Paper Atlas 才會一直等，這是預期行為。`explain_wait` 顯示「等待高優先任務」。

---

## 4. 換手保護：讓高優先任務真的換得上去

只做 §3 的排序還有一個漏洞：H 在主機 X 上被**資源保護**擋住（例如 H 用模型 A，X 目前載著 Paper Atlas 的模型 B，冷載入 A 會觸發 `vram_cold_load_guard`／`ram_headroom_guard`）。這時 H 不算「可跑」，X 會繼續派下一筆 Paper Atlas。模型 B 一直有人用，永遠不會釋放，H 就一直等不到。

### 4.1 Drain（排空後換手）

在 `select_job_for_claim` 中，對 claim 的主機 X：

```
held = 佇列中 band 最高、且符合以下全部條件的任務 H：
    - H 在 X 上的 blockers 為空（模型支援、主機可用）
    - H 在 X 上只被 guard_blockers 擋（資源保護），或只因槽位全滿
    - 沒有其他主機現在就能跑 H
    - H 已等待 ≥ drain_after_s（預設 10 秒；先給其他主機自然接單的機會）

若存在 held：
    X 上 band < band(H) 的任務一律加 blocker `drain_for_higher_priority`
    （X 正在跑的任務照常跑完，不中斷；只是不再開新的低優先任務）
```

X 上的低優先任務全部跑完後，主機閒置，就會進入既有流程：

- H 的資源保護解除 → H 被派送；或
- 仍不足 → 既有的 `_schedule_resource_recovery` 卸載閒置模型 B → 下一次遙測回報後派送 H。

### 4.2 限制 drain 範圍

- 每台主機同時只為一筆 H 排空，選 band 最高、同 band 等最久的那筆。
- 只阻擋 **band 比 H 低**的任務；同層任務照原分數競爭。
- 單卡獨立行程的任務（`assigned_gpu_index` 模式）：只阻擋 H 會用到的那張卡，其他卡照常派低優先任務。
- H 被派送、取消，或改由其他主機接單後，drain 立即解除（每次 claim 都重算，不存狀態）。
- 安全上限 `drain_max_s`（預設 900 秒）：超過就解除 drain 並記錄決策，避免 H 因不明原因永遠跑不了時整台主機閒置。

---

## 5. 設定（Alembic 加到 `scheduler_policies`）

| 欄位 | 預設 | 說明 |
| :--- | :--- | :--- |
| `strict_priority_bands` | `true` | 關掉即回到現行純加權排序 |
| `band_promote_after_s` | `600` | 低層晉升門檻（最多晉升到 normal） |
| `drain_after_s` | `10` | 高優先任務等多久才開始排空主機 |
| `drain_max_s` | `900` | drain 安全上限 |

`jobs` 表不需新欄位。

---

## 6. 可觀測性

- 新決策類型 `SchedulerDecision.action='drain'`：記錄 H、被擋的低優先任務數、預估 X 還要多久清空。
- `explain_wait`：
  - 低優先任務顯示「主機 X 正在為高優先任務 H 排空」或「等待高優先任務」。
  - 高優先任務顯示「等待主機 X 目前任務完成（預估 N 秒）」。
- `/api/scheduler/state` 與 UI 的佇列排序改用同一個排序鍵，確保顯示順序就是實際派送順序。

---

## 7. 測試（`make test`）

1. 主機在跑 low 任務，佇列有 low×5 與 high×1 → low 完成後下一個 claim 拿到 high。
2. 執行中的 low 任務不會被取消、狀態不變。
3. low 等 10 分鐘仍排在剛進來的 high 之後；晉升後勝過 normal 以下的新任務，但不勝過 high。
4. 同層內維持原行為（aging、SJF、warm hit）。
5. Drain：high 被 `vram_cold_load_guard` 擋、同主機 low 可跑 → `drain_after_s` 後 low 拿到 `drain_for_higher_priority`；主機閒置後觸發 resource recovery；新遙測回報後派送 high。
6. Drain 不影響其他主機，也不影響同主機其他空閒 GPU 的單卡任務。
7. high 改由其他主機接單 → 原主機的 drain 立即解除。
8. `drain_max_s` 逾時 → 解除並記錄決策。
9. `strict_priority_bands=false` → 與現行排序完全一致（回歸測試）。
10. 控制任務（`model_action`）仍排在所有推論任務之前。

實機驗證：讓 Paper Atlas 灌入一批任務占滿 LM Studio 主機，再送一筆 AI Digest（priority 8），量測 AI Digest 的等待時間應約等於當下執行中任務的剩餘時間。

---

## 8. 實作順序

1. Band 排序與晉升（`dispatch.py`、`insight.py`）＋測試 1–4、9、10。
2. Drain blocker（`dispatch.py`／`evaluation.py`）＋測試 5–8。
3. Migration（四個 policy 欄位）、`explain_wait`、決策紀錄。
4. AI Digest 與 Paper Atlas 客戶端各自帶上 `X-GCC-Priority`。
5. 實機驗證。

## 9. 不做的事

- 不搶占、不中斷、不取消執行中的任務。
- 不做 GPU 放置或硬性 VRAM 保留；drain 只是停止在該主機開新的低優先任務。
