# 執行與安全邊界

GPU Control Center 堅持誠實說明系統的保證範圍，以及刻意**不宣稱**的能力：

- **每主機單一受管工作槽（1 slot per host）**：目前每台受管主機維持單一工作槽以確保模型載卸與推論互斥，不對外宣稱硬性 VRAM 預留或多槽併發塞卡。
- **選用協作式 VRAM 交接（`AUTO_VRAM_HANDOFF=true`）**：預設關閉。開啟後，主機 Agent 會在執行 ComfyUI 前盡力卸載閒置 Ollama 模型，或在 LLM 推論前釋放閒置 ComfyUI 顯存快取；**絕不**中斷執行中的 ComfyUI 佇列，且明確屬於協作式閒置驅逐而非硬性 VRAM 預留。
- **執行器 GPU 指定與伺服器常駐差異**：**LM Studio** 與 **ComfyUI** 支援載入時指定目標 GPU（`gpu_indices`）；**Ollama** 由服務自行分配 GPU；**vLLM** 與 **llama.cpp（`llama-server`）** 由推論伺服器本身常駐管理模型，不提供介面動態載入／卸載。
- **Apple Silicon 統一記憶體遙測**：macOS Apple Silicon 主機回報統一記憶體容量／使用量與 GPU 核心數；未開放免權限感測器的溫度、功耗與逐程序使用率會誠實顯示為 `—`。
- **不強制中止外部直連流量**：本平台僅序列化經中央 API（`/v1/*`、`/api/v1/*`）或 MCP（`/mcp`）送入的請求；若外部程序直接呼叫 Ollama 或 ComfyUI，排程器會偵測 GPU 壓力與 ComfyUI 佇列進行避讓，但不會強殺非受管程序。
- **主機回應性保護（Host Responsiveness Guards）**：當系統 RAM 使用率達 92%、可用 RAM 低於 4 GiB、Linux 記憶體 PSI `some avg10` 達 20%，或任一 GPU 達硬性溫度上限（預設 88°C）時，中央排程器會延後所有新的推論與模型載入請求。此保護適用於所有 SLA（包含 `realtime` 與 `allow_defer=false`），但當主機工作槽空閒時仍允許執行模型卸載。排程器面板與 API 可調整 RAM／PSI 門檻與顯示輸出 GPU 保護開關（PSI 門檻設為 0 停用 PSI 檢查；可用 RAM 保留量設為 0 停用絕對餘量檢查）。
- **逐卡顯存與顯示輸出保護**：當任一張 GPU 達 `vram_guard_pct`（預設 94%）時，即使另一張 GPU 閒置，新的冷載入與推論仍會延後；僅常駐熱命中模型可略過冷載入顯存檢查。啟用顯示輸出 GPU 保護時，若負責顯示輸出的 GPU 使用率達 90% 或觸及顯存上限，亦會延後新工作；偵測到外部進行中的 ComfyUI 佇列時同樣會延後派工。這些屬於保守的整機準入檢查，而非 GPU 落點配置或硬性 VRAM 預留。
- **自動閒置模型回收（Automatic Idle-Model Recovery）**：啟用 `auto_resource_recovery=true`（預設開啟）時，受資源壓力阻擋的請求在主機無受管工作達 `recovery_idle_s`（預設 30 秒）後，中央排程器可觸發一次 `scheduler-recovery` 卸載任務。回收任務共用主機單一工作槽，僅針對未使用的 Agent 納管 `llama-server` 模型或閒置 ComfyUI 快取，並在釋放前再次核對執行器閒置狀態；手動釘選模型、正在請求的目標模型、忙碌或排隊中的 ComfyUI、設密碼保護的主機、遠端服務與不支援的 Agent 皆會排除。系統會優先轉派至其他健康主機而非驅逐模型，每次僅釋放一個目標，遵守 `recovery_cooldown_s`（預設 60 秒）冷卻且每筆等待請求最多嘗試 3 次；釋放完成後仍需等待下一次心跳回報最新遙測才會恢復派工。
- **支援的回收範圍與遙測限制**：自動回收僅清除閒置 ComfyUI 快取並卸載 `/slots` 確認無處理中工作的本機 Agent 納管 `llama-server` 實例，遙測不明或不支援時一律採安全關閉（fail-closed）；外部 Ollama / LM Studio App / vLLM / llama.cpp 服務因缺乏獨佔閒置生命週期契約，不會自動卸載。準入保護與回收不會搬移執行中模型、不會中止現有工作或外部程序，也不保證新準入請求必定裝得下。
- **磁碟與模型檔案管理**：點擊主機的「系統磁碟」可查看總容量、已使用與可用空間，以及按佔用大小排列的模型檔案（Linux 優先顯示實際配置的磁碟區塊；其他平台回報檔案大小；共享 Ollama blobs 使清單大小不等於保證可釋放空間）。原生 Agent 掃描 `LMSTUDIO_MODELS_DIR` 與 `COMFYUI_MODELS_DIR`，遠端主機透過已連線 SSH 工作階段掃描。刪除前需明確確認模型名稱、路徑與容量，經中央佇列在主機在線／已解鎖／閒置且該執行器模型已全數卸載時執行，並在 `unlink` 前再次驗證檔案身分（路徑、裝置、inode、大小與 mtime）；卸載 VRAM 絕不會刪除磁碟檔案。
- **Ollama 常駐語意**：預設推論帶 `keep_alive=0`；經平台手動載入的模型維持 `keep_alive=-1` 直到卸載，生成結束後會核對 `/api/ps` 才釋放工作槽。
- **雲端 API 省錢試算說明**：Monitor → 電費面板中的自架 ROI 卡片，係依據區間內真實完成的本機 tokens 與生圖張數，對照公開且可透過環境變數自訂的 USD 雲端參考費率（`CLOUD_REF_INPUT_USD_PER_1M`、`CLOUD_REF_OUTPUT_USD_PER_1M`、`CLOUD_REF_EMBED_USD_PER_1M`、`CLOUD_REF_IMAGE_USD_EACH` 與選用 `CLOUD_REF_FX_RATE`）估算；所有數據皆明確標註為估算值，並預設排除維護與模擬任務。
- **模擬模式明確標記**：預設 `ENABLE_DEMO=false`；Demo 模式（`./scripts/demo.sh`）的所有模擬節點、指標與任務執行皆明確標記 `simulated: true`。
- **Linux 安全關機提醒**：請一律使用 `./scripts/stop.sh`（`make down`；僅需重啟前端時可加 `--web-only`）停止服務，`./scripts/start.sh` 在重建既有容器前亦會自動先呼叫 `./scripts/stop.sh`。部分 Linux 主機環境下 Docker daemon 直接送出停止訊號可能權限受限，**切勿重啟共用 Docker daemon**。

完整威脅模型、驗證邊界與漏洞通報管道請參閱 [SECURITY.md](../SECURITY.md)。
