// Localization of backend API errors and legacy backend strings (kept JSX-free so node --test can import it).
import type { Locale } from './i18n';

// Backend errors carry a stable `code` and an English `detail`; zh-TW text is keyed by code.
// Keep in sync with ApiError codes in backend/app (grep "ApiError(").
export const API_ERROR_ZH: Record<string, string> = {
  invalid_credentials: '帳號或密碼錯誤。',
  login_rate_limited: '登入失敗次數過多，請稍後再試。',
  host_password_invalid: '主機操作密碼錯誤。',
  host_password_rate_limited: '密碼嘗試次數過多，請稍後再試。',
  host_password_unsupported: '模擬主機不支援操作密碼設定。',
  current_password_invalid: '目前密碼錯誤。',
  host_locked: '此主機已啟用操作密碼保護，請先解鎖。',
  host_address_busy: '此主機仍有執行中或待確認的工作，請在工作結束後再修改位址。',
  host_address_changed: '主機位址已更新，請重試。',
  host_already_registered: '此主機名稱或位址已加入。',
  node_id_conflict: '主機識別名稱已由另一種連線方式使用。',
  node_not_found: '找不到這台主機。',
  host_unavailable: '主機目前離線或停止接單，無法操作。',
  host_busy: '主機仍有排隊、執行中或待確認的工作，請等待完成。',
  agent_update_required: '請更新主機 Agent 以支援模型載入與卸載。',
  runtime_lifecycle_unsupported: 'vLLM 與 llama-server 於啟動時管理模型，不支援動態載入／卸載。',
  unsupported_runtime: '不支援的執行器。',
  comfyui_offline: '尚未連線至 ComfyUI 服務，無法操作模型。',
  comfyui_model_invalid: '請選擇此主機 ComfyUI 可載入的模型。',
  comfyui_unload_target_invalid: '請選擇有效的 ComfyUI 模型或卸載全部快取。',
  comfyui_preload_only: '此 ComfyUI 模型僅提供預載，請選擇 Checkpoint / Diffusion / GGUF 模型或自訂 Workflow。',
  runtime_status_unavailable: '尚未取得執行器狀態，請等待 Agent 更新。',
  model_not_on_host: '請選擇此主機已安裝或已載入的模型。',
  gpu_selection_load_only: '只有載入模型時可以指定 GPU。',
  ollama_gpu_selection_unsupported: 'Ollama 目前的連線方式不支援逐模型指定 GPU。',
  comfyui_gpu_placement_unsupported: '此 ComfyUI 服務不支援指定目標 GPU。',
  comfyui_single_gpu_only: 'ComfyUI 單一模型僅支援指定一張 GPU。',
  lmstudio_gpu_placement_unavailable: 'LM Studio SDK 尚未就緒，暫時無法指定 GPU 載入。',
  gpu_index_invalid: '請選擇有效的 GPU 編號。',
  gpu_index_unknown: '指定的 GPU 編號不在此主機的可用裝置清單中。',
  replace_unsupported: '只有 LM Studio 或 ComfyUI 載入模型時可以切換配置。',
  load_config_lmstudio_only: '只有 LM Studio 載入模型時可以設定載入參數。',
  comfyui_load_options_only: '只有 ComfyUI 載入模型時可以設定 weight_dtype 或 clip_device。',
  storage_entry_changed: '模型已變更，請重新整理。',
  model_not_text_capable: '此模型不支援文字推論，僅提供載入與卸載。',
  fallback_not_text_capable: '備援模型不支援文字推論。',
  artifact_too_large: '產出檔案超過大小上限。',
  attempt_not_active: '這次執行已結束，無法再上傳或操作。',
  storage_delete_in_progress: '刪除作業進行中，請稍候。',
  storage_delete_unconfirmed: '無法確認遠端刪除結果，請重新整理磁碟清單。',
  storage_entry_not_deletable: '此模型檔案目前無法刪除。',
  dkol_capability_unavailable: '尚無 GCC 主機回報所需的 Digital KOL runner、模型、LoRA 或姿勢能力。',
  model_action_in_flight: '模型操作已送出，必須等待執行器確認完成。',
  model_action_retry_unsupported: '請從模型管理重新提交操作，以重新檢查主機狀態。',
  web_auth_required: '請先登入主控台。',
  rate_limited: '請求過於頻繁，請稍後再試。',
};

function errorCode(error: unknown): string | undefined {
  if (error && typeof error === 'object' && 'code' in error) {
    const code = (error as { code?: unknown }).code;
    return typeof code === 'string' ? code : undefined;
  }
  return undefined;
}

export function localizeApiError(error: unknown, fallback: string, locale: Locale): string {
  const code = errorCode(error);
  if (locale === 'zh-TW' && code && API_ERROR_ZH[code]) return API_ERROR_ZH[code];
  if (error instanceof Error && error.message) return translateBackendString(error.message, locale);
  return fallback;
}

export const BACKEND_EXACT_EN: Record<string, string> = {
  '服務要求 API 認證': 'Service requires API authentication',
  '回應不符合此服務格式': 'Unexpected response format for this service',
  '連線逾時': 'Connection timed out',
  '無法建立連線': 'Unable to establish connection',
  '已找到可連線的服務。': 'Reachable services found.',
  '未找到可用服務，請確認遠端服務已啟動並允許區網連線。': 'No reachable services found. Check that remote services are running and accessible on the LAN.',
  '請輸入主機 IP 或名稱，不含路徑或帳密。': 'Enter a host IP or hostname without path or credentials.',
  '此主機名稱或位址已加入。': 'This host name or address is already registered.',
  '請更新主機 Agent 以支援模型載入與卸載。': 'Update the host agent to enable model load/unload controls.',
  '主機目前離線或停止接單，無法操作模型。': 'Host is offline or in maintenance; model operations are disabled.',
  '尚未連線至 ComfyUI 服務，無法操作模型。': 'ComfyUI service is offline; model operations are disabled.',
  '尚未取得執行器狀態，請等待 Agent 更新。': 'Runtime status unavailable; waiting for agent sync.',
  '模擬任務完成。': 'Simulated job completed.',
  'Agent 已停止模擬工作。': 'Agent stopped the simulated job.',
  '操作密碼長度需至少 4 個字元。': 'Operation password must be at least 4 characters.',
  '操作密碼長度不可超過 128 個字元。': 'Operation password cannot exceed 128 characters.',
  '主機操作密碼錯誤。': 'Incorrect host operation password.',
  '目前密碼錯誤。': 'Current password is incorrect.',
  '模擬主機不支援操作密碼設定。': 'Simulated hosts do not support operation passwords.',
  '此主機已啟用操作密碼保護，請先驗證密碼以解鎖模型操作。': 'This host requires password verification before running model operations.',
  '密碼嘗試次數過多，請稍後再試。': 'Too many failed password attempts. Please try again shortly.',
};

export function translateBackendString(text: string, locale: Locale): string {
  if (locale === 'zh-TW' || !text) return text;
  if (BACKEND_EXACT_EN[text]) return BACKEND_EXACT_EN[text];
  const otherProcs = text.match(/^其他\s+(\d+)\s+個程序$/);
  if (otherProcs) return `${otherProcs[1]} other processes`;
  const reqFailed = text.match(/^請求失敗\s*\((\d+)\)$/);
  if (reqFailed) return `Request failed (${reqFailed[1]})`;
  return text;
}
