import type { Job } from './api';
import type { Locale } from './i18n';

export interface FormattedOpError {
  title: string;
  message: string;
  detail?: string;
}

const PREFIX_STRIPPERS: RegExp[] = [
  /^(?:ComfyUI\s*)?操作失敗[：:]\s*/i,
  /^推論服務拒絕或明確回報失敗[：:]\s*/i,
  /^llama-server\s*載入模型失敗（exit\s*\d+）[：:]?\s*/i,
  /^LM\s*Studio\s*載入模型失敗[：:]\s*/i,
  /^模型載入失敗[：:]\s*/i,
];

function stripRedundantPrefixes(raw: string): string {
  let out = raw.trim();
  let changed = true;
  while (changed) {
    changed = false;
    for (const re of PREFIX_STRIPPERS) {
      const next = out.replace(re, '').trim();
      if (next !== out) {
        out = next;
        changed = true;
      }
    }
  }
  return out;
}

function formatGpuList(indices: number[] | null | undefined, locale: Locale): string {
  if (!indices || indices.length === 0) return '';
  const unique = [...new Set(indices.filter(i => Number.isInteger(i) && i >= 0))].sort((a, b) => a - b);
  if (unique.length === 0) return '';
  const sep = locale === 'zh-TW' ? '、' : ', ';
  return `GPU ${unique.map(i => String(i).padStart(2, '0')).join(sep)}`;
}

function detectGpuLabel(raw: string, job: Job | null | undefined, locale: Locale): string {
  const jobGpus = job?.parameters?.gpu_indices;
  const cudaMatch = raw.match(/CUDA(\d+)/i);
  if (jobGpus && jobGpus.length > 0) {
    if (cudaMatch) {
      const idx = Number(cudaMatch[1]);
      if (Number.isInteger(idx) && idx >= 0 && idx < jobGpus.length) {
        return `GPU ${String(jobGpus[idx]).padStart(2, '0')}`;
      }
    }
    return formatGpuList(jobGpus, locale);
  }
  const explicitGpu = raw.match(/GPU\s*(\d+(?:[、,\s]+\d+)*)/i);
  if (explicitGpu) {
    const nums = explicitGpu[1].split(/[、,\s]+/).map(Number).filter(n => Number.isInteger(n));
    return formatGpuList(nums, locale);
  }
  if (cudaMatch) {
    return `GPU ${String(Number(cudaMatch[1])).padStart(2, '0')}`;
  }
  return '';
}

function extractStartupErrorMessage(raw: string): string | null {
  const match = raw.match(/LMSTUDIO_STARTUP_ERROR:\s*(\{[^|]+\})/);
  if (!match) return null;
  try {
    const parsed = JSON.parse(match[1]) as { message?: string };
    return typeof parsed.message === 'string' && parsed.message.trim() ? parsed.message.trim() : null;
  } catch {
    return null;
  }
}

function cleanTechnicalLine(raw: string): string {
  const stripped = stripRedundantPrefixes(raw)
    .replace(/\s*For more information check:\s*https?:\/\/\S+/gi, '')
    .trim();
  const startupMsg = extractStartupErrorMessage(stripped);
  const candidate = startupMsg || stripped.split(/\s*\|\s*/)[0] || stripped;
  return candidate
    .replace(/(?:[A-Za-z]:\\|\/|~\/)?[^\s:'"]+[/\\][^\s:'"]+\.(?:gguf|safetensors|ckpt|bin)['"]?\s*:?\s*/gi, '')
    .trim();
}

export function formatOperationError(
  rawError: string | null | undefined,
  locale: Locale,
  opts?: { job?: Job | null; translateApiText?: (s: string) => string },
): FormattedOpError {
  const zh = locale === 'zh-TW';
  const raw = (rawError || '').trim();
  if (!raw) {
    return {
      title: zh ? '操作失敗' : 'Operation failed',
      message: zh ? '請查看任務紀錄了解詳情。' : 'Check the job log for details.',
    };
  }

  const lower = raw.toLowerCase();
  const isUnload = opts?.job?.parameters?.model_action === 'unload';
  const gpuLabel = detectGpuLabel(raw, opts?.job, locale);
  const hasTechnicalLog =
    raw.includes(' | ') ||
    raw.includes('LMSTUDIO_STARTUP_ERROR') ||
    /For more information check:/i.test(raw) ||
    raw.length > 120;

  // 1. VRAM / CUDA Out of Memory
  if (
    /unable to allocate\s+cuda\d+\s+buffer/i.test(raw) ||
    lower.includes('out of memory') ||
    lower.includes('ggml_backend_cuda_buffer_type_alloc_buffer') ||
    lower.includes('insufficient memory') ||
    lower.includes('not enough memory') ||
    lower.includes('failed to allocate') ||
    raw.includes('顯存不足')
  ) {
    const title = zh ? '顯存不足，無法載入模型' : 'Insufficient VRAM';
    const message = gpuLabel
      ? (zh
        ? `${gpuLabel} 可用顯存不足，請先卸載其他模型或改選其他 GPU。`
        : `Not enough free VRAM on ${gpuLabel}. Unload another model or pick a different GPU.`)
      : (zh
        ? '可用顯存不足，請先卸載其他模型後再試。'
        : 'Not enough free VRAM. Unload another model and try again.');
    return { title, message, detail: hasTechnicalLog ? raw : undefined };
  }

  // 2. Context / KV cache allocation failure
  if (lower.includes('failed to create context') || lower.includes('kv cache') || raw.includes('推論上下文')) {
    return {
      title: zh ? '顯存不足，無法建立推論上下文' : 'Context allocation failed',
      message: zh
        ? '請調低 Context 長度或先釋放顯存後再試。'
        : 'Lower the context length or free up VRAM and try again.',
      detail: hasTechnicalLog ? raw : undefined,
    };
  }

  // 3. Model file missing / unsupported architecture
  if (
    lower.includes('failed to open gguf') ||
    lower.includes('unknown model architecture') ||
    lower.includes('invalid magic') ||
    lower.includes('no such file or directory') ||
    raw.includes('找不到模型檔案') ||
    raw.includes('模型檔案無法讀取')
  ) {
    return {
      title: zh ? '無法讀取模型檔案' : 'Unable to read model file',
      message: zh
        ? '檔案可能不存在、損毀，或目前引擎不支援此模型架構。'
        : 'The file may be missing, corrupted, or unsupported by the runtime.',
      detail: hasTechnicalLog ? raw : undefined,
    };
  }

  // 4. Timeout
  if (lower.includes('timed out') || lower.includes('timeout') || raw.includes('逾時')) {
    return {
      title: zh ? (isUnload ? '卸載逾時' : '載入逾時') : (isUnload ? 'Unload timed out' : 'Load timed out'),
      message: zh
        ? '等待推論服務回應逾時，請稍後再試或檢查服務狀態。'
        : 'The runtime took too long to respond. Try again or check runtime status.',
      detail: hasTechnicalLog ? raw : undefined,
    };
  }

  // 5. Connection refused / unreachable runtime
  if (
    lower.includes('connection refused') ||
    lower.includes('all connection attempts failed') ||
    raw.includes('無法建立連線')
  ) {
    return {
      title: zh ? '無法連線至推論服務' : 'Unable to reach runtime',
      message: zh
        ? '請確認推論服務已啟動且網路連線正常。'
        : 'Verify that the inference service is running and reachable.',
      detail: hasTechnicalLog ? raw : undefined,
    };
  }

  // 6. Generic fallback: strip stacked prefixes & technical noise cleanly
  const cleaned = cleanTechnicalLine(raw);
  const translated = opts?.translateApiText ? opts.translateApiText(cleaned) : cleaned;
  const fallbackTitle = zh
    ? (isUnload ? '卸載失敗' : '載入失敗')
    : (isUnload ? 'Unload failed' : 'Load failed');
  const message = translated || (zh ? '請查看詳細資訊或任務紀錄。' : 'See details or job log.');
  return {
    title: fallbackTitle,
    message,
    detail: hasTechnicalLog && raw !== message ? raw : undefined,
  };
}
