import { WarningCircle } from '@phosphor-icons/react';
import { useI18n } from '../i18n';

/** Why a host's live hardware readings are missing (driver/NVML mismatch, SSH probe error, ...). */
export function TelemetryErrorBanner({
  nvmlMismatch,
  gpuError,
  hardwareError,
  fallbackMessage,
}: {
  nvmlMismatch?: boolean;
  gpuError?: string | null;
  hardwareError?: string | null;
  fallbackMessage?: string | null;
}) {
  const { t } = useI18n();
  const summary = nvmlMismatch
    ? t(
        '無法讀取 GPU 即時資訊：NVIDIA 核心驅動與 NVML 版本不一致（常見於驅動更新後尚未重開機）。',
        'Unable to read live GPU telemetry: NVIDIA kernel driver and NVML version mismatch (commonly after a driver update before reboot).'
      )
    : hardwareError
      ? t('無法透過 SSH 更新硬體即時資訊。', 'Unable to refresh live hardware telemetry over SSH.')
      : gpuError
        ? t('無法讀取 GPU 即時資訊，請檢查顯示卡驅動程式或系統狀態。', 'Unable to read live GPU telemetry. Check the GPU driver and host status.')
        : fallbackMessage || null;
  const detail = hardwareError || gpuError || null;
  if (!summary && !detail) return null;
  return (
    <div role="alert" className="gcc-telemetry-error">
      <WarningCircle size={16} weight="fill" aria-hidden="true"/>
      <div>
        {summary && <p>{summary}</p>}
        {detail && <code>{detail}</code>}
      </div>
    </div>
  );
}
