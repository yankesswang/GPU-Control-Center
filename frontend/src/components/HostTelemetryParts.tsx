import { Cpu, Database, Lightning, Plugs, Stack, Thermometer } from '@phosphor-icons/react';
import { type Node } from '../api';
import { useI18n } from '../i18n';
import { GraphicsCard, LoadRing, cardBrand } from './gpuDeviceParts';
import { memory, valid } from './gpuDeviceState';
import { gpuCode } from './modelDrag';
import { TelemetryErrorBanner } from './TelemetryErrorBanner';

export { TelemetryErrorBanner };

/** Hardware of a host managed over a saved SSH login (no agent): readings come from the periodic SSH scan. */
export function RemoteTelemetry({node}:{node:Node}) {
  const {t}=useI18n();
  const inventory=node.metrics.ssh_inventory;
  const hw=inventory?.hardware;
  const devices=hw?.gpus.length ? hw.gpus : [null];
  const noHardwareFallback = !inventory
    ? (!node.metrics.ssh_online || node.status === 'offline'
        ? t('無法連線至遠端主機讀取硬體即時資訊，請確認 SSH 連線與主機狀態。', 'Unable to reach the remote host for live hardware telemetry. Check SSH connectivity and host status.')
        : t('尚未透過 SSH 讀取硬體即時資訊，請從「管理應用」登入並偵測。', 'Hardware telemetry has not been scanned over SSH yet. Sign in via Manage apps to detect hardware.'))
    : null;
  return <div className="gcc-device-telemetry">
    {devices.map((gpu,i)=>{
      const total=gpu ? gpu.memory_total_mb : hw?.ram_total_gb && hw.ram_total_gb*1024;
      const used=gpu ? gpu.memory_used_mb : valid(total) && valid(hw?.ram_percent) ? total*hw.ram_percent/100 : null;
      const ratio=valid(total)&&total>0&&valid(used)?Math.min(100,used/total*100):null;
      const brand=gpu ? cardBrand(gpu) : null;
      const missingGpuReadings = !!gpu && gpu.memory_total_mb == null && gpu.utilization == null;
      const showError = missingGpuReadings
        || (i === 0 && (!!hw?.nvml_mismatch || !!hw?.gpu_error || !!inventory?.hardware_error || !!noHardwareFallback));
      return <div key={i} data-brand={brand || undefined}>
        <div className="gcc-device-head">
          <div><span className="gcc-device-label">{gpu ? [brand,gpuCode(gpu.index??i)].filter(Boolean).join(' ') : 'CPU'}</span>
            <h4>{gpu?.name || hw?.cpu || t('尚未讀取硬體','Hardware not scanned')}</h4></div>
          {inventory && <small className="gcc-muted gcc-device-updated">{t('最後更新','Updated')} <time dateTime={inventory.hardware_at ?? inventory.at}>{new Date(inventory.hardware_at ?? inventory.at).toLocaleString()}</time></small>}
        </div>
        {gpu ? <GraphicsCard brand={brand}/> : <div className="gcc-cpu-art"><Cpu size={88} weight="duotone" aria-hidden="true"/></div>}
        {showError && (
          <TelemetryErrorBanner
            nvmlMismatch={hw?.nvml_mismatch}
            gpuError={hw?.gpu_error}
            hardwareError={inventory?.hardware_error}
            fallbackMessage={missingGpuReadings
              ? t('已辨識顯示卡，但 nvidia-smi 無法取得即時監測數據，請檢查 NVIDIA 驅動與 NVML 版本。', 'GPU detected, but nvidia-smi returned no live readings. Check the NVIDIA driver and NVML versions.')
              : noHardwareFallback}
          />
        )}
        {hw && <div className="gcc-device-readings">
          <LoadRing value={gpu ? gpu.utilization : hw.cpu_percent} label={gpu?'GPU':'CPU'}/>
          <div className="gcc-memory-readout">
            <span><Database size={15}/>{gpu?t('顯存容量','VRAM Usage'):t('系統記憶體','System RAM')}{ratio!==null && <b className="gcc-memory-pct">{Math.round(ratio)}%</b>}</span>
            <strong>{memory(used)}<small> / {memory(total)} GB</small></strong>
            <div className="gcc-memory-cells">{Array.from({length:12},(_,j)=><span key={j}><i style={{transform:'scaleY('+Math.max(0,Math.min(1,(ratio??0)*.12-j))+')'}}/></span>)}</div>
          </div>
        </div>}
        <div className="gcc-device-vitals">
          {gpu ? <>
            <div className="gcc-vital--temp"><Thermometer size={20}/><span>{t('溫度','Temp')}<strong>{gpu.temperature_c??'—'} °C</strong></span></div>
            <div className="gcc-vital--power"><Lightning size={20}/><span>{t('功耗','Power')}<strong>{gpu.power_w??'—'} W</strong></span></div>
          </> : <>
            <div><Cpu size={20}/><span>{t('邏輯處理器','Logical CPUs')}<strong>{hw?.cores??'—'}</strong></span></div>
            <div><Stack size={20}/><span>GPU<strong>{t('未取得資料','Unavailable')}</strong></span></div>
          </>}
        </div>
      </div>;
    })}
    {hw?.gpus.length ? <small className="gcc-muted gcc-device-cpu"><span>{hw.cpu}</span><span>{hw.cores} CPU</span></small> : null}
  </div>;
}

/** A remote host that stopped answering: when it was last seen and the SSH error, if any. */
export function OfflineHost({node}:{node:Node}) {
  const {t}=useI18n();
  const inventory=node.metrics.ssh_inventory;
  const updated=inventory?.hardware_at ?? inventory?.at ?? node.last_seen;
  const error=inventory?.hardware_error;
  return <section className="gcc-offline-host">
    <div className="gcc-offline-line">
      <strong><Plugs size={20} aria-hidden="true"/>{t('主機離線','Host offline')}</strong>
      {updated && <span>{t('最後更新','Last updated')} <time dateTime={updated}>{new Date(updated).toLocaleString()}</time></span>}
    </div>
    <p>{t('請確認主機已開機，並檢查網路與 SSH 連線。','Check that the host is powered on and that the network and SSH are available.')}</p>
    {error && <details>
      <summary>{t('SSH 錯誤詳情','SSH error details')}</summary>
      <code>{error}</code>
    </details>}
  </section>;
}
