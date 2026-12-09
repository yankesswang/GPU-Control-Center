import type { DiskVolume, Node } from '../api';

export const DISK_WARN_PCT = 85;
export const DISK_CRIT_PCT = 92;
export const DISK_WARN_FREE_GB = 20;
export const DISK_CRIT_FREE_GB = 10;
export const INODE_WARN_PCT = 85;
export const INODE_CRIT_PCT = 95;

export type DiskLevel = 'ok' | 'warning' | 'critical';

export interface NodeDiskAssessment {
  level: DiskLevel;
  percent: number | null;
  freeBytes: number | null;
  freeGb: number | null;
  totalBytes: number | null;
  inodePercent: number | null;
  worstVolume: DiskVolume | null;
  secondaryAlertVolume: DiskVolume | null;
}

const GIB = 1024 ** 3;

function rankLevel(level: DiskLevel): number {
  return level === 'critical' ? 2 : level === 'warning' ? 1 : 0;
}

export function volumeDiskLevel(percent?: number | null, freeBytes?: number | null): DiskLevel {
  const freeGb = freeBytes != null && Number.isFinite(freeBytes) && freeBytes >= 0 ? freeBytes / GIB : null;
  const pct = percent != null && Number.isFinite(percent) ? percent : null;
  if ((pct != null && pct >= DISK_CRIT_PCT) || (freeGb != null && freeGb < DISK_CRIT_FREE_GB)) {
    return 'critical';
  }
  if ((pct != null && pct >= DISK_WARN_PCT) || (freeGb != null && freeGb < DISK_WARN_FREE_GB)) {
    return 'warning';
  }
  return 'ok';
}

export function assessNodeDisk(node: Node): NodeDiskAssessment {
  const m = node.metrics || {};
  const percent = m.disk_percent != null && Number.isFinite(m.disk_percent) ? m.disk_percent : null;
  const freeBytes = m.disk_free_bytes != null && Number.isFinite(m.disk_free_bytes) ? m.disk_free_bytes : null;
  const totalBytes = m.disk_total_bytes != null && Number.isFinite(m.disk_total_bytes) ? m.disk_total_bytes : null;
  const freeGb = freeBytes != null && freeBytes >= 0 ? freeBytes / GIB : null;
  const inodePercent = m.disk_inode_percent != null && Number.isFinite(m.disk_inode_percent) ? m.disk_inode_percent : null;

  let level: DiskLevel = volumeDiskLevel(percent, freeBytes);
  if (inodePercent != null) {
    const inodeLevel: DiskLevel = inodePercent >= INODE_CRIT_PCT ? 'critical' : inodePercent >= INODE_WARN_PCT ? 'warning' : 'ok';
    if (rankLevel(inodeLevel) > rankLevel(level)) level = inodeLevel;
  }

  let secondaryAlertVolume: DiskVolume | null = null;
  let secondaryRank = 0;
  let worstVolume: DiskVolume | null = null;
  let worstRank = -1;
  for (const vol of m.disk_volumes || []) {
    if (!vol || typeof vol.mount !== 'string') continue;
    const vl = volumeDiskLevel(vol.percent, vol.free_bytes);
    const vr = rankLevel(vl);
    if (vr > worstRank || (vr === worstRank && (vol.percent ?? -1) > (worstVolume?.percent ?? -1))) {
      worstRank = vr;
      worstVolume = vol;
    }
    if (!vol.is_system && vr > 0) {
      if (vr > secondaryRank || (vr === secondaryRank && (vol.percent ?? -1) > (secondaryAlertVolume?.percent ?? -1))) {
        secondaryRank = vr;
        secondaryAlertVolume = vol;
      }
      if (vr > rankLevel(level)) level = vl;
    }
  }

  return {
    level,
    percent,
    freeBytes,
    freeGb,
    totalBytes,
    inodePercent,
    worstVolume,
    secondaryAlertVolume,
  };
}

export function formatDiskSize(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—';
  if (value >= 1024 ** 4) return `${(value / 1024 ** 4).toFixed(2)} TiB`;
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(1)} GiB`;
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MiB`;
  return `${Math.round(value / 1024)} KiB`;
}
