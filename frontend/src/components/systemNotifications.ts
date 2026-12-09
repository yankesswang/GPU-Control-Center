import type { Job } from '../api';
import type { MtpPrerequisite } from './mtpDownload';

export interface MtpNoticeDetails {
  hostId: string;
  hostName: string;
  prerequisite: MtpPrerequisite;
}

export interface MtpNotice extends MtpNoticeDetails {
  id: string;
  date: string;
  read: boolean;
}

export const SYSTEM_NOTICES_KEY = 'gcc:system-notices:v1';

export function parseMtpNotices(raw: string | null): MtpNotice[] {
  if (!raw) return [];
  try {
    const items = JSON.parse(raw) as unknown;
    if (!Array.isArray(items)) return [];
    return items.filter((item): item is MtpNotice => item && typeof item === 'object' &&
      typeof item.id === 'string' && typeof item.hostId === 'string' && typeof item.hostName === 'string' &&
      (item.prerequisite === 'model' || item.prerequisite === 'engine') &&
      typeof item.date === 'string' && Number.isFinite(Date.parse(item.date)) && typeof item.read === 'boolean'
    ).slice(0, 30);
  } catch {
    return [];
  }
}

export function addMtpNotice(items: MtpNotice[], details: MtpNoticeDetails, date: string): MtpNotice[] {
  const id = `mtp:${details.hostId}:${details.prerequisite}`;
  return [{ id, ...details, date, read: false }, ...items.filter(item => item.id !== id)].slice(0, 30);
}

export function markMtpNoticesRead(items: MtpNotice[], id?: string): MtpNotice[] {
  return items.map(item => !item.read && (id === undefined || item.id === id) ? { ...item, read: true } : item);
}

export function importantSystemJobs(jobs: Job[], now: number): Job[] {
  const since = now - 24 * 60 * 60 * 1000;
  return jobs.filter(job => job.model !== 'demo.progress' && (
    job.status === 'unknown' ||
    (job.status === 'failed' && job.runtime_state.client_error !== true &&
      !job.runtime_state.mtp_prerequisite && Date.parse(job.finished_at || job.created_at) >= since)
  )).sort((a, b) => {
    if ((a.status === 'unknown') !== (b.status === 'unknown')) return a.status === 'unknown' ? -1 : 1;
    return Date.parse(b.finished_at || b.created_at) - Date.parse(a.finished_at || a.created_at);
  }).slice(0, 20);
}
