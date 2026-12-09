import {useEffect, useState} from 'react';
import {api, ApiError, type Node} from '../api';
import {useI18n} from '../i18n';
import {sshErrorMessage} from './SSHTelemetryControl';

type RetestResult = {
  reachable: boolean;
  checks: {provider: string; ok: boolean; reason?: string}[];
  ssh: {attempted: boolean; connected: boolean; code: string | null};
  node: Node;
};

/** Probe a remote host's services now and retry SSH key auto-connect without waiting for backoff. */
export function useRetestConnection(node: Node, onNodeChange?: (node: Node) => void) {
  const {t} = useI18n();
  const [pending,setPending] = useState(false);
  const [message,setMessage] = useState<{ok:boolean;text:string}|null>(null);

  useEffect(()=>{
    if (!message) return;
    const timer = window.setTimeout(()=>setMessage(null), 8000);
    return ()=>window.clearTimeout(timer);
  },[message]);

  useEffect(() => setMessage(null), [node.connection_host]);

  async function retest() {
    if (pending || !node.connection_host || node.mode === 'demo') return;
    setPending(true);
    setMessage(null);
    try {
      const result = await api<RetestResult>(`/nodes/${encodeURIComponent(node.id)}/connections/retest`,'POST',undefined,30000);
      onNodeChange?.(result.node);
      const okServices = result.checks.filter(c=>c.ok).map(c=>c.provider);
      const parts: string[] = [];
      parts.push(result.reachable
        ? t(`服務可連線：${okServices.join('、')}`, `Services reachable: ${okServices.join(', ')}`)
        : t('服務仍無法連線', 'Services still unreachable'));
      if (result.ssh.attempted) {
        parts.push(result.ssh.connected
          ? t('SSH 已重新連線', 'SSH reconnected')
          : t(`SSH 連線失敗${result.ssh.code ? `：${sshErrorMessage(result.ssh.code,t) || result.ssh.code}` : ''}`,
            `SSH failed${result.ssh.code ? `: ${sshErrorMessage(result.ssh.code,t) || result.ssh.code}` : ''}`));
      }
      setMessage({ok: result.reachable && (!result.ssh.attempted || result.ssh.connected), text: parts.join(t('；','; '))});
    } catch (err) {
      setMessage({ok:false, text: err instanceof ApiError ? err.message : t('重新測試失敗','Retest failed')});
    } finally {
      setPending(false);
    }
  }

  return {pending, message, retest};
}
