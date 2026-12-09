import type { Job, LmStudioLoadConfig, Node } from '../api';

export type MtpPrerequisite = 'model' | 'engine';

export function missingLmStudioMtpForLoad(node: Node, modelId: string, config?: LmStudioLoadConfig | null): MtpPrerequisite | null {
  if (!modelId.startsWith('lmstudio:') || (config?.mtp_draft_tokens ?? 0) <= 0) return null;
  const runtime = node.metrics.lmstudio;
  if (runtime?.backend === 'disk_only' || runtime?.mtp_supported === false) return 'engine';
  if (node.model_catalog?.find(model => model.id === modelId)?.mtp_supported === false) return 'model';
  return null;
}

export function missingLmStudioMtpFromJob(job: Job): MtpPrerequisite | null {
  if (job.status !== 'failed' || !job.model.startsWith('lmstudio:') || job.parameters.model_action !== 'load'
      || (job.parameters.load_config?.mtp_draft_tokens ?? 0) <= 0) return null;
  const prerequisite = job.runtime_state.mtp_prerequisite;
  return prerequisite === 'model' || prerequisite === 'engine' ? prerequisite : null;
}
