import assert from 'node:assert/strict';
import { test } from 'node:test';
import { missingLmStudioMtpForLoad, missingLmStudioMtpFromJob } from '../src/components/mtpDownload.ts';

test('only explicit MTP requests with a known missing prerequisite show a preflight prompt', () => {
  const model = 'lmstudio:test';
  const node = {
    model_catalog: [{ id: model, mtp_supported: false }],
    metrics: { lmstudio: { backend: 'direct_llama', mtp_supported: true } },
  };
  assert.equal(missingLmStudioMtpForLoad(node, model, { mtp_draft_tokens: 2 }), 'model');
  assert.equal(missingLmStudioMtpForLoad(node, model, { mtp_draft_tokens: 0 }), null);
  assert.equal(missingLmStudioMtpForLoad(node, 'ollama:test', { mtp_draft_tokens: 2 }), null);
  node.metrics.lmstudio.mtp_supported = false;
  assert.equal(missingLmStudioMtpForLoad(node, model, { mtp_draft_tokens: 2 }), 'engine');
  delete node.metrics.lmstudio.mtp_supported;
  delete node.model_catalog[0].mtp_supported;
  assert.equal(missingLmStudioMtpForLoad(node, model, { mtp_draft_tokens: 2 }), null);
});

test('only a confirmed prerequisite failure opens the download dialog after dispatch', () => {
  const job = {
    model: 'lmstudio:test',
    status: 'failed',
    parameters: { model_action: 'load', load_config: { mtp_draft_tokens: 1 } },
    runtime_state: { mtp_prerequisite: 'model' },
  };
  assert.equal(missingLmStudioMtpFromJob(job), 'model');
  assert.equal(missingLmStudioMtpFromJob({ ...job, status: 'running' }), null);
  assert.equal(missingLmStudioMtpFromJob({ ...job, runtime_state: {} }), null);
});
