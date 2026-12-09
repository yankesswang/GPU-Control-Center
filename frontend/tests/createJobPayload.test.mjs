import assert from 'node:assert/strict';
import {test} from 'node:test';
import {buildJobPayload} from '../src/components/createJobPayload.ts';
import {DEFAULT_COMFY, EMPTY_SAMPLING} from '../src/components/createJobPresets.ts';

const base = overrides => ({
  model: 'lmstudio:qwen3-8b',
  defaultName: 'Text Inference',
  name: '',
  source: 'console',
  priority: '0',
  prompt: 'hello',
  systemPrompt: '',
  maxTokens: '512',
  steps: '20',
  sampling: {...EMPTY_SAMPLING},
  comfyGen: {...DEFAULT_COMFY},
  slaClass: '',
  deadlineSeconds: '',
  preferredNodeId: '',
  fallbackModel: '',
  ...overrides,
});

const build = overrides => {
  const result = buildJobPayload(base(overrides));
  assert.equal(result.ok, true);
  return result.payload;
};

test('LLM defaults: blank optional fields are omitted and the default name is used', () => {
  assert.deepEqual(build({}), {
    name: 'Text Inference', source: 'console', model: 'lmstudio:qwen3-8b', priority: 0,
    prompt: 'hello', max_tokens: 512, steps: 20,
  });
});

test('LLM sampling parameters are parsed, rounded and range-checked', () => {
  const p = build({
    name: '  My job  ', source: '  ', priority: '7', prompt: '  keep spacing ', systemPrompt: '  Be terse. ', maxTokens: '99999',
    sampling: {
      ...EMPTY_SAMPLING, temperature: '0.7', topP: '0.9', topK: '40.6', minP: '0.05', repeatPenalty: '1.1',
      presencePenalty: '-0.5', frequencyPenalty: '0.25', seed: '42', numCtx: '8192', stop: '###, END\n\nSTOP,,',
    },
  });
  assert.equal(p.name, 'My job');
  assert.equal(p.source, 'console');
  assert.equal(p.priority, 7);
  assert.equal(p.prompt, '  keep spacing ', 'LLM prompts are sent verbatim');
  assert.equal(p.system_prompt, 'Be terse.');
  assert.equal(p.max_tokens, 32768);
  assert.equal(p.temperature, 0.7);
  assert.equal(p.top_p, 0.9);
  assert.equal(p.top_k, 41);
  assert.equal(p.min_p, 0.05);
  assert.equal(p.repeat_penalty, 1.1);
  assert.equal(p.presence_penalty, -0.5);
  assert.equal(p.frequency_penalty, 0.25);
  assert.equal(p.seed, 42);
  assert.equal(p.num_ctx, 8192);
  assert.deepEqual(p.stop, ['###', 'END', 'STOP']);
});

test('LLM edge cases: invalid max tokens, negative seed, tiny context, empty stop list, 16-stop cap', () => {
  const p = build({maxTokens: 'abc', sampling: {...EMPTY_SAMPLING, seed: '-1', numCtx: '128', stop: ' , \n '}});
  assert.equal(p.max_tokens, 512);
  assert.equal('seed' in p, false);
  assert.equal('num_ctx' in p, false);
  assert.equal('stop' in p, false);
  const many = Array.from({length: 20}, (_, i) => `s${i}`).join(',');
  assert.equal(build({sampling: {...EMPTY_SAMPLING, stop: many}}).stop.length, 16);
  assert.equal(build({maxTokens: '0'}).max_tokens, 512);
});

test('reasoning_effort only for LM Studio, think only for Ollama', () => {
  const sampling = {...EMPTY_SAMPLING, reasoningEffort: 'high', think: 'on'};
  const lms = build({sampling});
  assert.equal(lms.reasoning_effort, 'high');
  assert.equal('think' in lms, false);
  const ollama = build({model: 'ollama:llama3', sampling});
  assert.equal(ollama.think, true);
  assert.equal('reasoning_effort' in ollama, false);
  assert.equal(build({model: 'ollama:llama3', sampling: {...EMPTY_SAMPLING, think: 'off'}}).think, false);
  const vllm = build({model: 'vllm:qwen', sampling});
  assert.equal('think' in vllm || 'reasoning_effort' in vllm, false);
});

test('ComfyUI txt2img defaults', () => {
  assert.deepEqual(build({model: 'comfyui:flux.safetensors', prompt: '  a fox  ', defaultName: 'ComfyUI Image Generation'}), {
    name: 'ComfyUI Image Generation', source: 'console', model: 'comfyui:flux.safetensors', priority: 0,
    task_type: 'image_generate', prompt: 'a fox', width: 1024, height: 1024, steps: 20, cfg: 7,
    sampler_name: 'euler', scheduler: 'normal', batch_size: 1, denoise: 1,
  });
});

test('ComfyUI clamps, optional components, LoRA strengths, GPU index and img2img', () => {
  const p = build({
    model: 'comfyui:wan.safetensors',
    comfyGen: {
      ...DEFAULT_COMFY, negativePrompt: ' blurry ', width: '', height: '768.4', steps: '400', cfg: '', samplerName: '',
      scheduler: '', batchSize: '99', denoise: '', seed: '123', weightDtype: 'fp8_e4m3fn', clipName: 'clip.safetensors',
      clipType: 'wan', vaeName: 'vae.safetensors', loraName: 'lora.safetensors', loraStrengthModel: '1.25',
      loraStrengthClip: '', gpuIndex: '1', inputImage: 'data:image/png;base64,AAAA',
    },
  });
  assert.equal(p.negative_prompt, 'blurry');
  assert.equal(p.width, 1024);
  assert.equal(p.height, 768);
  assert.equal(p.steps, 150);
  assert.equal(p.cfg, 7);
  assert.equal(p.sampler_name, 'euler');
  assert.equal(p.scheduler, 'normal');
  assert.equal(p.batch_size, 8);
  assert.equal('denoise' in p, false);
  assert.equal(p.seed, 123);
  assert.equal(p.weight_dtype, 'fp8_e4m3fn');
  assert.equal(p.clip_name, 'clip.safetensors');
  assert.equal(p.clip_type, 'wan');
  assert.equal(p.vae_name, 'vae.safetensors');
  assert.equal(p.lora_name, 'lora.safetensors');
  assert.equal(p.lora_strength_model, 1.25);
  assert.equal('lora_strength_clip' in p, false);
  assert.equal(p.gpu_index, 1);
  assert.equal(p.input_image, 'data:image/png;base64,AAAA');
  assert.equal(build({model: 'comfyui:x', comfyGen: {...DEFAULT_COMFY, steps: '0', batchSize: '0'}}).steps, 1);
  const noLora = build({model: 'comfyui:x', comfyGen: {...DEFAULT_COMFY, loraStrengthModel: '2'}});
  assert.equal('lora_strength_model' in noLora, false, 'strengths only apply with a LoRA');
  assert.equal('gpu_index' in build({model: 'comfyui:x', comfyGen: {...DEFAULT_COMFY, gpuIndex: '-1'}}), false);
  assert.equal('weight_dtype' in build({model: 'comfyui:x'}), false);
});

test('ComfyUI workflow: valid JSON with overrides, invalid and empty workflows, invalid overrides', () => {
  const wf = {6: {class_type: 'KSampler', inputs: {seed: 1}}};
  const p = build({
    model: 'comfyui:workflow', prompt: '  ', comfyGen: {...DEFAULT_COMFY, workflowJson: JSON.stringify(wf), overridesJson: '{"6": {"steps": 9}}'},
  });
  assert.equal(p.task_type, 'comfy_workflow');
  assert.deepEqual(p.workflow, wf);
  assert.deepEqual(p.overrides, {6: {steps: 9}});
  assert.equal(p.steps, 20);
  assert.equal(p.prompt, '');
  const arrayOverrides = build({model: 'comfyui:workflow', comfyGen: {...DEFAULT_COMFY, workflowJson: '{"a":1}', overridesJson: '[1]'}});
  assert.equal('overrides' in arrayOverrides, false, 'non-object overrides are ignored');
  const fail = comfyGen => buildJobPayload(base({model: 'comfyui:workflow', comfyGen: {...DEFAULT_COMFY, ...comfyGen}}));
  assert.deepEqual(fail({workflowJson: '{not json'}), {ok: false, error: 'workflow_invalid_json'});
  for (const empty of ['{}', '[]', 'null', '42']) {
    assert.deepEqual(fail({workflowJson: empty}), {ok: false, error: 'workflow_empty'}, empty);
  }
  assert.deepEqual(fail({workflowJson: '{"a":1}', overridesJson: '{oops'}), {ok: false, error: 'overrides_invalid_json'});
});

test('demo jobs send simulated steps and no prompt', () => {
  assert.deepEqual(build({model: 'demo.progress', prompt: 'ignored', steps: '35', defaultName: 'Scheduler Demo Job'}), {
    name: 'Scheduler Demo Job', source: 'console', model: 'demo.progress', priority: 0, prompt: '', max_tokens: 256, steps: 35,
  });
});

test('scheduling fields; fallback only for non-ComfyUI models that differ from the primary', () => {
  const p = build({slaClass: 'batch', deadlineSeconds: ' 120 ', preferredNodeId: 'gpu-box', fallbackModel: 'ollama:llama3'});
  assert.equal(p.sla_class, 'batch');
  assert.equal(p.deadline_seconds, 120);
  assert.equal(p.preferred_node_id, 'gpu-box');
  assert.deepEqual(p.fallback_models, ['ollama:llama3']);
  assert.equal('fallback_models' in build({fallbackModel: 'lmstudio:qwen3-8b'}), false);
  assert.equal('fallback_models' in build({model: 'comfyui:x', fallbackModel: 'ollama:llama3'}), false);
  const none = build({deadlineSeconds: '   '});
  assert.equal('deadline_seconds' in none || 'sla_class' in none || 'preferred_node_id' in none, false);
});

test('Ollama jobs preserve the draft count, including an explicit zero', () => {
  for (const draftNumPredict of ['0', '2']) {
    const sampling = {...EMPTY_SAMPLING, draftNumPredict};
    assert.equal(build({model: 'ollama:test', sampling}).draft_num_predict, Number(draftNumPredict));
    assert.equal(build({sampling}).draft_num_predict, undefined);
  }
  assert.equal(build({model: 'ollama:test'}).draft_num_predict, undefined);
});
