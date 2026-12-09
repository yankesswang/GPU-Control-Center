import { ArrowCounterClockwise, Shuffle, SlidersHorizontal, Sparkle } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import { ClearableParam } from './ClearableParam';
import { CTX_PRESETS, LLM_PRESETS, MAX_TOKEN_PRESETS } from './createJobPresets';
import type { SamplingForm } from './useCreateJobForm';

/** Text inference: system prompt, prompt, sampling presets and parameters for LM Studio / Ollama / vLLM / llama.cpp. */
export function CreateJobLlmFields({ samplingForm, isLmStudio, isOllama, systemPrompt, setSystemPrompt, prompt, setPrompt, setPromptTouched, promptError, maxTokens, setMaxTokens, resetLlmParams, busy }: {
  samplingForm: SamplingForm;
  isLmStudio: boolean;
  isOllama: boolean;
  systemPrompt: string;
  setSystemPrompt: (value: string) => void;
  prompt: string;
  setPrompt: (value: string) => void;
  setPromptTouched: (value: boolean) => void;
  promptError: string;
  maxTokens: string;
  setMaxTokens: (value: string) => void;
  resetLlmParams: () => void;
  busy: boolean;
}) {
  const { t } = useI18n();
  const { sampling, activePreset, updateSampling, applyLlmPreset, advancedSamplingCount } = samplingForm;
  return (
    <>
      <label className="gcc-field">
        <span>{t('系統提示詞 (System Prompt)', 'System Prompt')} <small>{t('選填', 'Optional')}</small></span>
        <textarea
          name="system_prompt"
          rows={2}
          value={systemPrompt}
          onChange={e => setSystemPrompt(e.target.value)}
          disabled={busy}
          maxLength={16000}
          placeholder={t('例如：你是一位專業的工程助手，請用條列式繁體中文回覆。', 'e.g. You are a concise technical assistant.')}
        />
      </label>

      <label className="gcc-field">
        <span>{t('提示詞', 'Prompt')} <small>{t('必填', 'Required')}</small></span>
        <textarea
          name="prompt"
          rows={5}
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          onBlur={() => setPromptTouched(true)}
          autoFocus
          required
          aria-invalid={!!promptError}
          aria-describedby="prompt-help"
          maxLength={32000}
          placeholder={t('例如：請用三點說明 GPU 排程的用途。', 'e.g. Summarize the benefits of centralized GPU scheduling in 3 bullet points.')}
        />
        <span id="prompt-help" className={`gcc-field-help${promptError ? ' is-error' : ''}`}>
          {promptError || t('文字會逐步顯示在任務詳情中。', 'Generated text streams live in the job details panel.')}
        </span>
      </label>

      <section className="gcc-param-panel" aria-label={t('模型推論參數', 'Model Inference Parameters')}>
        <div className="gcc-param-panel-head">
          <div>
            <h3><SlidersHorizontal size={15} />{t('模型推論參數', 'Model Parameters')}</h3>
            <p>{t('相容 LM Studio / Ollama / vLLM / llama.cpp 取樣控制，未設定項目使用模型預設值。', 'Sampling controls for LM Studio, Ollama, vLLM, and llama.cpp. Blank fields use runtime defaults.')}</p>
          </div>
          <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={resetLlmParams} disabled={busy}>
            <ArrowCounterClockwise size={14} />{t('重設', 'Reset')}
          </button>
        </div>

        <div className="gcc-param-presets" role="group" aria-label={t('參數快速預設', 'Parameter presets')}>
          {LLM_PRESETS.map(p => (
            <button
              key={p.id}
              type="button"
              className={`gcc-preset-btn${activePreset === p.id ? ' is-active' : ''}`}
              title={t(p.descZh, p.descEn)}
              disabled={busy}
              onClick={() => applyLlmPreset(p.id)}
            >
              {p.id !== 'default' && <Sparkle size={13} />}
              {t(p.zh, p.en)}
            </button>
          ))}
        </div>

        <div className="gcc-param-grid">
          <ClearableParam label={t('溫度 (Temperature)', 'Temperature')} value={sampling.temperature} clearLabel={t('清除溫度設定', 'Clear temperature')} onChange={v => updateSampling('temperature', v)} range={[0, 2, 0.05, 0.7]} input={[0, 2, 0.05]} busy={busy} />

          <ClearableParam label="Top P" value={sampling.topP} clearLabel={t('清除 Top P 設定', 'Clear Top P')} onChange={v => updateSampling('topP', v)} range={[0, 1, 0.01, 0.95]} input={[0, 1, 0.01]} busy={busy} />

          <div className="gcc-param-control">
            <div className="gcc-param-head">
              <span>{t('最大輸出 Tokens', 'Max Output Tokens')}</span>
              <strong className="gcc-param-val">{maxTokens}</strong>
            </div>
            <div className="gcc-range-row">
              <input type="range" min={64} max={8192} step={64} value={Math.min(8192, Math.max(64, Number(maxTokens) || 512))} onChange={e => setMaxTokens(e.target.value)} disabled={busy} />
              <input type="number" min={1} max={32768} value={maxTokens} onChange={e => setMaxTokens(e.target.value)} required disabled={busy} className="gcc-param-num" />
            </div>
            <div className="gcc-chip-row">
              {MAX_TOKEN_PRESETS.map(v => (
                <button key={v} type="button" className={`gcc-param-chip${Number(maxTokens) === v ? ' is-active' : ''}`} onClick={() => setMaxTokens(String(v))} disabled={busy}>
                  {v >= 1024 ? `${v / 1024}K` : v}
                </button>
              ))}
            </div>
          </div>

          {isLmStudio && (
            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('思考強度 (Reasoning Effort)', 'Reasoning Effort')}</span>
                <small>{t('適用支援思考鏈的模型', 'For reasoning models')}</small>
              </div>
              <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('思考強度', 'Reasoning Effort')}>
                {([
                  { id: '', text: t('預設', 'Auto') },
                  { id: 'off', text: t('關閉', 'Off') },
                  { id: 'low', text: t('低', 'Low') },
                  { id: 'medium', text: t('中', 'Med') },
                  { id: 'high', text: t('高', 'High') },
                ] as const).map(opt => (
                  <button key={opt.id || 'auto'} type="button" role="radio" aria-checked={sampling.reasoningEffort === opt.id} className={`gcc-tri-btn${sampling.reasoningEffort === opt.id ? ' is-active' : ''}`} disabled={busy} onClick={() => updateSampling('reasoningEffort', opt.id)}>{opt.text}</button>
                ))}
              </div>
            </div>
          )}

          {isOllama && (
            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('思考模式 (Think)', 'Thinking Mode')}</span>
                <small>{t('適用支援思考鏈的 Ollama 模型', 'For Ollama reasoning models')}</small>
              </div>
              <div className="gcc-tri-toggle" role="radiogroup" aria-label={t('思考模式', 'Thinking Mode')}>
                {([
                  { id: '', text: t('預設', 'Auto') },
                  { id: 'on', text: t('開啟', 'On') },
                  { id: 'off', text: t('關閉', 'Off') },
                ] as const).map(opt => (
                  <button key={opt.id || 'auto'} type="button" role="radio" aria-checked={sampling.think === opt.id} className={`gcc-tri-btn${sampling.think === opt.id ? ' is-active' : ''}`} disabled={busy} onClick={() => updateSampling('think', opt.id)}>{opt.text}</button>
                ))}
              </div>
            </div>
          )}
          {isOllama && (
            <label className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('MTP 草稿 token 數', 'MTP Draft Tokens')}</span>
                <small>{t('需要相容的 Ollama 和模型。留空用模型預設，0 關閉。', 'Requires compatible Ollama and model. Blank uses model defaults, 0 disables.')}</small>
              </div>
              <input type="number" min={0} max={32} step={1} placeholder="1" value={sampling.draftNumPredict} onChange={e => updateSampling('draftNumPredict', e.target.value)} disabled={busy} />
            </label>
          )}
        </div>

        <details className="gcc-disclosure gcc-param-more">
          <summary>
            {t('進階取樣與上下文參數（Top K · Min P · Penalty · Seed · Stop）', 'Advanced Sampling & Context (Top K · Min P · Penalty · Seed · Stop)')}
            {advancedSamplingCount > 0 && <b className="gcc-param-badge">{advancedSamplingCount}</b>}
          </summary>
          <div className="gcc-param-grid" style={{ paddingBlockStart: 8 }}>
            <ClearableParam label="Top K" value={sampling.topK} clearLabel="Clear Top K" onChange={v => updateSampling('topK', v)} range={[0, 200, 1, 40]} input={[0, 500, 1]} busy={busy} />

            <ClearableParam label="Min P" value={sampling.minP} clearLabel="Clear Min P" onChange={v => updateSampling('minP', v)} range={[0, 1, 0.01, 0.05]} input={[0, 1, 0.01]} busy={busy} />

            <ClearableParam label={t('重複懲罰 (Repeat Penalty)', 'Repeat Penalty')} value={sampling.repeatPenalty} clearLabel="Clear Repeat Penalty" onChange={v => updateSampling('repeatPenalty', v)} range={[0.5, 2, 0.05, 1.1]} input={[0.5, 2.5, 0.05]} busy={busy} />

            <ClearableParam label={t('存在懲罰 (Presence Penalty)', 'Presence Penalty')} value={sampling.presencePenalty} clearLabel="Clear Presence Penalty" onChange={v => updateSampling('presencePenalty', v)} range={[-2, 2, 0.05, 0]} input={[-2, 2, 0.05]} busy={busy} />

            <ClearableParam label={t('頻率懲罰 (Frequency Penalty)', 'Frequency Penalty')} value={sampling.frequencyPenalty} clearLabel="Clear Frequency Penalty" onChange={v => updateSampling('frequencyPenalty', v)} range={[-2, 2, 0.05, 0]} input={[-2, 2, 0.05]} busy={busy} />

            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('隨機種子 (Seed)', 'Seed')}</span>
                <small>{t('固定結果可重現', 'Reproducible output')}</small>
              </div>
              <div className="gcc-seed-row">
                <input type="number" min={0} max={2147483647} placeholder={t('隨機', 'Random')} value={sampling.seed} onChange={e => updateSampling('seed', e.target.value)} disabled={busy} />
                <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" title={t('產生隨機種子', 'Generate random seed')} onClick={() => updateSampling('seed', String(Math.floor(Math.random() * 1000000)))} disabled={busy}><Shuffle size={14} /></button>
              </div>
            </div>

            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('上下文長度 (Context Length)', 'Context Length')}</span>
                <small>{isLmStudio ? t('直載生效；App 請用上方「載入參數」', 'Direct llama; use Load Config for App') : t('單次請求套用', 'Per-request')}</small>
              </div>
              <input type="number" min={256} max={262144} step={256} placeholder={t('模型預設', 'Default')} value={sampling.numCtx} onChange={e => updateSampling('numCtx', e.target.value)} disabled={busy} />
              <div className="gcc-chip-row">
                {CTX_PRESETS.map(v => (
                  <button key={v} type="button" className={`gcc-param-chip${Number(sampling.numCtx) === v ? ' is-active' : ''}`} onClick={() => updateSampling('numCtx', String(v))} disabled={busy}>{v / 1024}K</button>
                ))}
              </div>
            </div>

            <div className="gcc-param-control">
              <div className="gcc-param-head">
                <span>{t('停止詞 (Stop Sequences)', 'Stop Sequences')}</span>
                <small>{t('以逗號分隔', 'Comma-separated')}</small>
              </div>
              <input type="text" placeholder={t('例如：###, END', 'e.g. ###, END')} value={sampling.stop} onChange={e => updateSampling('stop', e.target.value)} disabled={busy} />
            </div>
          </div>
        </details>
      </section>
    </>
  );
}
