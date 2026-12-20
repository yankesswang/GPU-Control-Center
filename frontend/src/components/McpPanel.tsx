import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  CaretDown,
  Check,
  CircleNotch,
  Copy,
  Globe,
  Key,
  LockSimple,
  LockSimpleOpen,
  PlugsConnected,
  Plus,
  Prohibit,
  ShieldCheck,
  Terminal,
  Trash,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import {
  api,
  isSafeHttpUrl,
  type AllowedApi,
  type McpCreatedToken,
  type McpInfo,
  type McpRole,
  type McpToken,
} from '../api';
import { useI18n } from '../i18n';
import { Skeleton } from './ui';

type Purpose = 'chat' | 'api' | 'mcp';
type ApiPreset = 'openai-python' | 'openai-node' | 'rest-text' | 'rest-image' | 'rest-stream';
type ClientPreset = 'claude-code' | 'codex' | 'cursor' | 'claude-desktop' | 'python' | 'curl';
type ScopePreset = 'both' | 'api' | 'mcp';

function CopySnippetButton({ text, label }: { text: string; label?: string }) {
  const { t } = useI18n();
  const [feedback, setFeedback] = useState<'copied' | 'failed' | null>(null);
  useEffect(() => setFeedback(null), [text]);
  useEffect(() => {
    if (!feedback) return;
    const id = setTimeout(() => setFeedback(null), 3000);
    return () => clearTimeout(id);
  }, [feedback]);
  return (
    <button
      type="button"
      className="gcc-button gcc-button--quiet gcc-btn-sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setFeedback('copied');
        } catch {
          setFeedback('failed');
        }
      }}
    >
      {feedback === 'copied' ? <Check size={14} /> : <Copy size={14} />}
      <span aria-live="polite">{feedback === 'failed' ? t('請手動複製', 'Copy manually') : feedback === 'copied' ? t('已複製', 'Copied') : (label || t('複製', 'Copy'))}</span>
    </button>
  );
}

function roleLabel(role: McpRole, t: (zh: string, en: string) => string): string {
  if (role === 'read') return t('唯讀監控 (read)', 'Read-Only (read)');
  if (role === 'admin') return t('完整管理 (admin)', 'Full Control (admin)');
  return t('推論執行 (infer)', 'Inference (infer)');
}

function scopeBadges(allowed?: AllowedApi[]): AllowedApi[] {
  if (!allowed || allowed.length === 0) return ['api', 'mcp'];
  const list: AllowedApi[] = [];
  if (allowed.includes('api')) list.push('api');
  if (allowed.includes('mcp')) list.push('mcp');
  return list.length > 0 ? list : ['api', 'mcp'];
}

function IntegrationExample({ text, title, label }: { text: string; title: string; label: string }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  const lines = text.trimEnd().split('\n');
  const previewLines = 10;
  return (
    <div className="gcc-mcp-snippet-wrap">
      <div className="gcc-mcp-snippet-bar">
        <span>{title}</span>
        <CopySnippetButton text={text} label={label} />
      </div>
      <pre className="gcc-mcp-code"><code>{expanded ? text : lines.slice(0, previewLines).join('\n')}</code></pre>
      {lines.length > previewLines && (
        <button type="button" className="gcc-button gcc-button--quiet gcc-example-toggle"
          aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
          {expanded ? t('收合範例', 'Collapse example') : t('展開完整範例', 'Show full example')}
          <CaretDown size={15} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

export function McpPanel() {
  const { isZh, t, formatTime, translateApiText } = useI18n();
  const [info, setInfo] = useState<McpInfo | null>(null);
  const [tokens, setTokens] = useState<McpToken[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const [creating, setCreating] = useState(false);
  const [freshToken, setFreshToken] = useState<McpCreatedToken | null>(null);

  const [purpose, setPurpose] = useState<Purpose | null>(null);
  const [apiPreset, setApiPreset] = useState<ApiPreset>('openai-python');
  const [apiBaseUrl, setApiBaseUrl] = useState(() => (typeof window !== 'undefined' ? window.location.origin : 'http://localhost:5180'));
  const apiBaseEdited = useRef(false);

  const [preset, setPreset] = useState<ClientPreset>('claude-code');
  const [roleFilter, setRoleFilter] = useState<'all' | McpRole>('all');
  const [apiRoleFilter, setApiRoleFilter] = useState<'all' | McpRole>('all');
  const [endpointUrl, setEndpointUrl] = useState('');
  const endpointEdited = useRef(false);

  const load = useCallback(async () => {
    try {
      const [mcpInfo, tokenList] = await Promise.all([
        api<McpInfo>('/mcp/info'),
        api<McpToken[]>('/mcp/tokens'),
      ]);
      setInfo(mcpInfo);
      setTokens(tokenList);
      setError('');
      if (!endpointEdited.current && typeof window !== 'undefined') {
        const host = window.location.hostname || 'localhost';
        setEndpointUrl(`http://${host}:${mcpInfo.default_port}${mcpInfo.path}`);
      }
      if (!apiBaseEdited.current && typeof window !== 'undefined') {
        setApiBaseUrl(window.location.origin);
      }
    } catch (e) {
      setError(e instanceof Error ? translateApiText(e.message) : t('無法載入 API 與 MCP 設定', 'Failed to load API & MCP settings'));
    } finally {
      setLoading(false);
    }
  }, [t, translateApiText]);

  useEffect(() => {
    void load();
    const id = setInterval(() => void load(), 10000);
    return () => clearInterval(id);
  }, [load]);

  const host = typeof window !== 'undefined' ? (window.location.hostname || 'localhost') : 'localhost';
  const originUrl = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:5180';

  const directApiBase = `http://${host}:8088`;
  const cleanApiBase = (apiBaseUrl || originUrl).trim().replace(/\/+$/, '');
  const openaiPath = info?.api_base_paths?.openai || '/v1';
  const restPath = info?.api_base_paths?.rest || '/api/v1';

  const directUrl = useMemo(() => {
    const port = info?.default_port ?? 8090;
    return `http://${host}:${port}/mcp`;
  }, [info, host]);

  const proxyUrl = useMemo(() => {
    return `${originUrl}/mcp`;
  }, [originUrl]);

  const snippetToken = (info?.auth_enabled || freshToken) ? 'YOUR_TOKEN' : '';
  const apiSnippetToken = snippetToken;
  const sdkKeyValue = apiSnippetToken || 'gcc-local-dev';
  const cleanUrl = (endpointUrl || directUrl).trim();

  const apiSnippet = useMemo(() => {
    const authCurlFlag = apiSnippetToken ? ` \\\n  -H "Authorization: Bearer ${apiSnippetToken}"` : '';
    switch (apiPreset) {
      case 'openai-python':
        return (
          `from openai import OpenAI\n\n` +
          `client = OpenAI(\n` +
          `    base_url="${cleanApiBase}${openaiPath}",\n` +
          `    api_key="${sdkKeyValue}",\n` +
          `)\n\n` +
          `${isZh ? '# 1. 文字對話（即時 SLA；改 stream=True 即啟用串流）' : '# 1. Text chat (realtime SLA; set stream=True for SSE streaming)'}\n` +
          `chat = client.chat.completions.create(\n` +
          `    model="auto",\n` +
          `    messages=[\n` +
          `        {"role": "system", "content": "${isZh ? '你是精簡實用的 AI 技術助手，請以繁體中文回覆。' : 'You are a concise, helpful engineering assistant.'}"},\n` +
          `        {"role": "user", "content": "${isZh ? '幫我寫一段 80 字的新產品發表開場白。' : 'Write a concise 3-sentence launch summary for our v2 release.'}"},\n` +
          `    ],\n` +
          `    # stream=True,\n` +
          `    extra_headers={"X-GCC-SLA": "realtime"},\n` +
          `)\n` +
          `print(chat.choices[0].message.content)\n\n` +
          `${isZh ? '# 2. ComfyUI 生圖（走同一個中央排程佇列）' : '# 2. ComfyUI image generation (routed through the same central queue)'}\n` +
          `img = client.images.generate(\n` +
          `    model="comfyui:auto",\n` +
          `    prompt="studio product photo of a minimalist mechanical keyboard on dark slate, editorial lighting, 8k",\n` +
          `    size="1024x1024",\n` +
          `    response_format="url",\n` +
          `)\n` +
          `print(img.data[0].url)`
        );
      case 'openai-node':
        return (
          `import OpenAI from "openai";\n\n` +
          `const client = new OpenAI({\n` +
          `  baseURL: "${cleanApiBase}${openaiPath}",\n` +
          `  apiKey: "${sdkKeyValue}",\n` +
          `});\n\n` +
          `${isZh ? '// 1. 文字對話（改 stream: true 即啟用 SSE 串流）' : '// 1. Text chat (set stream: true for SSE streaming)'}\n` +
          `const chat = await client.chat.completions.create(\n` +
          `  {\n` +
          `    model: "auto",\n` +
          `    messages: [\n` +
          `      { role: "system", content: "${isZh ? '你是親切專業的客服與內容助手。' : 'You are a friendly support and content assistant.'}" },\n` +
          `      { role: "user", content: "${isZh ? '寫三句給新使用者的引導互動問句。' : 'Write three welcoming onboarding questions for new users.'}" },\n` +
          `    ],\n` +
          `    // stream: true,\n` +
          `  },\n` +
          `  { headers: { "X-GCC-SLA": "realtime" } },\n` +
          `);\n` +
          `console.log(chat.choices[0].message.content);\n\n` +
          `${isZh ? '// 2. ComfyUI 生圖' : '// 2. ComfyUI image generation'}\n` +
          `const img = await client.images.generate({\n` +
          `  model: "comfyui:auto",\n` +
          `  prompt: "minimalist architectural workspace in sunlit loft, cinematic depth of field",\n` +
          `  size: "1024x1024",\n` +
          `  response_format: "url",\n` +
          `});\n` +
          `console.log(img.data?.[0]?.url);`
        );
      case 'rest-text':
        return (
          `curl -sS -X POST "${cleanApiBase}${restPath}/text/generate"${authCurlFlag} \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -d '{\n` +
          `    "model": "auto",\n` +
          `    "messages": [\n` +
          `      {"role": "system", "content": "${isZh ? '你是產品內容與客服助手。' : 'You are a helpful product & support assistant.'}"},\n` +
          `      {"role": "user", "content": "${isZh ? '為今天的版本更新公告產生 3 個精簡標題。' : 'Generate 3 concise headlines for the latest release notes.'}"}\n` +
          `    ],\n` +
          `    "sla_class": "realtime",\n` +
          `    "max_tokens": 512,\n` +
          `    "wait": true\n` +
          `  }'`
        );
      case 'rest-image':
        return (
          `${isZh ? '# 模式 A：快速文生圖（自動挑選 ComfyUI 模型）' : '# Mode A: Quick text-to-image (auto-selects an available ComfyUI model)'}\n` +
          `curl -sS -X POST "${cleanApiBase}${restPath}/images/generate"${authCurlFlag} \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -d '{\n` +
          `    "model": "comfyui:auto",\n` +
          `    "prompt": "editorial still life of espresso cup and notebook on warm oak desk, soft bokeh",\n` +
          `    "negative_prompt": "blurry, watermark, lowres",\n` +
          `    "width": 1024, "height": 1024,\n` +
          `    "wait": true\n` +
          `  }'\n\n` +
          `${isZh ? '# 模式 B：自訂 ComfyUI API Workflow + 節點覆寫 + Webhook 非同步通知' : '# Mode B: Custom ComfyUI API workflow + node overrides + async webhook'}\n` +
          `curl -sS -X POST "${cleanApiBase}${restPath}/images/generate"${authCurlFlag} \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -d '{\n` +
          `    "model": "comfyui:auto",\n` +
          `    "workflow": { "6": { "class_type": "CLIPTextEncode", "inputs": { "text": "" } } },\n` +
          `    "overrides": { "6.inputs.text": "futuristic data center visualization, emerald neon lighting" },\n` +
          `    "webhook_url": "https://your-app.example/hooks/gcc",\n` +
          `    "wait": false\n` +
          `  }'`
        );
      case 'rest-stream':
        return (
          `${isZh ? '# 1. 非同步提交任務（帶 Idempotency-Key 防止重試重複入列）' : '# 1. Submit async job (with Idempotency-Key to safely deduplicate retries)'}\n` +
          `JOB_ID=$(curl -sS -X POST "${cleanApiBase}${restPath}/jobs"${authCurlFlag} \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -H "Idempotency-Key: content-job-20261128-001" \\\n` +
          `  -d '{\n` +
          `    "model": "comfyui:auto",\n` +
          `    "task_type": "image_generate",\n` +
          `    "prompt": "isometric 3d illustration of a GPU cluster rack, clean studio lighting",\n` +
          `    "width": 1024, "height": 1024,\n` +
          `    "sla_class": "interactive"\n` +
          `  }' | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")\n\n` +
          `${isZh ? '# 2. 訂閱 SSE 即時進度與終止事件' : '# 2. Subscribe to real-time SSE progress and completion events'}\n` +
          `curl -N "${cleanApiBase}${restPath}/jobs/\${JOB_ID}/stream"${authCurlFlag}`
        );
    }
  }, [apiPreset, cleanApiBase, openaiPath, restPath, sdkKeyValue, apiSnippetToken, isZh]);

  const apiSnippetLabel = useMemo(() => {
    switch (apiPreset) {
      case 'openai-python': return `OpenAI Python SDK　${openaiPath}`;
      case 'openai-node': return `OpenAI Node.js / TS　${openaiPath}`;
      case 'rest-text': return `REST　POST ${restPath}/text/generate`;
      case 'rest-image': return `REST　POST ${restPath}/images/generate`;
      case 'rest-stream': return `REST Async + SSE　${restPath}/jobs/{id}/stream`;
    }
  }, [apiPreset, openaiPath, restPath]);

  const snippet = useMemo(() => {
    const authHeader = snippetToken ? `Authorization: Bearer ${snippetToken}` : '';
    switch (preset) {
      case 'claude-code':
        return snippetToken
          ? `claude mcp add --transport http gpu-control-center \\\n  ${cleanUrl} \\\n  --header "${authHeader}"`
          : `claude mcp add --transport http gpu-control-center ${cleanUrl}`;
      case 'codex':
        return snippetToken
          ? `export GPU_MCP_TOKEN="${snippetToken}"\ncodex mcp add gpu-control-center \\\n  --url ${cleanUrl} \\\n  --bearer-token-env-var GPU_MCP_TOKEN`
          : `codex mcp add gpu-control-center --url ${cleanUrl}`;
      case 'cursor': {
        const serverObj: Record<string, unknown> = { url: cleanUrl };
        if (snippetToken) {
          serverObj.headers = { Authorization: `Bearer ${snippetToken}` };
        }
        return JSON.stringify({ mcpServers: { 'gpu-control-center': serverObj } }, null, 2);
      }
      case 'claude-desktop': {
        const envObj: Record<string, string> = { GPU_CONTROL_CENTER_MCP_URL: cleanUrl };
        if (snippetToken) envObj.GPU_CONTROL_CENTER_MCP_TOKEN = snippetToken;
        return JSON.stringify(
          {
            mcpServers: {
              'gpu-control-center': {
                command: 'uvx',
                args: [
                  '--from',
                  'git+https://github.com/yankesswang/GPU-Control-Center.git#subdirectory=mcp-package',
                  'gpu-control-center-mcp',
                ],
                env: envObj,
              },
            },
          },
          null,
          2,
        );
      }
      case 'python': {
        const headerLine = snippetToken
          ? `    headers = {"Authorization": "Bearer ${snippetToken}"}\n`
          : '    headers = None\n';
        return (
          `import asyncio\nfrom mcp import ClientSession\nfrom mcp.client.streamable_http import streamablehttp_client\n\n` +
          `async def main():\n` +
          `    url = "${cleanUrl}"\n` +
          headerLine +
          `    async with streamablehttp_client(url, headers=headers) as (read, write, _):\n` +
          `        async with ClientSession(read, write) as session:\n` +
          `            await session.initialize()\n` +
          `            res = await session.call_tool("run_inference", {\n` +
          `                "prompt": "用三點說明集中式 GPU 排程的優勢。",\n` +
          `                "max_tokens": 256,\n` +
          `            })\n` +
          `            print(res.structuredContent["text"])\n\n` +
          `asyncio.run(main())`
        );
      }
      case 'curl': {
        const authFlag = snippetToken ? ` \\\n  -H "Authorization: Bearer ${snippetToken}"` : '';
        return (
          `curl -sS -X POST "${cleanUrl}"${authFlag} \\\n` +
          `  -H "Content-Type: application/json" \\\n` +
          `  -H "Accept: application/json, text/event-stream" \\\n` +
          `  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'`
        );
      }
    }
  }, [preset, cleanUrl, snippetToken]);

  async function revokeToken(tok: McpToken) {
    setBusy(true);
    setError('');
    try {
      await api(`/mcp/tokens/${encodeURIComponent(tok.id)}/revoke`, 'POST');
      if (freshToken?.id === tok.id) setFreshToken(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? translateApiText(e.message) : t('撤銷失敗', 'Failed to revoke token'));
    } finally {
      setBusy(false);
    }
  }

  async function deleteToken(tok: McpToken) {
    setBusy(true);
    setError('');
    try {
      await api(`/mcp/tokens/${encodeURIComponent(tok.id)}`, 'DELETE');
      if (freshToken?.id === tok.id) setFreshToken(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? translateApiText(e.message) : t('刪除失敗', 'Failed to delete token'));
    } finally {
      setBusy(false);
    }
  }

  const instructions = purpose === 'chat'
    ? t('在聊天軟體選「OpenAI 相容」，貼上這些資料。', 'Choose OpenAI-compatible and paste these settings.')
    : purpose === 'api'
      ? apiPreset.startsWith('openai')
        ? t('安裝 openai 套件後執行。第二段會生圖。', 'Install openai and run. Part two generates an image.')
        : t('在終端機執行，會提交任務。', 'Run in a terminal to submit a job.')
      : preset === 'cursor' || preset === 'claude-desktop'
        ? t('加入 mcpServers，然後重啟助理。', 'Add to mcpServers and restart your assistant.')
        : preset === 'python'
          ? t('安裝 mcp 套件後執行推論。', 'Install mcp and run the inference example.')
          : preset === 'curl'
            ? t('在終端機執行，查看工具清單。', 'Run in a terminal to list tools.')
            : t('在終端機執行，再重新開啟助理。', 'Run in a terminal and reopen your assistant.');

  if (loading && !info) return <Skeleton rows={5} />;

  const apiEndpoints = info?.api_endpoints || [];
  const filteredApiEndpoints = apiEndpoints.filter(ep => apiRoleFilter === 'all' || ep.role === apiRoleFilter);
  const filteredTools = (info?.tools || []).filter(tool => roleFilter === 'all' || tool.role === roleFilter);

  return (
    <section className="gcc-mcp-workspace" aria-label={t('API 與 MCP 外部接入中心', 'External API & MCP Hub')}>
      {error && (
        <div className="gcc-alert" role="alert">
          <WarningCircle size={20} />
          <p>{error}</p>
          <button className="gcc-icon-button" aria-label={t('關閉錯誤', 'Dismiss')} onClick={() => setError('')}>
            <X size={18} />
          </button>
        </div>
      )}

      {freshToken && (
        <div className="gcc-mcp-fresh-banner" role="status">
          <div className="gcc-mcp-fresh-head">
            <div>
              <strong><ShieldCheck size={18} /> {t('新 API Token 已發行（僅顯示這一次）', 'New API Token Issued (Shown Once)')}</strong>
              <p>
                {t(
                  `已為「${freshToken.name}」發行 ${roleLabel(freshToken.role, t)} 權限 Token（協定：${scopeBadges(freshToken.allowed_apis).map(s => s.toUpperCase()).join(' + ')}），來源標記為 ${freshToken.source_tag}。下方所有接入範例已自動帶入此金鑰。`,
                  `Issued ${roleLabel(freshToken.role, t)} token for "${freshToken.name}" (scope: ${scopeBadges(freshToken.allowed_apis).map(s => s.toUpperCase()).join(' + ')}, source: ${freshToken.source_tag}). All snippets below are pre-filled with this key.`,
                )}
              </p>
            </div>
            <button
              type="button"
              className="gcc-icon-button"
              aria-label={t('關閉一次性金鑰提示', 'Dismiss token banner')}
              onClick={() => setFreshToken(null)}
            >
              <X size={18} />
            </button>
          </div>
          <div className="gcc-mcp-token-box">
            <code>{freshToken.token}</code>
            <CopySnippetButton text={freshToken.token} label={t('複製 Token', 'Copy Token')} />
          </div>
        </div>
      )}

      <div className="gcc-purpose">
        <h2>{t('你想連接什麼？', 'What do you want to connect?')}</h2>
        <div className="gcc-purpose-options" role="group" aria-label={t('選擇用途', 'Choose a use case')}>
          {([
            ['chat', Globe, t('聊天軟體', 'Chat app'), t('OpenAI 相容', 'OpenAI-compatible')],
            ['mcp', PlugsConnected, t('AI 助理', 'AI assistant'), 'Claude Code / Codex'],
            ['api', Terminal, t('寫程式', 'Write code'), 'Python / Node.js / cURL'],
          ] as const).map(([id, Icon, name, example]) => (
            <button key={id} type="button" aria-pressed={purpose === id}
              onClick={() => setPurpose(purpose === id ? null : id)}>
              <Icon size={22} /><strong>{name}</strong><span>{example}</span>
            </button>
          ))}
        </div>
      </div>
      {purpose && <article key={purpose} className="gcc-panel gcc-mcp-card gcc-access-setup">
        <div className="gcc-access-config">
          {purpose !== 'mcp' ? (
            <>
              <div className="gcc-mcp-endpoint-row">
                  {purpose === 'api' && (
                  <label className="gcc-field">
                    <span>{t('程式範例', 'App or programming language')}</span>
                    <select value={apiPreset} onChange={e => setApiPreset(e.target.value as ApiPreset)}>
                      <option value="openai-python">{t('OpenAI Python SDK（文＋圖）', 'OpenAI Python SDK (Text + Image)')}</option>
                      <option value="openai-node">{t('OpenAI Node.js / TS SDK（文＋圖）', 'OpenAI Node.js / TS SDK (Text + Image)')}</option>
                      <option value="rest-text">{t('REST API cURL — 文字 / 多輪 / 視覺', 'REST API cURL — Text / Multi-turn / Vision')}</option>
                      <option value="rest-image">{t('REST API cURL — 生圖 / ComfyUI Workflow', 'REST API cURL — Image / ComfyUI Workflow')}</option>
                      <option value="rest-stream">{t('REST API — 非同步 + SSE 進度串流', 'REST API — Async + SSE Progress Stream')}</option>
                    </select>
                  </label>
                  )}
                <details className="gcc-address-options">
                  <summary>{t('變更伺服器網址', 'Change server address')}</summary>
                  <label className="gcc-field">
                    <span>{t('API 基礎網址', 'API Base URL')}</span>
                    <input
                      value={apiBaseUrl}
                      onChange={e => {
                        apiBaseEdited.current = true;
                        setApiBaseUrl(e.target.value);
                      }}
                      placeholder="http://192.168.1.10:5180"
                    />
                  </label>
                <div className="gcc-mcp-url-pills">
                  <button
                    type="button"
                    aria-pressed={cleanApiBase === originUrl}
                    className={`gcc-button gcc-button--quiet gcc-btn-sm${cleanApiBase === originUrl ? ' is-selected' : ''}`}
                    onClick={() => {
                      apiBaseEdited.current = true;
                      setApiBaseUrl(originUrl);
                    }}
                  >
                    {t('同源代理', 'Same origin')}
                  </button>
                  <button
                    type="button"
                    aria-pressed={cleanApiBase === directApiBase}
                    className={`gcc-button gcc-button--quiet gcc-btn-sm${cleanApiBase === directApiBase ? ' is-selected' : ''}`}
                    onClick={() => {
                      apiBaseEdited.current = true;
                      setApiBaseUrl(directApiBase);
                    }}
                  >
                    {t('直連 API', 'Direct API')}
                  </button>
                  <a
                    className="gcc-button gcc-button--quiet gcc-btn-sm"
                    href={isSafeHttpUrl(cleanApiBase) ? `${cleanApiBase}/docs` : '/docs'}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <BookOpen size={14} /> {t('API 文件', 'API docs')}
                  </a>
                </div>
                </details>
              </div>

            </>
          ) : (
            <>
              <div className="gcc-mcp-endpoint-row">
                  <label className="gcc-field">
                    <span>{t('選擇工具', 'Assistant or test tool')}</span>
                    <select value={preset} onChange={e => setPreset(e.target.value as ClientPreset)}>
                      <option value="claude-code">Claude Code</option>
                      <option value="codex">Codex CLI</option>
                      <option value="cursor">Cursor / Windsurf</option>
                      <option value="claude-desktop">Claude Desktop (uvx)</option>
                      <option value="python">Python SDK</option>
                      <option value="curl">cURL</option>
                    </select>
                  </label>
                <details className="gcc-address-options">
                  <summary>{t('變更伺服器網址', 'Change server address')}</summary>
                  <label className="gcc-field">
                    <span>{t('MCP 端點位址', 'MCP Endpoint URL')}</span>
                    <input
                      value={endpointUrl}
                      onChange={e => {
                        endpointEdited.current = true;
                        setEndpointUrl(e.target.value);
                      }}
                      placeholder="http://192.168.1.10:8090/mcp"
                    />
                  </label>
                <div className="gcc-mcp-url-pills">
                  <button
                    type="button"
                    aria-pressed={cleanUrl === directUrl}
                    className={`gcc-button gcc-button--quiet gcc-btn-sm${cleanUrl === directUrl ? ' is-selected' : ''}`}
                    onClick={() => {
                      endpointEdited.current = true;
                      setEndpointUrl(directUrl);
                    }}
                  >
                    {t('直連 MCP 埠', 'Direct MCP Port')}
                  </button>
                  <button
                    type="button"
                    aria-pressed={cleanUrl === proxyUrl}
                    className={`gcc-button gcc-button--quiet gcc-btn-sm${cleanUrl === proxyUrl ? ' is-selected' : ''}`}
                    onClick={() => {
                      endpointEdited.current = true;
                      setEndpointUrl(proxyUrl);
                    }}
                  >
                    {t('同源 /mcp 代理', 'Same-Origin /mcp Proxy')}
                  </button>
                </div>
                </details>
              </div>

            </>
          )}
          <p className="gcc-setup-guide">{instructions}</p>
          {info && (info.auth_enabled || freshToken) && (
            <p className="gcc-setup-guide">{purpose === 'chat'
              ? t('請填入有 API 權限的 Token。', 'Use a token with API access.')
              : t('用金鑰取代 YOUR_TOKEN。', 'Replace YOUR_TOKEN with a token for this protocol.')}
              {' '}<a href="#access-tokens" onClick={() => document.getElementById('access-tokens')?.setAttribute('open', '')}>{t('管理金鑰', 'Manage tokens')}</a>
            </p>
          )}
        </div>
        {purpose === 'chat' ? (
          <div className="gcc-app-settings">
            <h3>{t('連線資料', 'Paste into your chat app')}</h3>
            {[
              ['Base URL', cleanApiBase + openaiPath],
              ['Model', 'auto'],
              ['API Key', !info || info.auth_enabled || freshToken ? '' : 'gcc-local-dev'],
            ].map(([name, value]) => (
              <div key={name}>
                <span>{name}</span>
                {value ? <><code>{value}</code><CopySnippetButton text={value} label={t('複製', 'Copy')} /></>
                  : <span>{info ? t('填入你的 API Token', 'Use your API token') : t('無法確認驗證狀態', 'Authentication status unknown')}</span>}
              </div>
            ))}
            {info && !info.auth_enabled && !freshToken && <p>{t('API Key 必填時才複製。', 'Authentication is off. Use the placeholder only if your app requires a key.')}</p>}
          </div>
        ) : (
        <IntegrationExample
          key={purpose === 'api' ? apiPreset : preset}
          text={purpose === 'api' ? apiSnippet : snippet}
          title={purpose === 'api' ? apiSnippetLabel : preset === 'claude-desktop' ? 'stdio bridge (uvx)' : 'Streamable HTTP'}
          label={purpose === 'api' ? t('複製程式碼', 'Copy code') : t('複製設定', 'Copy config')}
        />
        )}
      </article>}

      <details className="gcc-accordion" id="access-tokens">
        <summary><span className="gcc-accordion-title"><Key size={16}/>{t('管理金鑰', 'Manage tokens')}</span><CaretDown size={15} className="gcc-accordion-chevron" /></summary>
        <article className="gcc-panel gcc-mcp-card">
          <header className="gcc-panel-head">
            <h2><Key size={18} /> {t('連線金鑰（Token）', 'Access tokens')}</h2>
            <button type="button" className="gcc-button gcc-button--primary gcc-btn-sm" onClick={() => setCreating(true)}>
              <Plus size={15} /> {t('建立金鑰', 'Create token')}
            </button>
          </header>

      {info && (
        <div className="gcc-access-status">
          <strong>
            {info.auth_enabled ? <LockSimple size={17} /> : <LockSimpleOpen size={17} />}
            {info.auth_enabled ? t('已啟用 Token 驗證', 'Token authentication enabled') : t('未啟用 Token 驗證', 'Token authentication off')}
          </strong>
          <span>{t('有效 Token', 'Active tokens')} <b>{info.active_tokens} / {info.total_tokens}</b></span>
          <span>{t('已驗證請求', 'Authenticated calls')} <b>{info.total_requests.toLocaleString()}</b></span>
        </div>
      )}

          {tokens.length === 0 ? (
            <p className="gcc-mcp-hint">{t('金鑰用來限制哪些軟體可以使用主機。建立第一組後，已連線的軟體也需要提供金鑰。', 'No tokens yet. Issuing the first token requires clients to authenticate with Bearer or X-API-Key.')}</p>
          ) : (
            <div className="gcc-bill-table-wrap">
              <table className="gcc-bill-table">
                <thead>
                  <tr>
                    <th>{t('名稱 / 來源', 'Client / Source')}</th>
                    <th>{t('權限 / 協定', 'Role / Scope')}</th>
                    <th>{t('金鑰前綴', 'Prefix')}</th>
                    <th>{t('使用紀錄', 'Usage')}</th>
                    <th>{t('狀態', 'Status')}</th>
                    <th className="gcc-bill-actions">{t('操作', 'Actions')}</th>
                  </tr>
                </thead>
                <tbody>
                  {tokens.map(tok => {
                    const scopes = scopeBadges(tok.allowed_apis);
                    return (
                      <tr key={tok.id} className={tok.active ? '' : 'is-revoked'}>
                        <td>
                          <strong>{tok.name}</strong>
                          <span className="gcc-mono-sub">{tok.source_tag}</span>
                          {tok.notes && <span className="gcc-bill-note">{tok.notes}</span>}
                        </td>
                        <td>
                          <span className={`gcc-mcp-role gcc-mcp-role--${tok.role}`}>{tok.role}</span>
                          <div className="gcc-scope-badges">
                            {scopes.map(s => (
                              <span key={s} className={`gcc-scope-pill gcc-scope-pill--${s}`}>
                                {s.toUpperCase()}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className="gcc-mono-cell">
                          <code>{tok.token_prefix}…</code>
                        </td>
                        <td className="gcc-mono-cell">
                          {tok.request_count} {t('次', 'calls')}
                          <small>{tok.last_used_at ? formatTime(tok.last_used_at) : t('尚未使用', 'Never used')}</small>
                        </td>
                        <td>
                          <span className={`gcc-mcp-state ${tok.active ? 'is-active' : 'is-revoked'}`}>
                            {tok.active ? t('啟用中', 'Active') : t('已撤銷', 'Revoked')}
                          </span>
                        </td>
                        <td className="gcc-bill-actions">
                          {tok.active && (
                            <button
                              type="button"
                              className="gcc-icon-button"
                              disabled={busy}
                              title={t('撤銷此 Token', 'Revoke token')}
                              aria-label={t(`撤銷 ${tok.name}`, `Revoke ${tok.name}`)}
                              onClick={() => void revokeToken(tok)}
                            >
                              <Prohibit size={16} />
                            </button>
                          )}
                          <button
                            type="button"
                            className="gcc-icon-button gcc-icon-danger"
                            disabled={busy}
                            title={t('永久刪除紀錄', 'Delete token record')}
                            aria-label={t(`刪除 ${tok.name}`, `Delete ${tok.name}`)}
                            onClick={() => void deleteToken(tok)}
                          >
                            <Trash size={16} />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </article>
      </details>

      {purpose === 'api' && info && apiEndpoints.length > 0 && (
        <details className="gcc-accordion">
          <summary>
            <span className="gcc-accordion-title"><Globe size={16} />{t('API 端點', 'API endpoints')}</span>
            <span className="gcc-accordion-meta">{apiEndpoints.length} {t('端點', 'endpoints')}　{openaiPath} &amp; {restPath}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
          </summary>
          <div className="gcc-accordion-body">
            <article className="gcc-panel gcc-mcp-card">
              <header className="gcc-panel-head">
                <h2><Globe size={18} /> {t('REST 與 OpenAI 相容端點', 'REST & OpenAI-Compatible Endpoints')}</h2>
                <div className="gcc-mcp-role-filter" role="group" aria-label={t('依角色篩選 API 端點', 'Filter API endpoints by role')}>
                  {(['all', 'read', 'infer', 'admin'] as const).map(r => (
                    <button
                      key={r}
                      type="button"
                      className={`gcc-range-btn${apiRoleFilter === r ? ' is-active' : ''}`}
                      onClick={() => setApiRoleFilter(r)}
                    >
                      {r === 'all' ? t('全部', 'All') : r}
                    </button>
                  ))}
                </div>
              </header>

              <div className="gcc-mcp-tool-grid">
                {filteredApiEndpoints.map(ep => {
                  const methodLower = ep.method.toLowerCase();
                  return (
                    <div className="gcc-mcp-tool-item" key={`${ep.method}:${ep.path}`}>
                      <div className="gcc-mcp-tool-top">
                        <span className="gcc-api-ep-path">
                          <span className={`gcc-http-method gcc-http-method--${methodLower === 'get' ? 'get' : 'post'}`}>
                            {ep.method}
                          </span>
                          <code>{ep.path}</code>
                        </span>
                        <span className={`gcc-mcp-role gcc-mcp-role--${ep.role}`}>{ep.role}</span>
                      </div>
                      <p>{isZh ? ep.summary_zh : ep.summary_en}</p>
                    </div>
                  );
                })}
              </div>
            </article>
          </div>
        </details>
      )}

      {purpose === 'mcp' && info && (
        <details className="gcc-accordion">
          <summary>
            <span className="gcc-accordion-title"><Terminal size={16} />{t('MCP 工具與資源目錄', 'MCP Tools & Resources')}</span>
            <span className="gcc-accordion-meta">{info.tools.length} {t('工具', 'tools')}　{info.resources.length} {t('資源', 'resources')}<CaretDown size={15} className="gcc-accordion-chevron" /></span>
          </summary>
          <div className="gcc-accordion-body">
            <article className="gcc-panel gcc-mcp-card">
              <header className="gcc-panel-head">
                <h2><Terminal size={18} /> {t('工具與資源目錄', 'Tools & Resources')}</h2>
                <div className="gcc-mcp-role-filter" role="group" aria-label={t('依角色篩選工具', 'Filter tools by role')}>
                  {(['all', 'read', 'infer', 'admin'] as const).map(r => (
                    <button
                      key={r}
                      type="button"
                      className={`gcc-range-btn${roleFilter === r ? ' is-active' : ''}`}
                      onClick={() => setRoleFilter(r)}
                    >
                      {r === 'all' ? t('全部', 'All') : r}
                    </button>
                  ))}
                </div>
              </header>

              <div className="gcc-mcp-tool-grid">
                {filteredTools.map(tool => (
                  <div className="gcc-mcp-tool-item" key={tool.name}>
                    <div className="gcc-mcp-tool-top">
                      <code>{tool.name}</code>
                      <span className={`gcc-mcp-role gcc-mcp-role--${tool.role}`}>{tool.role}</span>
                    </div>
                    <p>{isZh ? tool.summary_zh : tool.summary_en}</p>
                  </div>
                ))}
              </div>

              <div className="gcc-mcp-extras">
                <div>
                  <h3>{t('MCP Resources（唯讀資料端點）', 'MCP Resources (Read-Only URIs)')}</h3>
                  <ul>
                    {info.resources.map(res => (
                      <li key={res.uri}>
                        <code>{res.uri}</code>
                        <span>{isZh ? res.summary_zh : res.summary_en}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <h3>{t('MCP Prompts（內建引導範本）', 'MCP Prompts (Built-In Templates)')}</h3>
                  <ul>
                    {info.prompts.map(pr => (
                      <li key={pr.name}>
                        <code>{pr.name}</code>
                        <span>{isZh ? pr.summary_zh : pr.summary_en}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </article>
          </div>
        </details>
      )}

      {creating && (
        <IssueTokenDialog
          onClose={() => setCreating(false)}
          onCreated={async created => {
            setCreating(false);
            setFreshToken(created);
            const scopes = scopeBadges(created.allowed_apis);
            if (scopes.length === 1) {
              setPurpose(scopes[0] === 'api' && purpose === 'chat' ? 'chat' : scopes[0]);
            }
            await load();
          }}
        />
      )}
    </section>
  );
}

function IssueTokenDialog({
  onClose,
  onCreated,
}: {
  onClose: () => void;
  onCreated: (token: McpCreatedToken) => Promise<void>;
}) {
  const { t, translateApiText } = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState('');
  const [sourceTag, setSourceTag] = useState('');
  const [role, setRole] = useState<McpRole>('infer');
  const [scopePreset, setScopePreset] = useState<ScopePreset>('both');
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!name.trim()) return;
    setSubmitting(true);
    setError('');
    try {
      const allowed_apis: AllowedApi[] = scopePreset === 'both' ? ['mcp', 'api'] : [scopePreset];
      const created = await api<McpCreatedToken>('/mcp/tokens', 'POST', {
        name: name.trim(),
        source_tag: sourceTag.trim() || null,
        role,
        allowed_apis,
        notes: notes.trim() || null,
      });
      await onCreated(created);
    } catch (err) {
      setError(err instanceof Error ? translateApiText(err.message) : t('發行失敗', 'Failed to issue token'));
      setSubmitting(false);
    }
  }

  return (
    <dialog
      ref={ref}
      className="gcc-dialog gcc-create-dialog"
      aria-labelledby="issue-mcp-token-title"
      onCancel={e => {
        if (submitting) e.preventDefault();
        else onClose();
      }}
    >
      <form onSubmit={e => void submit(e)}>
        <div className="gcc-dialog-head">
          <span><Key size={18} /> {t('發行外部 API / MCP Token', 'Issue External API / MCP Token')}</span>
          <button type="button" className="gcc-icon-button" aria-label={t('關閉', 'Close')} onClick={onClose} disabled={submitting}>
            <X size={21} />
          </button>
        </div>
        <div className="gcc-create-body">
          <h2 id="issue-mcp-token-title">{t('建立外部系統 / Agent 憑證', 'Create External App / Agent Credential')}</h2>
          <p className="gcc-create-description">
            {t(
              '為外部應用服務（如 Content Pipeline、Support Bot）或 AI Agent 建立專屬金鑰。原始 Token 僅在建立完成當下顯示一次。',
              'Create a scoped credential for an external app (e.g. Content Pipeline, Support Bot) or AI Agent. The raw token is only displayed once.',
            )}
          </p>
          <label className="gcc-field">
            <span>{t('系統 / Agent 名稱', 'Application / Agent Name')} <small>{t('必填', 'Required')}</small></span>
            <input
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder={t('例如：My App、Content Pipeline、Research Agent、團隊 Cursor', 'e.g. My App, Content Pipeline, Research Agent, Team Cursor')}
              maxLength={100}
              required
              autoFocus
              disabled={submitting}
            />
          </label>
          <label className="gcc-field">
            <span>{t('允許協定範圍', 'Allowed Protocol Scope')}</span>
            <select value={scopePreset} onChange={e => setScopePreset(e.target.value as ScopePreset)} disabled={submitting}>
              <option value="both">{t('MCP + API（全協定，推薦）', 'MCP + API (All Protocols, Recommended)')}</option>
              <option value="api">{t('僅外部 API（應用程式與後端服務）', 'External API Only (Apps & Backends)')}</option>
              <option value="mcp">{t('僅 MCP（AI Agent）', 'MCP Only (AI Agents)')}</option>
            </select>
            <span className="gcc-field-help">
              {scopePreset === 'api'
                ? t('將發行 gcc_api_ 前綴金鑰，僅可呼叫 /v1 與 /api/v1 端點。', 'Issues a gcc_api_ key restricted to /v1 and /api/v1 endpoints.')
                : scopePreset === 'mcp'
                ? t('將發行 gcc_mcp_ 前綴金鑰，僅可連線 MCP 伺服器。', 'Issues a gcc_mcp_ key restricted to the MCP server.')
                : t('可同時用於 REST / OpenAI API 與 MCP Agent 連線。', 'Works across both REST / OpenAI APIs and MCP Agent connections.')}
            </span>
          </label>
          <div className="gcc-form-grid">
            <label className="gcc-field">
              <span>{t('任務來源標記（選填）', 'Job Source Tag (Optional)')}</span>
              <input
                value={sourceTag}
                onChange={e => setSourceTag(e.target.value)}
                placeholder={scopePreset === 'api' ? 'api:content-pipeline' : 'mcp:research-agent'}
                maxLength={80}
                disabled={submitting}
              />
              <span className="gcc-field-help">{t('留空將依名稱自動產生，並用於排程 Fair-Share 識別。', 'Auto-generated if blank; also used for scheduler fair-share attribution.')}</span>
            </label>
            <label className="gcc-field">
              <span>{t('權限角色', 'Permission Role')}</span>
              <select value={role} onChange={e => setRole(e.target.value as McpRole)} disabled={submitting}>
                <option value="read">{t('read — 僅查詢硬體、模型、任務與成品', 'read — Read-only telemetry, models, jobs & artifacts')}</option>
                <option value="infer">{t('infer — 文字與生圖推論、查詢、取消與重試（推薦）', 'infer — Text & image inference, queue, cancel & retry (Recommended)')}</option>
                <option value="admin">{t('admin — 含模型載入卸載、切換執行器與維護模式', 'admin — Includes model load/unload & host controls')}</option>
              </select>
            </label>
          </div>
          <label className="gcc-field">
            <span>{t('備註（選填）', 'Notes (Optional)')}</span>
            <input
              value={notes}
              onChange={e => setNotes(e.target.value)}
              placeholder={t('用途說明或負責團隊', 'Purpose or owning team')}
              maxLength={500}
              disabled={submitting}
            />
          </label>
          {error && (
            <div className="gcc-alert" role="alert">
              <WarningCircle size={19} />
              <p>{error}</p>
            </div>
          )}
        </div>
        <div className="gcc-create-actions">
          <span><ShieldCheck size={16} /> {t('僅儲存 SHA-256 雜湊值', 'Stored as SHA-256 hash only')}</span>
          <div>
            <button type="button" className="gcc-button" onClick={onClose} disabled={submitting}>{t('取消', 'Cancel')}</button>
            <button type="submit" className="gcc-button gcc-button--primary" disabled={submitting || !name.trim()}>
              {submitting ? <CircleNotch size={17} className="gcc-spin" /> : <Plus size={17} />}
              {submitting ? t('發行中', 'Issuing…') : t('建立金鑰', 'Create token')}
            </button>
          </div>
        </div>
      </form>
    </dialog>
  );
}
