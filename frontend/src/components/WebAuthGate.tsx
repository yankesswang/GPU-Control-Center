import React, { useRef, useState } from 'react';
import {
  CircleNotch,
  Cpu,
  Eye,
  EyeSlash,
  LockSimple,
  ShieldCheck,
  SignIn,
  WarningCircle,
} from '@phosphor-icons/react';
import { ApiError, loginWebAuth, type WebAuthStatus } from '../api';
import { useI18n } from '../i18n';

export function WebAuthGate({
  initialUsername = 'admin',
  onAuthenticated,
}: {
  initialUsername?: string;
  onAuthenticated: (status: WebAuthStatus) => void;
}) {
  const { locale, setLocale, t, translateApiText } = useI18n();
  const passwordRef = useRef<HTMLInputElement>(null);
  const [username, setUsername] = useState(initialUsername || 'admin');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  async function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const trimmedUser = username.trim();
    if (!trimmedUser || !password || submitting) return;
    setSubmitting(true);
    setError('');
    try {
      const status = await loginWebAuth(trimmedUser, password);
      if (status.authenticated || !status.enabled) {
        onAuthenticated(status);
        return;
      }
      setError(t('帳號或密碼錯誤，請重新輸入。', 'Invalid username or password. Please try again.'));
    } catch (err) {
      if (err instanceof ApiError && err.status === 429) {
        setError(t('登入嘗試次數過多，請稍後再試。', 'Too many sign-in attempts. Please wait a moment and try again.'));
      } else if (err instanceof ApiError && err.status === 401) {
        setError(t('帳號或密碼錯誤，請重新輸入。', 'Invalid username or password. Please try again.'));
      } else if (err instanceof Error) {
        setError(translateApiText(err.message));
      } else {
        setError(t('登入失敗，請檢查連線後再試。', 'Sign-in failed. Please check your connection and try again.'));
      }
      setPassword('');
      setTimeout(() => passwordRef.current?.focus(), 0);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      className="gcc"
      data-locale={locale}
      style={{
        minHeight: '100dvh',
        display: 'grid',
        gridTemplateRows: 'auto 1fr',
        background:
          'radial-gradient(ellipse 64% 46% at 50% 0%, color-mix(in oklch, var(--color-accent) 9%, transparent), transparent 72%), var(--color-paper)',
        padding: 'var(--space-md)',
      }}
    >
      <header
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'flex-end',
          width: '100%',
          maxWidth: '1520px',
          marginInline: 'auto',
        }}
      >
        <div className="gcc-lang-switch" role="group" aria-label={t('切換顯示語言', 'Switch display language')}>
          <button
            type="button"
            className={`gcc-lang-btn${locale === 'zh-TW' ? ' is-active' : ''}`}
            aria-pressed={locale === 'zh-TW'}
            onClick={() => setLocale('zh-TW')}
          >
            繁中
          </button>
          <button
            type="button"
            className={`gcc-lang-btn${locale === 'en' ? ' is-active' : ''}`}
            aria-pressed={locale === 'en'}
            onClick={() => setLocale('en')}
          >
            EN
          </button>
        </div>
      </header>

      <main
        style={{
          display: 'grid',
          placeItems: 'center',
          paddingBlock: 'var(--space-md)',
        }}
      >
        <section
          className="gcc-panel"
          aria-labelledby="web-auth-title"
          style={{
            width: '100%',
            maxWidth: '420px',
            padding: 'var(--space-lg)',
            boxShadow: 'var(--shadow-modal)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 'var(--space-xs)',
              marginBlockEnd: 'var(--space-md)',
            }}
          >
            <div className="gcc-brand">
              <span className="gcc-brand-symbol">
                <Cpu size={22} weight="regular" />
              </span>
              <span>
                GPU<span className="gcc-brand-name">Control Center</span>
              </span>
            </div>
            <span
              className="gcc-badge"
              style={{
                color: 'var(--color-accent)',
                background: 'var(--color-accent-soft)',
              }}
            >
              <LockSimple size={13} />
              {t('控制台驗證', 'Console Auth')}
            </span>
          </div>

          <h1
            id="web-auth-title"
            style={{
              fontSize: 'var(--text-xl)',
              marginBlockEnd: 'var(--space-2xs)',
            }}
          >
            {t('登入控制台', 'Sign in to Console')}
          </h1>
          <p className="gcc-muted" style={{ marginBlockEnd: 'var(--space-md)' }}>
            {t(
              '此 GPU Control Center 實例已啟用存取保護，請輸入管理員帳號與密碼以繼續。',
              'Access protection is enabled for this GPU Control Center instance. Sign in with your administrator credentials.',
            )}
          </p>

          <form onSubmit={e => void handleSubmit(e)}>
            <label className="gcc-field">
              <span>{t('帳號', 'Username')}</span>
              <input
                type="text"
                name="username"
                autoComplete="username"
                value={username}
                onChange={e => {
                  setUsername(e.target.value);
                  if (error) setError('');
                }}
                maxLength={128}
                required
                disabled={submitting}
                placeholder="admin"
              />
            </label>

            <label className="gcc-field">
              <span>{t('密碼', 'Password')}</span>
              <div className="gcc-password-wrap">
                <input
                  ref={passwordRef}
                  type={showPassword ? 'text' : 'password'}
                  name="password"
                  autoComplete="current-password"
                  autoFocus
                  value={password}
                  onChange={e => {
                    setPassword(e.target.value);
                    if (error) setError('');
                  }}
                  maxLength={256}
                  required
                  disabled={submitting}
                  placeholder={t('請輸入登入密碼', 'Enter password')}
                />
                <button
                  type="button"
                  className="gcc-icon-button gcc-password-toggle"
                  aria-label={showPassword ? t('隱藏密碼', 'Hide password') : t('顯示密碼', 'Show password')}
                  onClick={() => setShowPassword(v => !v)}
                  disabled={submitting}
                >
                  {showPassword ? <EyeSlash size={17} /> : <Eye size={17} />}
                </button>
              </div>
            </label>

            {error && (
              <div className="gcc-alert" role="alert" style={{ marginBlock: 'var(--space-sm)' }}>
                <WarningCircle size={18} />
                <p>{error}</p>
              </div>
            )}

            <button
              type="submit"
              className="gcc-button gcc-button--primary"
              disabled={!username.trim() || !password || submitting}
              style={{
                width: '100%',
                marginBlockStart: 'var(--space-xs)',
              }}
            >
              {submitting ? <CircleNotch size={17} className="gcc-spin" /> : <SignIn size={17} />}
              {submitting ? t('驗證中…', 'Signing in…') : t('登入', 'Sign in')}
            </button>
          </form>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-2xs)',
              marginBlockStart: 'var(--space-md)',
              paddingBlockStart: 'var(--space-sm)',
              borderBlockStart: 'var(--rule-fine) solid var(--color-rule)',
              color: 'var(--color-muted)',
              fontSize: 'var(--text-xs)',
            }}
          >
            <ShieldCheck size={15} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
            <span>{t('使用 HttpOnly Session Cookie 保護工作階段', 'Session secured with an HttpOnly cookie')}</span>
          </div>
        </section>
      </main>
    </div>
  );
}
