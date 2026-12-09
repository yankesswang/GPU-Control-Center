import { createContext, useEffect, useId, useRef, useState } from 'react';
import { ArrowRight, Bell, DesktopTower, HardDrive, PlugsConnected, WarningCircle } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import type { MtpNotice, MtpNoticeDetails } from './systemNotifications';
import './system-notifications.css';

export const MtpNoticeContext = createContext<(details: MtpNoticeDetails) => void>(() => {});

export interface LiveSystemNotice {
  id: string;
  kind: 'connection' | 'host' | 'disk' | 'job';
  level: 'warning' | 'critical';
  title: string;
  detail: string;
  onOpen: () => void;
}

const noticeIcons = { connection: PlugsConnected, host: DesktopTower, disk: HardDrive, job: WarningCircle };

export function SystemNotifications({ active, history, onMarkRead, onOpenMtp }: {
  active: LiveSystemNotice[];
  history: MtpNotice[];
  onMarkRead: (id?: string) => void;
  onOpenMtp: (notice: MtpNoticeDetails) => void;
}) {
  const { t, formatTime } = useI18n();
  const id = useId();
  const panel = useRef<HTMLDivElement>(null);
  const [readLive, setReadLive] = useState<string[]>([]);
  const unread = active.filter(item => !readLive.includes(item.id)).length + history.filter(item => !item.read).length;

  useEffect(() => {
    const activeIds = new Set(active.map(item => item.id));
    setReadLive(previous => {
      const next = previous.filter(key => activeIds.has(key));
      return next.length === previous.length ? previous : next;
    });
  }, [active]);

  const openItem = (callback: () => void) => {
    panel.current?.hidePopover();
    callback();
  };

  return (
    <>
      <button type="button" className="gcc-icon-button gcc-notice-trigger" popoverTarget={id}
        aria-label={unread ? t(`系統通知，${unread} 則未讀`, `System notifications, ${unread} unread`) : t('系統通知', 'System notifications')}
        title={t('系統通知', 'System notifications')}>
        <Bell size={20} weight={unread ? 'fill' : 'regular'} />
        {unread > 0 && <span className="gcc-notice-count" aria-hidden="true">{unread > 99 ? '99+' : unread}</span>}
      </button>
      <div id={id} ref={panel} popover="auto" role="region" className="gcc-notice-panel" aria-labelledby={`${id}-title`}>
        <div className="gcc-notice-head">
          <h2 id={`${id}-title`}>{t('系統通知', 'System notifications')}</h2>
          {unread > 0 && <button type="button" className="gcc-button gcc-button--quiet gcc-btn-sm" onClick={() => {
            setReadLive(active.map(item => item.id));
            onMarkRead();
          }}>{t('全部標為已讀', 'Mark all as read')}</button>}
        </div>
        {active.length === 0 && history.length === 0 ? (
          <p className="gcc-notice-empty">{t('目前沒有重要系統通知。', 'No important system notifications.')}</p>
        ) : (
          <ul className="gcc-notice-list">
            {active.map(item => {
              const Icon = noticeIcons[item.kind];
              return (
                <li key={item.id}>
                  <button type="button" className={`gcc-notice-row is-${item.level}`} data-unread={!readLive.includes(item.id)}
                    onClick={() => {
                      setReadLive(previous => previous.includes(item.id) ? previous : [...previous, item.id]);
                      openItem(item.onOpen);
                    }}>
                    <Icon size={19} />
                    <span><strong>{item.title}</strong><small>{item.detail}</small></span>
                    <ArrowRight size={15} />
                  </button>
                </li>
              );
            })}
            {history.map(item => (
              <li key={item.id}>
                <button type="button" className="gcc-notice-row is-warning" data-unread={!item.read}
                  onClick={() => { onMarkRead(item.id); openItem(() => onOpenMtp(item)); }}>
                  <WarningCircle size={19} />
                  <span>
                    <strong>{item.prerequisite === 'model' ? t('MTP 缺少相容模型', 'MTP model required') : t('MTP 缺少相容引擎', 'MTP runtime required')}</strong>
                    <small>{item.hostName} · <time dateTime={item.date}>{formatTime(item.date)}</time></small>
                  </span>
                  <ArrowRight size={15} />
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}
