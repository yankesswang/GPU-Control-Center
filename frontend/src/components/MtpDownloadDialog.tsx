import { useContext, useEffect, useId, useRef } from 'react';
import { ArrowSquareOut } from '@phosphor-icons/react';
import { useI18n } from '../i18n';
import type { MtpPrerequisite } from './mtpDownload';
import { MtpNoticeContext } from './SystemNotifications';

export function MtpDownloadDialog({ prerequisite, hostId, hostName, onClose }: {
  prerequisite: MtpPrerequisite;
  hostId?: string;
  hostName: string;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const publishNotice = useContext(MtpNoticeContext);
  useEffect(() => {
    if (hostId) publishNotice({ hostId, hostName, prerequisite });
  }, [hostId, hostName, prerequisite, publishNotice]);
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const descriptionId = useId();

  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  const needsModel = prerequisite === 'model';
  const title = needsModel ? t('要下載支援 MTP 的模型嗎？', 'Download an MTP-capable model?')
    : t('要下載支援 MTP 的引擎嗎？', 'Download an MTP-capable runtime?');
  const instructions = needsModel
    ? t('前往 LM Studio 模型目錄。在目標主機下載含內嵌 MTP 的模型版本。', 'Open the LM Studio model catalog and choose a model variant with built-in MTP on the target host.')
    : t('開啟 LM Studio 的引擎下載指南，並在目標主機的 LM Studio 安裝支援 MTP 的 llama.cpp 引擎。', 'Open the LM Studio runtime download guide and install an MTP-capable llama.cpp runtime in LM Studio on the target host.');

  return (
    <dialog ref={ref} className="gcc-dialog gcc-drag-confirm-dialog" aria-labelledby={titleId}
      aria-describedby={descriptionId} onCancel={event => { event.preventDefault(); onClose(); }}>
      <div className="gcc-dialog-head"><span id={titleId}>{title}</span></div>
      <div className="gcc-drag-confirm-body" id={descriptionId}>
        <p>{t('目標主機', 'Target host')} <strong>{hostName}</strong></p>
        <p>{instructions}</p>
      </div>
      <div className="gcc-create-actions">
        <div>
          <button type="button" autoFocus className="gcc-button gcc-button--quiet" onClick={onClose}>{t('稍後', 'Not now')}</button>
          <a className="gcc-button gcc-button--primary"
            href={needsModel ? 'https://lmstudio.ai/models' : 'https://lmstudio.ai/docs/cli/runtime/runtime'}
            target="_blank" rel="noopener noreferrer" onClick={() => window.setTimeout(onClose, 0)}>
            <ArrowSquareOut size={16} />{needsModel ? t('前往模型下載', 'Find a model to download') : t('開啟引擎下載指南', 'Open runtime download guide')}
          </a>
        </div>
      </div>
    </dialog>
  );
}
