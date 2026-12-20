import {useEffect, useRef} from 'react';
import {DesktopTower, X} from '@phosphor-icons/react';
import {useI18n} from '../i18n';
import {SshSetup} from './SshSetup';

export function AddHost({onClose,onAdded}:{onClose:()=>void;onAdded:()=>Promise<void>}) {
  const {t} = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(()=>{
    const dialog = ref.current;
    dialog?.showModal();
    return ()=>dialog?.close();
  },[]);
  return <dialog ref={ref} className="gcc-dialog gcc-create-dialog gcc-add-host-dialog" aria-labelledby="add-host-title" onCancel={onClose}>
    <div className="gcc-dialog-head">
      <span id="add-host-title"><DesktopTower size={20}/>{t('新增裝置','Add Device')}</span>
      <button className="gcc-icon-button" aria-label={t('關閉新增裝置','Close add device dialog')} onClick={onClose}><X size={21}/></button>
    </div>
    <SshSetup onAdded={onAdded} onCancel={onClose}/>
  </dialog>;
}
