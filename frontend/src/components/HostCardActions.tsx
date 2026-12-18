import {useEffect, useId, useRef, useState, type FormEvent} from "react";
import {
  ArrowClockwise, ArrowDown, ArrowUp, CircleNotch, DotsThree, GearSix, Key, Lightning,
  LockSimple, LockSimpleOpen, Network, Pause, Play, Stack, Trash, X,
} from "@phosphor-icons/react";
import {api, ApiError, type Node} from "../api";
import {useI18n} from "../i18n";
import {useRetestConnection} from "./RetestConnectionButton";
import {RuntimeSettingsDialog} from "./RuntimeSettingsControl";
import {SSHTelemetryDialog} from "./SSHTelemetryControl";

interface HostCardActionsProps {
  node: Node;
  busy: boolean;
  onNodeChange?: (node: Node) => void;
  onNodeRemoved?: (nodeId: string) => void;
  onManageModels?: () => void;
  onMaintenance: () => void;
  onUnlock?: () => void;
  onLock?: () => void;
  onManagePassword?: () => void;
  onMoveUp?: () => void;
  onMoveDown?: () => void;
}

export function HostCardActions({
  node, busy, onNodeChange, onNodeRemoved, onManageModels, onMaintenance, onUnlock, onLock, onManagePassword, onMoveUp, onMoveDown,
}: HostCardActionsProps) {
  const {t} = useI18n();
  const id = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const [dialog, setDialog] = useState<"address" | "ssh" | "runtime" | "remove" | null>(null);
  const [savedAddress, setSavedAddress] = useState(false);
  const {pending, message, retest} = useRetestConnection(node, onNodeChange);
  const realHost = node.mode !== "demo";
  const remote = realHost && Boolean(node.connection_host);
  const retestPrimary = remote && node.status === "offline";
  const hasMenu = realHost || node.maintenance || onMoveUp || onMoveDown;
  const retestLabel = pending ? t("測試中…", "Testing…") : t("重新測試連線", "Retest Connection");
  const manageLabel = t("管理模型", "Manage Models");
  const moreLabel = t("更多操作", "More actions");
  const PauseIcon = node.maintenance ? Play : Pause;

  function selectAction(action: () => void) {
    popover.current?.hidePopover();
    trigger.current?.focus();
    action();
  }

  function runRetest() {
    setSavedAddress(false);
    void retest();
  }

  function saveAddress(updated: Node) {
    onNodeChange?.(updated);
    setSavedAddress(true);
    setDialog(null);
  }

  if (!hasMenu) return null;

  return <div className="gcc-host-manage" role="group" aria-label={t(`${node.name} 的主機操作`, `${node.name} host actions`)}>
    {retestPrimary
      ? <button type="button" className="gcc-button gcc-button--primary gcc-btn-sm" disabled={busy || pending} onClick={runRetest}>
        {pending ? <CircleNotch size={14} className="gcc-spin" aria-hidden="true"/> : <ArrowClockwise size={14} aria-hidden="true"/>}{retestLabel}
      </button>
      : realHost && onManageModels && <button type="button" className="gcc-button gcc-btn-sm" onClick={onManageModels}>
        <Stack size={14} aria-hidden="true"/>{manageLabel}
      </button>}
    <button ref={trigger} type="button" className="gcc-button gcc-icon-button gcc-host-more" popoverTarget={id}
      aria-label={t(`${node.name} 的更多操作`, `More actions for ${node.name}`)} title={moreLabel}>
      <DotsThree size={22} weight="bold" aria-hidden="true"/>
    </button>
    <div id={id} ref={popover} popover="auto" className="gcc-host-action-popover" role="group" aria-label={moreLabel}>
      {remote && <>
        <button type="button" disabled={busy || pending} onClick={() => selectAction(() => setDialog("address"))}>
          <Network size={16} aria-hidden="true"/>{t("修改 IP 位址", "Edit IP address")}
        </button>
        <button type="button" disabled={busy} onClick={() => selectAction(() => setDialog("ssh"))}>
          <GearSix size={16} aria-hidden="true"/>{t("SSH 連線設定", "SSH settings")}
        </button>
        {!retestPrimary && <button type="button" disabled={busy || pending} onClick={() => selectAction(runRetest)}>
          <ArrowClockwise size={16} aria-hidden="true"/>{retestLabel}
        </button>}
      </>}
      {realHost && <>
        {retestPrimary && onManageModels && <button type="button" onClick={() => selectAction(onManageModels)}>
          <Stack size={16} aria-hidden="true"/>{manageLabel}
        </button>}
        <button type="button" disabled={busy} onClick={() => selectAction(() => setDialog("runtime"))}>
          <Lightning size={16} aria-hidden="true"/>{t("模型服務設定", "Model runtime settings")}
        </button>
      </>}
      {(realHost || node.maintenance) && <button type="button" disabled={busy} onClick={() => selectAction(onMaintenance)}>
        <PauseIcon size={16} aria-hidden="true"/>{node.maintenance ? t("恢復接單", "Resume scheduling") : t("停止接單", "Pause scheduling")}
      </button>}
      {realHost && <>
        {node.auth_required && (node.auth_unlocked ? onLock && <button type="button" disabled={busy} onClick={() => selectAction(onLock)}>
          <LockSimple size={16} aria-hidden="true"/>{t("鎖定主機", "Lock host")}
        </button> : onUnlock && <button type="button" disabled={busy} onClick={() => selectAction(onUnlock)}>
          <LockSimpleOpen size={16} aria-hidden="true"/>{t("解鎖主機", "Unlock host")}
        </button>)}
        {onManagePassword && <button type="button" disabled={busy} onClick={() => selectAction(onManagePassword)}>
          <Key size={16} aria-hidden="true"/>{node.auth_required ? t("管理操作密碼", "Manage password") : t("設定操作密碼", "Set password")}
        </button>}
      </>}
      {realHost && onNodeRemoved && <button type="button" className="is-danger" disabled={busy} onClick={() => selectAction(() => setDialog("remove"))}>
        <Trash size={16} aria-hidden="true"/>{t("移除主機", "Remove host")}
      </button>}
      {(onMoveUp || onMoveDown) && <div className="gcc-host-action-order" role="group" aria-label={t("主機排序", "Host order")}>
        {onMoveUp && <button type="button" onClick={() => selectAction(onMoveUp)}><ArrowUp size={16} aria-hidden="true"/>{t("上移主機", "Move host up")}</button>}
        {onMoveDown && <button type="button" onClick={() => selectAction(onMoveDown)}><ArrowDown size={16} aria-hidden="true"/>{t("下移主機", "Move host down")}</button>}
      </div>}
    </div>
    {dialog === "runtime" && <RuntimeSettingsDialog node={node} onClose={() => setDialog(null)} onNodeChange={onNodeChange}/>}
    {dialog === "ssh" && <SSHTelemetryDialog node={node} onClose={() => setDialog(null)} onNodeChange={onNodeChange}/>}
    {dialog === "remove" && onNodeRemoved && <RemoveHostDialog node={node} onClose={() => setDialog(null)} onRemoved={() => onNodeRemoved(node.id)}/>}
    {dialog === "address" && <HostAddressDialog node={node} onClose={() => setDialog(null)} onSave={saveAddress}/>}
    {(message || (pending && !retestPrimary)) && (
      <span className={`gcc-retest-result${message ? (message.ok ? " is-ok" : " is-error") : ""}`} role="status">
        {message?.text ?? retestLabel}
      </span>
    )}
    <span className="sr-only" role="status">{savedAddress && t(`主機位址已更新為 ${node.connection_host}`, `Host address updated to ${node.connection_host}`)}</span>
  </div>;
}

function HostAddressDialog({node, onClose, onSave}: {node: Node; onClose: () => void; onSave: (node: Node) => void}) {
  const {t, apiErrorText} = useI18n();
  const titleId = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const [address, setAddress] = useState(node.connection_host ?? "");
  const [needsPassword, setNeedsPassword] = useState(Boolean(node.auth_required && !node.auth_unlocked));
  const [password, setPassword] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const trimmed = address.trim();
  const canSave = trimmed && trimmed.toLowerCase() !== node.connection_host && (!needsPassword || password) && !pending;

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSave) return;
    setPending(true);
    setError("");
    try {
      const updated = await api<Node>(`/nodes/${encodeURIComponent(node.id)}/connections/address`, "PATCH", {
        address: trimmed,
        ...(needsPassword && {operation_password: password}),
      });
      onSave(updated);
    } catch (err) {
      if (err instanceof ApiError && err.authRequired) setNeedsPassword(true);
      if (err instanceof ApiError && (err.authRequired || err.code === "host_password_invalid")) setPassword("");
      setError(err instanceof ApiError && err.status === 422 && (!err.code || err.code === "validation_error")
        ? t("請輸入有效的 IP 位址。", "Enter a valid IP address.")
        : apiErrorText(err, t("無法儲存主機位址", "Could not save the host address")));
    } finally {
      setPending(false);
    }
  }

  return <dialog ref={dialog} className="gcc-dialog gcc-create-dialog gcc-host-address-dialog" aria-labelledby={titleId}
    onCancel={event => { if (pending) event.preventDefault(); else onClose(); }}>
    <form onSubmit={save}>
      <div className="gcc-dialog-head">
        <h2 id={titleId}>{t("修改 IP 位址", "Edit IP address")}</h2>
        <button type="button" className="gcc-icon-button" aria-label={t("關閉", "Close")} disabled={pending} onClick={onClose}><X size={18}/></button>
      </div>
      <div className="gcc-create-body">
        <label className="gcc-field">
          <span>{t("IP 位址", "IP address")}</span>
          <input autoFocus required maxLength={255} autoComplete="off" spellCheck={false} value={address}
            disabled={pending} onChange={event => setAddress(event.target.value)}/>
          <span className="gcc-field-help">{t("模型服務與 SSH 會改用新位址，並沿用原有連接埠。", "Model services and SSH will use the new address with their current ports.")}</span>
        </label>
        {needsPassword && <label className="gcc-field">
          <span>{t("主機操作密碼", "Host operation password")}</span>
          <input type="password" autoComplete="current-password" maxLength={128} required value={password}
            disabled={pending} onChange={event => setPassword(event.target.value)}/>
        </label>}
        {error && <p role="alert" className="gcc-field-help is-error">{error}</p>}
      </div>
      <div className="gcc-create-actions"><div>
        <button type="button" className="gcc-button" disabled={pending} onClick={onClose}>{t("取消", "Cancel")}</button>
        <button type="submit" className="gcc-button gcc-button--primary" disabled={!canSave}>
          {pending && <CircleNotch size={16} className="gcc-spin" aria-hidden="true"/>}{t("儲存位址", "Save address")}
        </button>
      </div></div>
    </form>
  </dialog>;
}

function RemoveHostDialog({node, onClose, onRemoved}: {node: Node; onClose: () => void; onRemoved: () => void}) {
  const {t, apiErrorText} = useI18n();
  const titleId = useId();
  const dialog = useRef<HTMLDialogElement>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  async function remove(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending) return;
    setPending(true);
    setError("");
    try {
      await api(`/nodes/${encodeURIComponent(node.id)}`, "DELETE");
      onRemoved();
    } catch (err) {
      setError(err instanceof ApiError && err.authRequired
        ? t("請先解鎖主機再移除。", "Unlock this host before removing it.")
        : err instanceof ApiError && err.code === "host_busy"
          ? t("這台主機仍有執行中或狀態未確認的任務，請等任務結束後再移除。", "This host still has active or unconfirmed jobs. Wait for them to finish before removing it.")
          : apiErrorText(err, t("無法移除主機", "Could not remove the host")));
      setPending(false);
    }
  }

  return <dialog ref={dialog} className="gcc-dialog gcc-create-dialog" aria-labelledby={titleId}
    onCancel={event => { if (pending) event.preventDefault(); else onClose(); }}>
    <form onSubmit={remove}>
      <div className="gcc-dialog-head">
        <h2 id={titleId}>{t("移除主機", "Remove host")}</h2>
        <button type="button" className="gcc-icon-button" aria-label={t("關閉", "Close")} disabled={pending} onClick={onClose}><X size={18}/></button>
      </div>
      <div className="gcc-create-body">
        <p>{t(`確定要移除「${node.name}」嗎？`, `Remove “${node.name}”?`)}</p>
        <p className="gcc-field-help">{t(
          "主機的連線、SSH 與模型設定會一併刪除；已完成的任務紀錄會保留，但不再顯示所屬主機。之後可以重新新增這台主機。",
          "Its connection, SSH and model settings are deleted. Finished job history is kept without the host link. You can add the host again later.",
        )}</p>
        {error && <p role="alert" className="gcc-field-help is-error">{error}</p>}
      </div>
      <div className="gcc-create-actions"><div>
        <button type="button" className="gcc-button" disabled={pending} onClick={onClose}>{t("取消", "Cancel")}</button>
        <button type="submit" className="gcc-button gcc-button--danger" disabled={pending}>
          {pending && <CircleNotch size={16} className="gcc-spin" aria-hidden="true"/>}{t("移除主機", "Remove host")}
        </button>
      </div></div>
    </form>
  </dialog>;
}
