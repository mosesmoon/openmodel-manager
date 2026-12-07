import { useEffect, useRef, useState } from "react";
import { api, ApprovalRequest, Attachment, ChatEvent, ChatMeta, Endpoint, errText, MagnitudeStatus, Message, on } from "../api";
import { useApp } from "../App";
import { useI18n } from "../i18n";
import { Markdown } from "../markdown";

type Item =
  // `files` shows only the names of attached documents; their text lives in `history`. Absent in older records.
  | { kind: "user"; text: string; images: string[]; files?: { name: string; chars: number }[] }
  | { kind: "assistant"; text: string; reasoning: string }
  | { kind: "tool"; id: string; name: string; args: string; result?: string; ok?: boolean }
  | { kind: "notice"; text: string; bad?: boolean };

export type PlanStep = { step: string; status: string };

interface Props {
  /** "chat" uses the chat toolbox; "agent" the workspace toolbox. */
  mode: "chat" | "agent";
  workspace?: string;
  onPlan?: (steps: PlanStep[]) => void;
  toolbar?: React.ReactNode;
  /** Agent: a saved conversation belongs to another existing folder; the parent switches and remounts us. */
  onWorkspace?: (path: string, convId: string) => void;
  /** Conversation to load once on mount (after such a switch); `onOpened` then clears it. */
  openOnMount?: string;
  onOpened?: () => void;
}

const newId = () => crypto.randomUUID();
// Source value for a Magnitude model; endpoint names cannot clash with it by accident.
const MAG = "magnitude:";
const MAG_URL = "http://127.0.0.1:10100";

const DOC_EXT = [".pdf", ".docx", ".pptx", ".xlsx"];
const MAX_DOC = 32 * 1024 * 1024;

// Chunks are a multiple of 3 bytes so each encodes without padding and they concatenate;
// small slices keep String.fromCharCode.apply clear of the argument-count limit.
function toBase64(bytes: Uint8Array): string {
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += 24576) {
    parts.push(btoa(String.fromCharCode.apply(null, bytes.subarray(i, i + 24576) as unknown as number[])));
  }
  return parts.join("");
}

const blockOf = (d: Attachment) => `<attachment name="${d.name.replace(/"/g, "'")}">\n${d.text}\n</attachment>`;

export default function ChatView({ mode, workspace, onPlan, toolbar, onWorkspace, openOnMount, onOpened }: Props) {
  const { t, lang } = useI18n();
  const { settings, llm, fail } = useApp();
  // `session` keys streaming events and tool approvals; `convId` names the saved record.
  // Loading a record keeps neither, so approvals never carry over between conversations.
  const [session, setSession] = useState(newId);
  const [convId, setConvId] = useState<string>(newId);
  const [list, setList] = useState<ChatMeta[]>([]);
  const [listOpen, setListOpen] = useState(false);
  const [items, setItems] = useState<Item[]>([]);
  const [history, setHistory] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const [docs, setDocs] = useState<Attachment[]>([]);
  const [reading, setReading] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [tools, setTools] = useState(true);
  const [source, setSource] = useState<string>("local");
  const [approvals, setApprovals] = useState<ApprovalRequest[]>([]);
  const [stats, setStats] = useState<string>("");
  const scroller = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const convRef = useRef(convId);
  convRef.current = convId;
  const saveDue = useRef(false);
  const saving = settings.save_chats;

  const refresh = () => api.chatList(mode).then(setList, fail);
  useEffect(() => { if (saving) refresh(); }, [saving]);

  // Save only once the turn is over, from the committed state, never mid-stream.
  useEffect(() => {
    if (busy || !saveDue.current) return;
    saveDue.current = false;
    if (!saving || items.length === 0) return;
    api.chatSave({
      v: 1, id: convId, mode, title: "", created: 0, updated: 0, source,
      workspace: mode === "agent" ? workspace : undefined, history, items,
    }).then(refresh, fail);
  }, [busy]);

  useEffect(() => {
    const subs = [
      on<{ session: string; event: ChatEvent }>("chat", ({ session: s, event }) => {
        if (s !== session) return;
        if (event.type === "plan") return onPlan?.(event.steps);
        if (event.type === "usage") {
          if (event.tokens_per_sec) setStats(`${event.completion_tokens} tok · ${event.tokens_per_sec.toFixed(1)} tok/s`);
          return;
        }
        setItems((xs) => apply(xs, event, t));
      }),
      on<{ session: string; request: ApprovalRequest }>("approval", ({ session: s, request }) => {
        if (s === session) setApprovals((a) => [...a, request]);
      }),
    ];
    return () => subs.forEach((p) => p.then((u) => u()));
  }, [session]);

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [items, approvals]);

  // Magnitude's models, when its service is up. Failures stay silent: no options then.
  const [mag, setMag] = useState<MagnitudeStatus | null>(null);
  const loadMag = () => api.magnitudeStatus().then((s) => setMag(s.running && s.models.length ? s : null), () => setMag(null));
  useEffect(() => { loadMag(); }, []);

  const endpoint = (): Endpoint | null => {
    if (source === "local") return null;
    // Never fall back to local when the service went away: the request fails visibly instead.
    if (source.startsWith(MAG)) return { base_url: (mag?.url ?? MAG_URL) + "/inference/v1", api_key: null, model: source.slice(MAG.length), kind: "openai" };
    const e = settings.endpoints.find((x) => x.name === source);
    return e ? { base_url: e.base_url, api_key: e.api_key, model: e.model, kind: e.kind ?? "openai" } : null;
  };

  const send = async () => {
    const text = input.trim();
    if ((!text && images.length === 0 && docs.length === 0) || busy || reading.length > 0) return;
    // The model gets the documents' text ahead of the typed text; the screen shows only names.
    const sent = [docs.map(blockOf).join("\n"), text].filter(Boolean).join("\n\n");
    const content: unknown = images.length
      ? [{ type: "text", text: sent }, ...images.map((url) => ({ type: "image_url", image_url: { url } }))]
      : sent;
    const msgs: Message[] = [...history, { role: "user", content }];
    const cid = convId;
    const files = docs.map((d) => ({ name: d.name, chars: d.chars }));
    setItems((xs) => [...xs, files.length ? { kind: "user", text, images, files } : { kind: "user", text, images }]);
    setInput("");
    setImages([]);
    setDocs([]);
    setBusy(true);
    setStats("");
    try {
      const out = mode === "agent"
        ? await api.agentSend(session, endpoint(), msgs, workspace ?? "")
        : await api.chatSend(session, endpoint(), msgs, tools);
      if (convRef.current === cid) setHistory(out);
    } catch (e) {
      if (convRef.current === cid) {
        setItems((xs) => [...xs, { kind: "notice", text: errText(e), bad: true }]);
        setHistory(msgs);
      }
    } finally {
      // A conversation reset or deleted mid-reply must not be saved back.
      saveDue.current = convRef.current === cid;
      setBusy(false);
      setApprovals([]);
    }
  };

  const decide = (r: ApprovalRequest, d: "once" | "always" | "deny") => {
    api.approve(session, r.id, d);
    setApprovals((a) => a.filter((x) => x.id !== r.id));
  };

  const reset = () => {
    if (busy) api.chatStop(session);
    setSession(newId());
    setConvId(newId());
    setItems([]);
    setHistory([]);
    setApprovals([]);
    setStats("");
    onPlan?.([]);
  };

  // StrictMode runs effects twice; the ref keeps the mount-time load to once.
  const mounted = useRef(false);
  useEffect(() => {
    if (mounted.current || !openOnMount) return;
    mounted.current = true;
    open(openOnMount, false).finally(() => onOpened?.());
  }, []);

  const open = async (id: string, mayswitch = true) => {
    if (busy || id === convId) return;
    let rec;
    try {
      rec = await api.chatLoad(id);
    } catch (e) {
      return fail(e);
    }
    // The remount that follows keeps a conversation within one folder; a gone folder falls back to the notice below.
    if (mayswitch && mode === "agent" && onWorkspace && rec.workspace && rec.workspace !== workspace) {
      const ok = await api.dirExists(rec.workspace).catch(() => false);
      if (ok) return onWorkspace(rec.workspace, id);
    }
    // The mount-time status fetch may not have finished yet, so ask again for a Magnitude source.
    let magNow = mag;
    if (rec.source.startsWith(MAG)) {
      magNow = await api.magnitudeStatus().then((s) => (s.running && s.models.length ? s : null), () => null);
      setMag(magNow);
    }
    const known = rec.source === "local" || settings.endpoints.some((x) => x.name === rec.source)
      || (rec.source.startsWith(MAG) && !!magNow?.models.includes(rec.source.slice(MAG.length)));
    const notes: Item[] = [];
    if (!known) notes.push({ kind: "notice", text: `${t("chat.source_missing")} ${rec.source}` });
    if (mode === "agent" && rec.workspace && rec.workspace !== workspace) notes.push({ kind: "notice", text: `${t("chat.workspace_other")} ${rec.workspace}` });
    setSession(newId());
    setConvId(rec.id);
    setItems([...(rec.items as Item[]), ...notes]);
    setHistory(rec.history as Message[]);
    setSource(known ? rec.source : "local");
    setApprovals([]);
    setStats("");
    onPlan?.([]);
  };

  const remove = async (m: ChatMeta) => {
    if (!confirm(t("chat.delete_confirm"))) return;
    try {
      await api.chatDelete(m.id);
    } catch (e) {
      return fail(e);
    }
    if (m.id === convId) reset();
    refresh();
  };

  const when = (secs: number) => {
    const d = new Date(secs * 1000);
    return d.toDateString() === new Date().toDateString()
      ? d.toLocaleTimeString(lang, { hour: "2-digit", minute: "2-digit" })
      : d.toLocaleDateString(lang, { month: "numeric", day: "numeric" });
  };

  const attachErr = (e: unknown) => {
    const s = errText(e);
    const code = /^(too_large|unsupported|no_text|bad_file)\b/.exec(s)?.[1];
    fail(code ? t(`chat.attach_err_${code}` as "chat.attach_err_bad_file") : s);
  };

  const attachDoc = async (f: File) => {
    if (f.size > MAX_DOC) return attachErr("too_large");
    setReading((xs) => [...xs, f.name]);
    try {
      const b64 = toBase64(new Uint8Array(await f.arrayBuffer()));
      const d = await api.attachExtract(f.name, b64);
      setDocs((xs) => [...xs, d]);
    } catch (e) {
      attachErr(e);
    } finally {
      setReading((xs) => { const i = xs.indexOf(f.name); return i < 0 ? xs : [...xs.slice(0, i), ...xs.slice(i + 1)]; });
    }
  };

  const attach = (files: FileList | null) => {
    for (const f of Array.from(files ?? [])) {
      if (f.type.startsWith("image/")) {
        const r = new FileReader();
        r.onload = () => setImages((xs) => [...xs, String(r.result)]);
        r.readAsDataURL(f);
      } else if (DOC_EXT.some((x) => f.name.toLowerCase().endsWith(x))) {
        attachDoc(f);
      } else {
        attachErr("unsupported");
      }
    }
  };

  const localReady = llm?.state === "ready";
  const blocked = source === "local" && !localReady;

  return (
    <div className="chatwrap">
      {saving && (
        <aside className={"chatlist" + (listOpen ? " open" : "")}>
          <div className="chatlist-head">
            <button className="chatlist-toggle" aria-expanded={listOpen} onClick={() => setListOpen(!listOpen)}>
              <span className="caret">{listOpen ? "▾" : "▸"}</span> {t("chat.history")} ({list.length})
            </button>
            <b className="chatlist-title">{t("chat.history")}</b>
            <button className="btn sm" onClick={reset}>＋ {t("chat.new")}</button>
          </div>
          <div className="chatlist-body">
            {list.length === 0 && <div className="muted small" style={{ padding: "4px 6px" }}>{t("chat.history_empty")}</div>}
            {list.map((m) => (
              <div key={m.id} className={"chatitem" + (m.id === convId ? " on" : "")}>
                <button className="chatitem-main" disabled={busy} title={m.title} onClick={() => { open(m.id); setListOpen(false); }}>
                  <span className="ellipsis">{m.title || "—"}</span>
                  <span className="muted small">{when(m.updated)}</span>
                </button>
                <button className="chatitem-del" title={t("common.remove")} aria-label={t("common.remove")} onClick={() => remove(m)}>×</button>
              </div>
            ))}
          </div>
        </aside>
      )}
    <div className="chat">
      <div className="row">
        <label className="row small">
          {t("chat.source")}
          <select value={source} onChange={(e) => setSource(e.target.value)} onFocus={loadMag}>
            <option value="local">{t("chat.local")}</option>
            {settings.endpoints.map((e) => <option key={e.name} value={e.name}>{e.name} · {e.model}</option>)}
            {(mag || source.startsWith(MAG)) && (
              <optgroup label="Magnitude">
                {[...new Set([...(mag?.models ?? []), ...(source.startsWith(MAG) ? [source.slice(MAG.length)] : [])])].map((m) => <option key={m} value={MAG + m}>{m}</option>)}
              </optgroup>
            )}
          </select>
        </label>
        {mode === "chat" && (
          <label className="check small"><input type="checkbox" checked={tools} onChange={(e) => setTools(e.target.checked)} />{t("chat.tools")}</label>
        )}
        {toolbar}
        <span className="muted small right">{stats}</span>
        <button className="btn sm" onClick={reset}>{t("chat.new")}</button>
      </div>
      {blocked && <div className="note warn">{t("chat.no_local")}</div>}

      <div className="msgs" ref={scroller}>
        {items.map((it, i) => <ItemView key={i} it={it} />)}
        {approvals.map((r) => (
          <div key={r.id} className="approval">
            <b>{t("approval.title")} · {r.tool}</b>
            <div className="mono">{r.summary}</div>
            <div className="row">
              <button className="btn primary" onClick={() => decide(r, "once")}>{t("approval.once")}</button>
              <button className="btn" onClick={() => decide(r, "always")}>{t("approval.always")}</button>
              <button className="btn danger" onClick={() => decide(r, "deny")}>{t("approval.deny")}</button>
            </div>
          </div>
        ))}
      </div>

      {(images.length > 0 || docs.length > 0 || reading.length > 0) && (
        <div className="row">
          {images.map((src, i) => (
            <img key={i} src={src} style={{ height: 48, borderRadius: 4, cursor: "pointer" }} title="×" onClick={() => setImages((xs) => xs.filter((_, j) => j !== i))} />
          ))}
          {docs.map((d, i) => (
            <span key={i} className="fchip" title={d.truncated ? `${d.name} · ${t("chat.attach_truncated")}` : d.name}>
              <span className="fchip-name">{d.name}</span>
              <span className="fchip-meta">{d.chars.toLocaleString(lang)} {t("chat.attach_chars")}{d.truncated ? " ⚠" : ""}</span>
              <button className="fchip-x" aria-label={t("common.remove")} title={t("common.remove")} onClick={() => setDocs((xs) => xs.filter((_, j) => j !== i))}>×</button>
            </span>
          ))}
          {reading.map((n, i) => (
            <span key={i} className="fchip pending" title={t("chat.attach_reading")}>
              <span className="fchip-name">{n}</span>
              <span className="fchip-meta">…</span>
            </span>
          ))}
        </div>
      )}
      <div className="composer">
        <input ref={fileRef} type="file" accept="image/*,.pdf,.docx,.pptx,.xlsx" multiple hidden onChange={(e) => { attach(e.target.files); e.target.value = ""; }} />
        <button className="btn" title={t("chat.attach")} onClick={() => fileRef.current?.click()}>＋</button>
        <textarea
          rows={2}
          placeholder={t("chat.placeholder")}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            }
          }}
        />
        {busy ? (
          <button className="btn" onClick={() => api.chatStop(session)}>{t("common.stop")}</button>
        ) : (
          <button className="btn primary" disabled={blocked || reading.length > 0 || (mode === "agent" && !workspace)} onClick={send}>{t("common.send")}</button>
        )}
      </div>
    </div>
    </div>
  );
}

function apply(xs: Item[], e: ChatEvent, t: (k: "chat.max_rounds" | "chat.cancelled") => string): Item[] {
  const last = xs[xs.length - 1];
  switch (e.type) {
    case "text":
    case "reasoning": {
      const cur = last?.kind === "assistant" ? last : { kind: "assistant" as const, text: "", reasoning: "" };
      const next = e.type === "text" ? { ...cur, text: cur.text + e.delta } : { ...cur, reasoning: cur.reasoning + e.delta };
      return last?.kind === "assistant" ? [...xs.slice(0, -1), next] : [...xs, next];
    }
    case "tool_call":
      return [...xs, { kind: "tool", id: e.id, name: e.name, args: e.arguments }];
    case "tool_result":
      return xs.map((x) => (x.kind === "tool" && x.id === e.id ? { ...x, result: e.content, ok: e.ok } : x));
    case "done":
      if (e.reason === "max_rounds") return [...xs, { kind: "notice", text: t("chat.max_rounds") }];
      if (e.reason === "cancelled") return [...xs, { kind: "notice", text: t("chat.cancelled") }];
      return xs;
    default:
      return xs;
  }
}

function ItemView({ it }: { it: Item }) {
  const { t } = useI18n();
  switch (it.kind) {
    case "user":
      return (
        <div className="msg user">
          {it.text}
          {it.files && it.files.length > 0 && (
            <div className="fchips">
              {it.files.map((f, i) => <span key={i} className="fchip" title={f.name}><span className="fchip-name">{f.name}</span></span>)}
            </div>
          )}
          {it.images.map((s, i) => <img key={i} className="att" src={s} />)}
        </div>
      );
    case "assistant":
      return (
        <div className="msg assistant">
          {it.reasoning && (
            <details className="think">
              <summary>{t("chat.thinking")}</summary>
              <div style={{ whiteSpace: "pre-wrap" }}>{it.reasoning}</div>
            </details>
          )}
          {it.text && <Markdown text={it.text} />}
        </div>
      );
    case "tool":
      return (
        <details className="tool msg">
          <summary>
            {t("chat.tool")}: <b>{it.name}</b> {it.result === undefined ? "…" : it.ok ? "✓" : "✗"}
          </summary>
          <pre>{prettyArgs(it.args)}</pre>
          {it.result !== undefined && <pre>{it.result}</pre>}
        </details>
      );
    case "notice":
      return <div className={"note" + (it.bad ? " bad" : "")}>{it.text}</div>;
  }
}

function prettyArgs(a: string): string {
  try {
    return JSON.stringify(JSON.parse(a), null, 2);
  } catch {
    return a;
  }
}
