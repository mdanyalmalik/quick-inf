// A speech-to-text tab: record from the microphone and watch the text appear. Speech is cut into segments at pauses
// (qi-runtime's LiveTranscriber); the segment being spoken shows as running text, refreshed about once a second, and
// becomes final text when the speaker pauses. Recording again adds to the same transcript. Audio isn't kept.

import { useEffect, useRef, useState } from 'react';
import { findAsrModel, type AsrModelSpec } from 'qi-runtime/catalogue/asr-models';
import { LiveTranscriber, type LiveTranscript } from 'qi-runtime/runtime/asr/live-transcriber';
import { startMicrophone, type Microphone } from 'qi-runtime/runtime/asr/microphone';
import { getRuntimeClient } from 'qi-runtime/runtime/client';
import { RuntimeError } from 'qi-runtime/runtime/contract';
import { sessionStore } from '../../../conversations/session-store';
import { BackIcon, DownloadIcon, MicIcon, StopIcon } from '../../common/icons';
import { ModelLoadPanel, UnloadButton } from '../../models/ModelLoadPanel';
import { errorText } from '../../runtime/error-text';
import { modelRuntimeState, useRuntimeStatus } from '../../runtime/use-runtime';
import type { WorkspaceProps } from '../registry';
import { transcriptStore, useTranscript } from './transcript-store';

const TITLE_LENGTH = 48;

type Phase = 'idle' | 'starting' | 'recording' | 'finishing';

/** Stops the recording in progress, per session (before the session is deleted). */
const recordings = new Map<string, () => Promise<void>>();

export function TranscribeWorkspace({ model, session, onRename, onBack }: WorkspaceProps) {
  const spec = findAsrModel(model.id);
  const transcript = useTranscript(session.id);
  const runtime = modelRuntimeState(useRuntimeStatus(), model.id);
  const ready = runtime === 'ready' || runtime === 'busy';
  const [language, setLanguage] = useState(() => (!spec?.chooseLanguage ? 'auto' : (transcript?.language ?? (spec.detectsLanguage ? 'auto' : spec.languages[0]![0]))));
  const [phase, setPhase] = useState<Phase>('idle');
  const [live, setLive] = useState<LiveTranscript | null>(null);
  const [level, setLevel] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const stopRef = useRef<(() => Promise<void>) | null>(null);
  const startedAt = useRef(0);
  // The newest text stays in view as the transcript grows.
  const viewRef = useRef<HTMLElement>(null);
  const scrollKey = `${transcript?.segments.length ?? 0}:${live?.partial ?? ''}`;
  useEffect(() => {
    const view = viewRef.current;
    if (view) view.scrollTop = view.scrollHeight;
  }, [scrollKey]);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (phase !== 'recording') return;
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - startedAt.current) / 1000)), 500);
    return () => clearInterval(timer);
  }, [phase]);

  // Leaving the tab stops the recording (its text so far is kept).
  useEffect(() => () => void stopRef.current?.(), []);

  if (!spec) return null;
  const saved = transcript?.segments ?? [];

  async function start() {
    if (!spec || phase !== 'idle' || !ready) return;
    setError(null);
    setPhase('starting');
    const base = transcriptStore.get(session.id)?.segments ?? [];
    const save = (segments: string[]) => {
      transcriptStore.set(session.id, { segments: [...base, ...segments], language, updatedAt: Date.now() });
      sessionStore.touch(session.id);
      // The first words name the tab, as a speech tab's first text does.
      if (base.length === 0 && segments.length === 1) {
        const words = segments[0]!;
        onRename(words.length > TITLE_LENGTH ? `${words.slice(0, TITLE_LENGTH)}…` : words);
      }
    };
    const client = getRuntimeClient();
    let finals = 0;
    const transcriber = new LiveTranscriber({
      transcribe: async (audio) => (await client.transcribe({ audio, language }).result).text,
      onUpdate: (t) => {
        setLive(t);
        if (t.segments.length !== finals) {
          finals = t.segments.length;
          save(t.segments);
        }
      },
      onError: (err) => setError(failureText(err)),
    });
    let mic: Microphone;
    try {
      mic = await startMicrophone((chunk) => transcriber.push(chunk), { onLevel: setLevel });
    } catch (err) {
      setPhase('idle');
      setError(microphoneError(err));
      return;
    }
    const stop = async () => {
      stopRef.current = null;
      recordings.delete(session.id);
      mic.stop();
      setLevel(0);
      setPhase('finishing');
      const final = await transcriber.stop();
      if (final.segments.length !== finals) save(final.segments);
      setLive(null);
      setPhase('idle');
    };
    stopRef.current = stop;
    recordings.set(session.id, stop);
    startedAt.current = Date.now();
    setElapsed(0);
    setPhase('recording');
  }

  // Final segments are saved as they come, so the saved transcript is the text so far; the partial follows it.
  const shown = saved;
  const partial = phase !== 'idle' ? (live?.partial ?? '') : '';
  const fullText = saved.join('\n\n');

  function copy() {
    void navigator.clipboard.writeText(fullText).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }

  function download() {
    const url = URL.createObjectURL(new Blob([fullText + '\n'], { type: 'text/plain' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `transcript-${session.id.slice(0, 8)}.txt`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const recording = phase === 'recording';
  const started = shown.length > 0 || phase !== 'idle';
  const languageLabel = !spec.chooseLanguage
    ? null
    : language === 'auto'
      ? 'Detect language'
      : (spec.languages.find(([code]) => code === language)?.[1] ?? language);
  const clock = `${Math.floor(elapsed / 60)}:${String(elapsed % 60).padStart(2, '0')}`;
  const status =
    phase === 'starting'
      ? 'Starting the microphone…'
      : phase === 'finishing'
        ? 'Finishing the last words…'
        : recording
          ? `Recording ${clock}${live?.speaking ? ' · hearing speech' : ''}`
          : ready
            ? saved.length
              ? 'Record more to add to this transcript'
              : 'Record and speak'
            : 'Load the model to start';
  const words = fullText.trim() ? fullText.trim().split(/\s+/).length : 0;
  return (
    <div className={`image-tab speech-tab transcribe-tab${started ? ' image-tab--started' : ''}`}>
      <header className="chat__header">
        {onBack && (
          <button className="icon-button chat__back" type="button" onClick={onBack} aria-label="Back to transcripts">
            <BackIcon />
          </button>
        )}
        <h1 className="chat__title">{session.title}</h1>
        <span className="chat__model">{model.name}</span>
        {ready && (
          <span className="chat__runtime">
            <span className="status-dot" aria-hidden="true" />
            Loaded
            <UnloadButton disabled={runtime === 'busy' || phase !== 'idle'} />
          </span>
        )}
      </header>

      <div className="image-tab__stage">
        <div className="image-tab__spacer" />
        <div className="image-tab__canvas">
          {started && (
            <figure className="speech-view transcript-view" ref={viewRef}>
              <div className="speech-view__text transcript-view__text" aria-live="polite">
                {shown.map((segment, i) => (
                  <p key={i}>{segment}</p>
                ))}
                {partial && <p className="transcript-view__partial">{partial}</p>}
                {shown.length === 0 && !partial && <p className="transcript-view__partial">{recording ? 'Listening…' : '…'}</p>}
              </div>
              {saved.length > 0 && phase === 'idle' && (
                <div className="speech-view__player">
                  <button className="button button--ghost button--small" type="button" onClick={copy}>
                    {copied ? 'Copied' : 'Copy text'}
                  </button>
                  <button className="icon-button" type="button" onClick={download} title="Download as text" aria-label="Download as text">
                    <DownloadIcon width={15} height={15} />
                  </button>
                </div>
              )}
              <figcaption className="muted">
                {languageLabel ? `${languageLabel} · ` : ''}
                {words} {words === 1 ? 'word' : 'words'}
                {spec.license.notice ? ` · ${spec.license.notice}` : ''}
              </figcaption>
            </figure>
          )}
        </div>

        <div className="image-tab__composer">
          {!started && (
            <div className="image-tab__intro">
              <p className="chat__empty-title">Speak to see it written down</p>
              <p className="muted">Transcribed on this device; the audio never leaves it and isn’t kept.</p>
            </div>
          )}
          {!ready && (
            <div className="image-tab__load">
              <ModelLoadPanel modelId={model.id} />
            </div>
          )}
          {error && <p className="image-view__error transcribe-error">{error}</p>}
          {settingsOpen && spec.chooseLanguage && (
            <div className="image-settings">
              <LanguageSelect spec={spec} value={language} onChange={setLanguage} disabled={phase !== 'idle'} />
            </div>
          )}
          <div className="composer__box">
            <div className={`composer__input transcribe-status${recording ? ' transcribe-status--live' : ''}`}>
              <span>{status}</span>
              {recording && (
                <span className="transcribe-level" aria-hidden="true">
                  <span style={{ width: `${Math.min(100, Math.round(Math.sqrt(level) * 220))}%` }} />
                </span>
              )}
            </div>
            {spec.chooseLanguage && (
              <button
                type="button"
                className={`button button--ghost button--small image-settings-toggle${settingsOpen ? ' image-settings-toggle--open' : ''}`}
                aria-expanded={settingsOpen}
                disabled={phase !== 'idle'}
                onClick={() => setSettingsOpen(!settingsOpen)}
              >
                Settings
              </button>
            )}
            {recording || phase === 'finishing' ? (
              <button className="composer__send composer__send--stop" type="button" disabled={phase === 'finishing'} onClick={() => void stopRef.current?.()} aria-label="Stop recording">
                <StopIcon />
              </button>
            ) : (
              <button className="composer__send" type="button" disabled={!ready || phase !== 'idle'} onClick={() => void start()} aria-label="Record">
                <MicIcon />
              </button>
            )}
          </div>
          <p className="composer__hint">
            {languageLabel ? `${languageLabel} · ` : ''}
            {recording ? 'Pauses end a paragraph · stop when you’re done' : 'The microphone button starts recording'}
          </p>
        </div>
      </div>
    </div>
  );
}

function LanguageSelect({ spec, value, onChange, disabled }: { spec: AsrModelSpec; value: string; onChange: (v: string) => void; disabled: boolean }) {
  if (!spec.chooseLanguage) return null;
  return (
    <label className="image-setting image-setting--select" title="The language spoken. Detect lets the model tell.">
      <span className="image-setting__label">Language</span>
      <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {spec.detectsLanguage && <option value="auto">Detect</option>}
        {spec.languages.map(([code, name]) => (
          <option key={code} value={code}>
            {name}
          </option>
        ))}
      </select>
    </label>
  );
}

function microphoneError(err: unknown): string {
  const name = err instanceof DOMException ? err.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'Microphone access is blocked. Allow it for this site in the browser’s settings, then try again.';
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No microphone was found.';
  if (name === 'NotReadableError') return 'The microphone is in use by another app.';
  return `The microphone couldn’t be started: ${err instanceof Error ? err.message : String(err)}`;
}

function failureText(err: unknown): string {
  const code = err instanceof RuntimeError ? err.code : 'generation-failed';
  return `${errorText(code).title}.`;
}

/** Stops any recording in the session and drops its transcript (before the session is deleted). */
export function forgetTranscriptSession(sessionId: string): void {
  void recordings.get(sessionId)?.();
  transcriptStore.forget(sessionId);
}
