import { useEffect, useRef, useState } from 'react';
import { hasWebnn, isWindows, recommendsWebnn, type Accelerator } from 'qi-runtime/runtime/onnx/webnn';
import type { ImageModelSpec } from 'qi-runtime/catalogue/image-models';
import { addAdapter, removeAdapter, setAccelerator, updateAdapter, useAdvancedOptions } from './advanced-options';

let recommendation: Promise<boolean> | null = null;

/** Whether WebNN is likely to help here: Intel GPUs on Windows, where it runs on OpenVINO. */
function webnnRecommended(): Promise<boolean> {
  recommendation ??= (async () => {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ info?: { vendor?: string } } | null> } }).gpu;
    const adapter = await gpu?.requestAdapter().catch(() => null);
    return recommendsWebnn({ webnn: hasWebnn(), gpuVendor: (adapter?.info?.vendor ?? '').toLowerCase(), windows: isWindows(navigator.userAgent) });
  })();
  return recommendation;
}

/** Whether the model has anything under Advanced. */
export function hasAdvancedOptions(spec: ImageModelSpec | undefined): boolean {
  return !!spec?.pipeline && spec.pipeline.kind !== 'janus';
}

/**
 * Advanced load options for an image model: the accelerator (WebNN, which uses OpenVINO on Intel GPUs on Windows,
 * or WebGPU) and LoRA adapters. They take effect at the next load.
 */
export function AdvancedOptions({ spec, loaded }: { spec: ImageModelSpec; loaded: boolean }) {
  const { accelerator, adapters } = useAdvancedOptions(spec.id);
  const [recommended, setRecommended] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const webnn = hasWebnn();
  useEffect(() => {
    void webnnRecommended().then(setRecommended);
  }, []);
  const custom = accelerator !== 'auto' || adapters.some((a) => a.enabled);

  return (
    <details className="load-panel__advanced" open={custom || recommended || undefined}>
      <summary>Advanced</summary>
      {loaded && <span className="muted load-panel__note">Changes take effect the next time the model loads (unload it first).</span>}
      <label className="load-panel__field">
        <span>Runs on</span>
        <select value={accelerator} onChange={(e) => setAccelerator(spec.id, e.target.value as Accelerator)}>
          <option value="auto">WebGPU (default)</option>
          <option value="webnn-gpu" disabled={!webnn}>
            WebNN · GPU (OpenVINO on Intel)
          </option>
          <option value="webnn-npu" disabled={!webnn}>
            WebNN · NPU
          </option>
        </select>
      </label>
      <span className="muted load-panel__note">
        {!webnn
          ? 'WebNN (OpenVINO on Intel GPUs and NPUs) isn’t available in this browser. In Chrome or Edge it can be turned on at chrome://flags/#web-machine-learning-neural-network.'
          : `${recommended ? 'This device has an Intel GPU: WebNN · GPU runs the model with OpenVINO, often faster than WebGPU here. ' : ''}WebNN runs the model through the system’s own AI libraries (on Windows, OpenVINO on Intel GPUs and NPUs, DirectML elsewhere). It prepares the model again for each image size, so the first image at a size is slower; parts it can’t run go to the CPU, which is slow.`}
      </span>
      {webnn && accelerator !== 'auto' && spec.precision?.startsWith('q4') && (
        <span className="load-panel__note load-panel__warning">
          {spec.name}’s weights are 4-bit. Some WebNN backends expand them to full precision, which can need several
          times more memory (on macOS it does); if the device slows down or the tab closes, choose WebGPU.
        </span>
      )}
      {spec.lora && (
        <div className="load-panel__adapters">
          <span>LoRA adapters</span>
          {adapters.length === 0 && <span className="muted load-panel__note">None. Add a .safetensors LoRA made for {spec.name}.</span>}
          {adapters.map((adapter) => (
            <div className="load-panel__adapter" key={adapter.id}>
              <label className="load-panel__option">
                <input type="checkbox" checked={adapter.enabled} onChange={(e) => void updateAdapter(adapter, { enabled: e.target.checked })} />
                <span className="load-panel__adapter-name" title={adapter.name}>
                  {adapter.name}
                </span>
              </label>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={adapter.strength}
                aria-label={`Strength of ${adapter.name}`}
                onChange={(e) => void updateAdapter(adapter, { strength: Number(e.target.value) })}
              />
              <span className="muted load-panel__adapter-strength">{adapter.strength.toFixed(2)}</span>
              <button className="button button--ghost button--small" type="button" onClick={() => void removeAdapter(adapter)}>
                Remove
              </button>
            </div>
          ))}
          <div>
            <button className="button button--ghost button--small" type="button" onClick={() => fileInput.current?.click()}>
              Add LoRA…
            </button>
            <input
              ref={fileInput}
              type="file"
              accept=".safetensors"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (!file) return;
                setError(null);
                addAdapter(spec.id, file).catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
              }}
            />
          </div>
          {error && <span className="load-panel__note load-panel__warning">Couldn’t save it: {error}</span>}
        </div>
      )}
    </details>
  );
}
