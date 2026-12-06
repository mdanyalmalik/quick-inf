# Quick Inference

Private AI chat and image generation that runs entirely in the browser: models download once to the device and run
on its GPU with WebGPU (or the CPU), with no server or account. Live at https://quickinf.com.

## Development

The runtime (loading and running models, the model catalogue, tokenizers) is its own repository,
[qi-runtime](https://github.com/mdanyalmalik/qi-runtime). `package.json` pins a commit of it for production builds; when
it is checked out next to this repository (`../runtime`), `npm install` links that checkout instead
(`tools/runtime/link.mjs`; `QI_RUNTIME_LOCAL=0` keeps the pinned copy), so runtime changes show up at once.

```sh
npm install        # also links ../runtime and installs our ONNX Runtime Web build (see below)
npm run dev        # https://localhost:5173 (HTTPS and cross-origin isolation, as in production)
npm test           # the website's tests (vitest; qi-runtime has its own)
npm run build      # type-check and production build into dist/
```

Development pages, served by the dev server only:

- `diagnostics.html?model=<id>` checks a model against reference outputs from ONNX Runtime's CPU backend
  (qi-runtime's `tools/reference/make_fixtures.py`).
- `bench.html?model=<id>` measures decoding and prompt speed; `tools/bench/bench.mjs` drives it in Chrome.
- `?sim=…` on the app simulates other devices and features (qi-runtime's `src/device/simulation.ts`), e.g. `?sim=stream` for
  expert streaming.

The dev server serves model files from qi-runtime's `tools/reference/.cache` when they're there (its
`tools/reference/fetch_model.py` and `cache_model.py`), and from Hugging Face otherwise.

## Layout

- `src/ui/` the React UI; `src/conversations/` chats and their storage; `src/store/` the app's other records and
  clearing storage.
- `src/diagnostics/` and the `*.html` pages besides `index.html`: development pages (diagnostics, benches, kernel
  and op checks, the phone suite); `tools/bench/`, `tools/phone/` drive them.
- Everything about models (catalogue, runtime, tokenizers, recommendations, exporters) is in qi-runtime.

## ONNX Runtime

The app runs ONNX Runtime Web 1.30 with a few patches of ours (faster kernels), built from
https://github.com/mdanyalmalik/onnxruntime-web-kernels. `npm install` runs qi-runtime's scripts on this project's
onnxruntime-web (a peer dependency of qi-runtime): they patch it and download the release pinned in qi-runtime's
`tools/ort/release.json` over the npm package's WebGPU binaries, checking each file's SHA-256 (`QI_STOCK_ORT=1` keeps
npm's). Its licence and notices are served at `/third-party/onnxruntime-web/`.

## Licence

Quick Inference is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, change
and share it for any noncommercial purpose (personal use, research, hobby projects, and use by charities,
educational, research and public institutions). Commercial use needs a separate licence: ask the author.

Third-party code keeps its own licence: the npm dependencies theirs, ONNX Runtime Web MIT (notices in
`public/third-party/onnxruntime-web/`). The models are not part of this repository; each is downloaded from its own
repository under its own licence, which the app shows.
