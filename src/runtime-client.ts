// The website's runtime client. Every page (the app and the diagnostics pages) gets it from here, so all use the
// same database and model folder: the ones the website has always used, where visitors' downloads already are.

import { getRuntimeClient as sharedClient, type RuntimeClient } from 'qi-runtime/runtime/client';
import type { RuntimeOptions } from 'qi-runtime/runtime/options';

const BASE = import.meta.env.BASE_URL;

export const WEBSITE_RUNTIME_OPTIONS: RuntimeOptions = {
  database: 'quick-inf',
  modelsFolder: 'models',
  // Android Chrome downloads in the background through public/background-download-sw.js.
  backgroundDownloads: { serviceWorkerUrl: `${BASE}background-download-sw.js`, scope: BASE, iconUrl: `${BASE}apple-touch-icon.png` },
};

export function getRuntimeClient(): RuntimeClient {
  return sharedClient(WEBSITE_RUNTIME_OPTIONS);
}
