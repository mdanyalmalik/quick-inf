import { Analytics } from '@vercel/analytics/react';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { getRuntimeClient } from 'qi-runtime/runtime/client';
import { currentBudget, fittedContext, memoryEvidence, trackMemoryEvidence } from 'qi-runtime/recommend/memory-evidence';
import { App } from './ui/App';
import { ErrorBoundary } from './ui/common/ErrorBoundary';
import './ui/styles.css';

trackMemoryEvidence(getRuntimeClient());

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
    {/* Vercel Web Analytics: page views only, no cookies. */}
    <Analytics />
  </StrictMode>,
);

if (import.meta.env.DEV) {
  // Lets scripted tests (and the console) simulate runtime failures.
  const client = getRuntimeClient();
  Object.assign(window, { __quickInf: { fault: client.debugFault.bind(client), client, evidence: memoryEvidence, currentBudget, fittedContext } });
}
