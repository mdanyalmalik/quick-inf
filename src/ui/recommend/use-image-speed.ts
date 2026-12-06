import { useSyncExternalStore } from 'react';
import { measuredImageSpeed, subscribeImageSpeed, type ImageSpeed } from 'qi-runtime/recommend/image-speed';

/** The last measured speed of an image model here, updated when a generation finishes. */
export function useImageSpeed(modelId: string): ImageSpeed | null {
  return useSyncExternalStore(subscribeImageSpeed, () => measuredImageSpeed(modelId));
}
