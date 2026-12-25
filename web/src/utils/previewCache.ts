/**
 * High-speed preview caches for zero-latency timeline scrubbing without
 * any quality loss.
 *
 * 1. PreviewBlobCache: downloads hourly preview MP4s (~0.5-5MB each) once into
 *    local Blob Object URLs and prefetches adjacent hours, eliminating HTTP
 *    Range + nginx auth_request roundtrips on every scrub seek.
 * 2. PreviewBitmapCache: LRU cache of off-main-thread decoded ImageBitmaps so
 *    re-scrubbed timestamps paint onto canvas in <0.2ms with zero decode cost.
 * 3. PreviewFrameImageCache: O(log N) binary-search lookup + bounded-concurrency
 *    strided overview & sliding-window prefetcher for current-hour WebP frames.
 */

const MAX_BLOB_ENTRIES = 8;
const MAX_BITMAP_ENTRIES = 160;
const MAX_FRAME_IMAGE_ENTRIES = 240;
const PREFETCH_CONCURRENCY = 6;
const OVERVIEW_STRIDE_MAX_FRAMES = 48;
const WINDOW_PREFETCH_RADIUS = 6;

export class PreviewBlobCache {
  private readonly urls = new Map<string, string>();
  private readonly inflight = new Map<string, Promise<string>>();
  private readonly maxEntries: number;

  constructor(maxEntries: number = MAX_BLOB_ENTRIES) {
    this.maxEntries = maxEntries;
  }

  get(src: string): string | undefined {
    const existing = this.urls.get(src);
    if (!existing) {
      return undefined;
    }
    // Refresh MRU order
    this.urls.delete(src);
    this.urls.set(src, existing);
    return existing;
  }

  async load(src: string): Promise<string> {
    const cached = this.get(src);
    if (cached) {
      return cached;
    }

    const pending = this.inflight.get(src);
    if (pending) {
      return pending;
    }

    const promise = (async () => {
      try {
        const response = await fetch(src, { credentials: "same-origin" });
        if (!response.ok) {
          return src;
        }
        const contentType = response.headers.get("content-type") ?? "";
        if (
          contentType &&
          !contentType.startsWith("video/") &&
          !contentType.includes("octet-stream")
        ) {
          return src;
        }
        const blob = await response.blob();
        const objectUrl = URL.createObjectURL(blob);
        this.put(src, objectUrl);
        return objectUrl;
      } catch {
        return src;
      } finally {
        this.inflight.delete(src);
      }
    })();

    this.inflight.set(src, promise);
    return promise;
  }

  prefetch(srcs: string[]): void {
    for (const src of srcs) {
      if (!src || this.urls.has(src) || this.inflight.has(src)) {
        continue;
      }
      void this.load(src);
    }
  }

  clear(): void {
    for (const objectUrl of this.urls.values()) {
      try {
        URL.revokeObjectURL(objectUrl);
      } catch {
        // ignore
      }
    }
    this.urls.clear();
  }

  get size(): number {
    return this.urls.size;
  }

  private put(src: string, objectUrl: string): void {
    if (this.urls.has(src)) {
      const old = this.urls.get(src);
      if (old && old !== objectUrl) {
        try {
          URL.revokeObjectURL(old);
        } catch {
          // ignore
        }
      }
      this.urls.delete(src);
    }

    while (this.urls.size >= this.maxEntries) {
      const oldestKey = this.urls.keys().next().value;
      if (!oldestKey) {
        break;
      }
      const evicted = this.urls.get(oldestKey);
      this.urls.delete(oldestKey);
      if (evicted) {
        try {
          URL.revokeObjectURL(evicted);
        } catch {
          // ignore
        }
      }
    }

    this.urls.set(src, objectUrl);
  }
}

type BitmapEntry = {
  camera: string;
  ts: number;
  bitmap: ImageBitmap;
};

export class PreviewBitmapCache {
  private readonly entries = new Map<string, BitmapEntry>();
  private readonly maxEntries: number;

  constructor(maxEntries: number = MAX_BITMAP_ENTRIES) {
    this.maxEntries = maxEntries;
  }

  private static key(camera: string, tsBucket: number): string {
    return `${camera}|${tsBucket}`;
  }

  get(camera: string, tsBucket: number): ImageBitmap | undefined {
    const key = PreviewBitmapCache.key(camera, tsBucket);
    const entry = this.entries.get(key);
    if (!entry) {
      return undefined;
    }
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.bitmap;
  }

  findNearest(
    camera: string,
    ts: number,
    maxDeltaSeconds: number = 3,
  ): ImageBitmap | undefined {
    let best: BitmapEntry | undefined;
    let bestDiff = maxDeltaSeconds;

    for (const entry of this.entries.values()) {
      if (entry.camera !== camera) {
        continue;
      }
      const diff = Math.abs(entry.ts - ts);
      if (diff <= bestDiff) {
        bestDiff = diff;
        best = entry;
      }
    }

    return best?.bitmap;
  }

  set(camera: string, tsBucket: number, bitmap: ImageBitmap): void {
    const key = PreviewBitmapCache.key(camera, tsBucket);
    const existing = this.entries.get(key);
    if (existing) {
      if (existing.bitmap !== bitmap) {
        try {
          existing.bitmap.close();
        } catch {
          // ignore
        }
      }
      this.entries.delete(key);
    }

    while (this.entries.size >= this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (!oldestKey) {
        break;
      }
      const evicted = this.entries.get(oldestKey);
      this.entries.delete(oldestKey);
      if (evicted) {
        try {
          evicted.bitmap.close();
        } catch {
          // ignore
        }
      }
    }

    this.entries.set(key, { camera, ts: tsBucket, bitmap });
  }

  clear(): void {
    for (const entry of this.entries.values()) {
      try {
        entry.bitmap.close();
      } catch {
        // ignore
      }
    }
    this.entries.clear();
  }

  get size(): number {
    return this.entries.size;
  }
}

/**
 * Binary search for the first timestamp >= target in a sorted ascending array.
 * Falls back to the last frame when target exceeds the newest frame.
 * Returns -1 for an empty array.
 */
export function findNearestFrameIndex(
  frameTimes: readonly number[],
  target: number,
): number {
  const n = frameTimes.length;
  if (n === 0) {
    return -1;
  }

  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frameTimes[mid] < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  // Pick whichever of frameTimes[lo] or frameTimes[lo - 1] is closer
  if (
    lo > 0 &&
    Math.abs(frameTimes[lo - 1] - target) < Math.abs(frameTimes[lo] - target)
  ) {
    return lo - 1;
  }

  return lo;
}

export class PreviewFrameImageCache {
  private readonly loaded = new Map<string, HTMLImageElement>();
  private readonly failed = new Set<string>();
  private readonly inflight = new Map<
    string,
    Promise<HTMLImageElement | null>
  >();
  private readonly queue: Array<{
    url: string;
    priority: boolean;
    resolve: (img: HTMLImageElement | null) => void;
  }> = [];
  private activeLoads = 0;
  private readonly maxEntries: number;
  private readonly concurrency: number;

  constructor(
    maxEntries: number = MAX_FRAME_IMAGE_ENTRIES,
    concurrency: number = PREFETCH_CONCURRENCY,
  ) {
    this.maxEntries = maxEntries;
    this.concurrency = concurrency;
  }

  get(url: string): HTMLImageElement | undefined {
    const img = this.loaded.get(url);
    if (!img) {
      return undefined;
    }
    this.loaded.delete(url);
    this.loaded.set(url, img);
    return img;
  }

  isFailed(url: string): boolean {
    return this.failed.has(url);
  }

  load(
    url: string,
    priority: boolean = false,
  ): Promise<HTMLImageElement | null> {
    const cached = this.get(url);
    if (cached) {
      return Promise.resolve(cached);
    }
    if (this.failed.has(url)) {
      return Promise.resolve(null);
    }

    const pending = this.inflight.get(url);
    if (pending) {
      if (priority) {
        const queuedIdx = this.queue.findIndex((item) => item.url === url);
        if (queuedIdx > 0) {
          const [item] = this.queue.splice(queuedIdx, 1);
          item.priority = true;
          this.queue.unshift(item);
        }
      }
      return pending;
    }

    const promise = new Promise<HTMLImageElement | null>((resolve) => {
      const task = { url, priority, resolve };
      if (priority) {
        this.queue.unshift(task);
      } else {
        this.queue.push(task);
      }
      this.pump();
    });

    this.inflight.set(url, promise);
    return promise;
  }

  prefetchWindow(
    frameTimes: readonly number[],
    centerIdx: number,
    urlForFrame: (ts: number) => string,
    radius: number = WINDOW_PREFETCH_RADIUS,
  ): void {
    const n = frameTimes.length;
    if (n === 0 || centerIdx < 0) {
      return;
    }

    for (let offset = 1; offset <= radius; offset++) {
      const forward = centerIdx + offset;
      if (forward < n) {
        void this.load(urlForFrame(frameTimes[forward]), false);
      }
      const backward = centerIdx - offset;
      if (backward >= 0) {
        void this.load(urlForFrame(frameTimes[backward]), false);
      }
    }
  }

  prefetchOverview(
    frameTimes: readonly number[],
    urlForFrame: (ts: number) => string,
    maxFrames: number = OVERVIEW_STRIDE_MAX_FRAMES,
  ): void {
    const n = frameTimes.length;
    if (n === 0) {
      return;
    }

    const step = Math.max(1, Math.ceil(n / maxFrames));
    for (let i = 0; i < n; i += step) {
      void this.load(urlForFrame(frameTimes[i]), false);
    }
    if ((n - 1) % step !== 0) {
      void this.load(urlForFrame(frameTimes[n - 1]), false);
    }
  }

  findNearestLoaded(
    frameTimes: readonly number[],
    centerIdx: number,
    urlForFrame: (ts: number) => string,
    maxOffset: number = 30,
  ): { url: string; img: HTMLImageElement } | undefined {
    const n = frameTimes.length;
    for (let offset = 0; offset <= maxOffset; offset++) {
      const right = centerIdx + offset;
      if (right < n) {
        const url = urlForFrame(frameTimes[right]);
        const img = this.loaded.get(url);
        if (img) {
          return { url, img };
        }
      }
      if (offset > 0) {
        const left = centerIdx - offset;
        if (left >= 0) {
          const url = urlForFrame(frameTimes[left]);
          const img = this.loaded.get(url);
          if (img) {
            return { url, img };
          }
        }
      }
    }
    return undefined;
  }

  get size(): number {
    return this.loaded.size;
  }

  clear(): void {
    this.loaded.clear();
    this.failed.clear();
    this.queue.length = 0;
  }

  private pump(): void {
    while (this.activeLoads < this.concurrency && this.queue.length > 0) {
      const task = this.queue.shift()!;
      this.activeLoads += 1;

      const img = new Image();
      img.decoding = "async";

      const done = (result: HTMLImageElement | null) => {
        this.activeLoads -= 1;
        this.inflight.delete(task.url);
        if (result) {
          this.put(task.url, result);
        } else {
          this.failed.add(task.url);
        }
        task.resolve(result);
        this.pump();
      };

      img.onload = () => {
        if (typeof img.decode === "function") {
          img
            .decode()
            .then(() => done(img))
            .catch(() => done(img));
        } else {
          done(img);
        }
      };
      img.onerror = () => done(null);
      img.src = task.url;
    }
  }

  private put(url: string, img: HTMLImageElement): void {
    if (this.loaded.has(url)) {
      this.loaded.delete(url);
    }
    while (this.loaded.size >= this.maxEntries) {
      const oldestKey = this.loaded.keys().next().value;
      if (!oldestKey) {
        break;
      }
      this.loaded.delete(oldestKey);
    }
    this.loaded.set(url, img);
  }
}

export const previewBlobCache = new PreviewBlobCache();
export const previewBitmapCache = new PreviewBitmapCache();
export const previewFrameImageCache = new PreviewFrameImageCache();
