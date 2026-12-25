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
const MAX_FRAME_BLOB_ENTRIES = 1800;
const MAX_FRAME_BITMAP_ENTRIES = 240;
const PREFETCH_CONCURRENCY = 6;
const OVERVIEW_STRIDE_MAX_FRAMES = 48;
const WINDOW_PREFETCH_RADIUS = 6;
const FRAME_PACK_MAGIC = [0x46, 0x50, 0x4b, 0x31]; // "FPK1"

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
  private readonly blobs = new Map<string, Blob>();
  private readonly bitmaps = new Map<string, ImageBitmap>();
  private readonly inflightBitmaps = new Map<
    string,
    Promise<ImageBitmap | null>
  >();
  private readonly inflightPacks = new Map<string, Promise<boolean>>();
  private readonly loadedPacks = new Set<string>();
  private readonly packedHighWater = new Map<string, number>();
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
  private readonly maxBlobEntries: number;
  private readonly maxBitmapEntries: number;
  private readonly concurrency: number;

  constructor(
    maxEntries: number = MAX_FRAME_IMAGE_ENTRIES,
    concurrency: number = PREFETCH_CONCURRENCY,
    maxBlobEntries: number = MAX_FRAME_BLOB_ENTRIES,
    maxBitmapEntries: number = MAX_FRAME_BITMAP_ENTRIES,
  ) {
    this.maxEntries = maxEntries;
    this.concurrency = concurrency;
    this.maxBlobEntries = maxBlobEntries;
    this.maxBitmapEntries = maxBitmapEntries;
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

  hasBlob(url: string): boolean {
    return this.blobs.has(url);
  }

  getBitmap(url: string): ImageBitmap | undefined {
    const bitmap = this.bitmaps.get(url);
    if (!bitmap) {
      return undefined;
    }
    this.bitmaps.delete(url);
    this.bitmaps.set(url, bitmap);
    return bitmap;
  }

  decodeBitmap(url: string): Promise<ImageBitmap | null> {
    const cached = this.getBitmap(url);
    if (cached) {
      return Promise.resolve(cached);
    }

    const blob = this.blobs.get(url);
    if (!blob || typeof createImageBitmap !== "function") {
      return Promise.resolve(null);
    }

    const pending = this.inflightBitmaps.get(url);
    if (pending) {
      return pending;
    }

    const promise = createImageBitmap(blob)
      .then((bitmap) => {
        this.putBitmap(url, bitmap);
        return bitmap;
      })
      .catch(() => null)
      .finally(() => {
        this.inflightBitmaps.delete(url);
      });

    this.inflightBitmaps.set(url, promise);
    return promise;
  }

  prefetchBitmapWindow(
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
        const url = urlForFrame(frameTimes[forward]);
        if (this.blobs.has(url) && !this.bitmaps.has(url)) {
          void this.decodeBitmap(url);
        }
      }
      const backward = centerIdx - offset;
      if (backward >= 0) {
        const url = urlForFrame(frameTimes[backward]);
        if (this.blobs.has(url) && !this.bitmaps.has(url)) {
          void this.decodeBitmap(url);
        }
      }
    }
  }

  findNearestBitmap(
    frameTimes: readonly number[],
    centerIdx: number,
    urlForFrame: (ts: number) => string,
    maxOffset: number = 48,
  ): ImageBitmap | undefined {
    const n = frameTimes.length;
    for (let offset = 0; offset <= maxOffset; offset++) {
      const right = centerIdx + offset;
      if (right < n) {
        const bitmap = this.bitmaps.get(urlForFrame(frameTimes[right]));
        if (bitmap) {
          return bitmap;
        }
      }
      if (offset > 0) {
        const left = centerIdx - offset;
        if (left >= 0) {
          const bitmap = this.bitmaps.get(urlForFrame(frameTimes[left]));
          if (bitmap) {
            return bitmap;
          }
        }
      }
    }
    return undefined;
  }

  /**
   * Streams a binary FPK1 frame pack from the backend into the compressed
   * in-memory WebP blob store so random scrub jumps across the current hour
   * decode locally in ~1-2ms with zero per-frame HTTP roundtrips.
   */
  loadPack(
    packUrl: string,
    urlForFrame: (ts: number) => string,
    onFrame?: (ts: number, url: string) => void,
  ): Promise<boolean> {
    if (this.loadedPacks.has(packUrl)) {
      return Promise.resolve(true);
    }

    const pending = this.inflightPacks.get(packUrl);
    if (pending) {
      return pending;
    }

    const promise = (async () => {
      try {
        const response = await fetch(packUrl, { credentials: "same-origin" });
        if (!response.ok) {
          return false;
        }
        const contentType = response.headers.get("content-type") ?? "";
        if (!contentType.includes("application/octet-stream")) {
          return false;
        }

        let stash: Uint8Array = new Uint8Array(0);
        let headerParsed = false;
        let framesParsed = 0;

        const appendChunk = (chunk: Uint8Array) => {
          if (stash.length === 0) {
            stash = chunk;
            return;
          }
          const combined = new Uint8Array(stash.length + chunk.length);
          combined.set(stash, 0);
          combined.set(chunk, stash.length);
          stash = combined;
        };

        const consumeStash = (): boolean => {
          let offset = 0;
          if (!headerParsed) {
            if (stash.length < 8) {
              return true;
            }
            for (let i = 0; i < 4; i++) {
              if (stash[i] !== FRAME_PACK_MAGIC[i]) {
                return false;
              }
            }
            headerParsed = true;
            offset = 8;
          }

          while (stash.length - offset >= 12) {
            const view = new DataView(
              stash.buffer,
              stash.byteOffset + offset,
              12,
            );
            const ts = view.getFloat64(0, true);
            const byteLen = view.getUint32(8, true);
            if (stash.length - offset < 12 + byteLen) {
              break;
            }
            const frameBytes = new Uint8Array(byteLen);
            frameBytes.set(stash.subarray(offset + 12, offset + 12 + byteLen));
            offset += 12 + byteLen;
            const url = urlForFrame(ts);
            this.putBlob(url, new Blob([frameBytes], { type: "image/webp" }));
            framesParsed += 1;
            onFrame?.(ts, url);
          }

          if (offset > 0) {
            stash = stash.subarray(offset);
          }
          return true;
        };

        if (response.body && typeof response.body.getReader === "function") {
          const reader = response.body.getReader();
          for (;;) {
            const { value, done } = await reader.read();
            if (value && value.byteLength > 0) {
              appendChunk(value);
              if (!consumeStash()) {
                await reader.cancel().catch(() => {});
                return false;
              }
            }
            if (done) {
              break;
            }
          }
        } else {
          appendChunk(new Uint8Array(await response.arrayBuffer()));
          if (!consumeStash()) {
            return false;
          }
        }

        if (!headerParsed) {
          return false;
        }
        if (framesParsed > 0) {
          this.loadedPacks.add(packUrl);
        }
        return true;
      } catch {
        return false;
      } finally {
        this.inflightPacks.delete(packUrl);
      }
    })();

    this.inflightPacks.set(packUrl, promise);
    return promise;
  }

  getPackedHighWater(scopeKey: string): number | undefined {
    return this.packedHighWater.get(scopeKey);
  }

  setPackedHighWater(scopeKey: string, ts: number): void {
    const prev = this.packedHighWater.get(scopeKey);
    if (prev === undefined || ts > prev) {
      this.packedHighWater.set(scopeKey, ts);
    }
  }

  get blobCount(): number {
    return this.blobs.size;
  }

  get bitmapCount(): number {
    return this.bitmaps.size;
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
    this.blobs.clear();
    for (const bitmap of this.bitmaps.values()) {
      try {
        bitmap.close();
      } catch {
        // ignore
      }
    }
    this.bitmaps.clear();
    this.loadedPacks.clear();
    this.packedHighWater.clear();
    this.failed.clear();
    this.queue.length = 0;
  }

  private putBlob(url: string, blob: Blob): void {
    if (this.blobs.has(url)) {
      this.blobs.delete(url);
    }
    while (this.blobs.size >= this.maxBlobEntries) {
      const oldestKey = this.blobs.keys().next().value;
      if (!oldestKey) {
        break;
      }
      this.blobs.delete(oldestKey);
    }
    this.blobs.set(url, blob);
  }

  private putBitmap(url: string, bitmap: ImageBitmap): void {
    const existing = this.bitmaps.get(url);
    if (existing) {
      if (existing !== bitmap) {
        try {
          existing.close();
        } catch {
          // ignore
        }
      }
      this.bitmaps.delete(url);
    }
    while (this.bitmaps.size >= this.maxBitmapEntries) {
      const oldestKey = this.bitmaps.keys().next().value;
      if (!oldestKey) {
        break;
      }
      const evicted = this.bitmaps.get(oldestKey);
      this.bitmaps.delete(oldestKey);
      if (evicted) {
        try {
          evicted.close();
        } catch {
          // ignore
        }
      }
    }
    this.bitmaps.set(url, bitmap);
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
