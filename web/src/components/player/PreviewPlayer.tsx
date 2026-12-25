import {
  MutableRefObject,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import useSWR from "swr";
import { FrigateConfig } from "@/types/frigateConfig";
import { Preview } from "@/types/preview";
import { PreviewPlayback } from "@/types/playback";
import { isCurrentOrPreviousHour } from "@/utils/dateUtil";
import { baseUrl } from "@/api/baseUrl";
import { isAndroid, isChrome } from "react-device-detect";
import { TimeRange } from "@/types/timeline";
import { Skeleton } from "../ui/skeleton";
import { cn } from "@/lib/utils";
import {
  getPreviewForTimeRange,
  usePreviewForTimeRange,
} from "@/hooks/use-camera-previews";
import { useTranslation } from "react-i18next";
import { useCameraFriendlyName } from "@/hooks/use-camera-friendly-name";
import { PreviewController } from "./PreviewController";
import {
  findNearestFrameIndex,
  previewBitmapCache,
  previewBlobCache,
  previewFrameImageCache,
} from "@/utils/previewCache";

const SEEK_WATCHDOG_MS = 400;
const FAST_SEEK_SETTLE_MS = 45;
const MIN_SEEK_DELTA_S = 0.05;

type PreviewPlayerProps = {
  previewRef?: (ref: HTMLDivElement | null) => void;
  className?: string;
  camera: string;
  timeRange: TimeRange;
  cameraPreviews: Preview[];
  startTime?: number;
  isScrubbing: boolean;
  forceAspect?: number;
  isVisible?: boolean;
  onControllerReady: (controller: PreviewController) => void;
  onClick?: () => void;
};
export default function PreviewPlayer({
  previewRef,
  className,
  camera,
  timeRange,
  cameraPreviews,
  startTime,
  isScrubbing,
  isVisible = true,
  onControllerReady,
  onClick,
}: PreviewPlayerProps) {
  const { t } = useTranslation(["components/player"]);
  const [currentHourFrame, setCurrentHourFrame] = useState<string>();
  const currentPreview = usePreviewForTimeRange(
    cameraPreviews,
    camera,
    timeRange,
  );

  if (currentPreview) {
    return (
      <PreviewVideoPlayer
        visibilityRef={previewRef}
        className={className}
        camera={camera}
        timeRange={timeRange}
        cameraPreviews={cameraPreviews}
        initialPreview={currentPreview}
        startTime={startTime}
        isScrubbing={isScrubbing}
        isVisible={isVisible}
        currentHourFrame={currentHourFrame}
        onControllerReady={onControllerReady}
        onClick={onClick}
        setCurrentHourFrame={setCurrentHourFrame}
      />
    );
  }

  if (isCurrentOrPreviousHour(timeRange.before)) {
    return (
      <PreviewFramesPlayer
        className={className}
        camera={camera}
        timeRange={timeRange}
        startTime={startTime}
        onControllerReady={onControllerReady}
        onClick={onClick}
        setCurrentHourFrame={setCurrentHourFrame}
      />
    );
  }

  return (
    <div
      className={cn(
        "flex size-full items-center justify-center rounded-lg bg-background_alt text-primary md:rounded-2xl",
        className,
      )}
    >
      {t("noPreviewFound")}
    </div>
  );
}

type PreviewVideoPlayerProps = {
  visibilityRef?: (ref: HTMLDivElement | null) => void;
  className?: string;
  camera: string;
  timeRange: TimeRange;
  cameraPreviews: Preview[];
  initialPreview?: Preview;
  startTime?: number;
  isScrubbing: boolean;
  isVisible: boolean;
  currentHourFrame?: string;
  onControllerReady: (controller: PreviewVideoController) => void;
  onClick?: () => void;
  setCurrentHourFrame: (src: string | undefined) => void;
};
function PreviewVideoPlayer({
  visibilityRef,
  className,
  camera,
  timeRange,
  cameraPreviews,
  initialPreview,
  startTime,
  isScrubbing,
  isVisible,
  currentHourFrame,
  onControllerReady,
  onClick,
  setCurrentHourFrame,
}: PreviewVideoPlayerProps) {
  const { t } = useTranslation(["components/player"]);
  const { data: config } = useSWR<FrigateConfig>("config");

  const cameraName = useCameraFriendlyName(camera);
  // controlling playback

  const previewRef = useRef<HTMLVideoElement | null>(null);
  const holdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const controller = useMemo(() => {
    if (!config || !previewRef.current) {
      return undefined;
    }

    return new PreviewVideoController(camera, previewRef, holdCanvasRef);
    // we only care when preview is ready
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera, config, previewRef.current]);

  useEffect(() => {
    if (!controller) {
      return;
    }

    onControllerReady(controller);

    return () => {
      controller.dispose();
    };
    // we only want to fire once when players are ready
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller]);

  useEffect(() => {
    if (!controller) {
      return;
    }

    controller.scrubbing = isScrubbing;
  }, [controller, isScrubbing]);

  // initial state

  const [firstLoad, setFirstLoad] = useState(true);

  useEffect(() => {
    if (cameraPreviews && cameraPreviews.length > 0) {
      setFirstLoad(false);
    }
  }, [cameraPreviews]);

  const [currentPreview, setCurrentPreview] = useState(initialPreview);

  // Proactively prefetch current and adjacent hour preview MP4s into local Blob
  // Object URLs so scrubbing never waits on HTTP Range or auth_request roundtrips.
  useEffect(() => {
    if (!isVisible || !currentPreview || !cameraPreviews.length) {
      return;
    }

    const camPreviews = cameraPreviews.filter((p) => p.camera === camera);
    const idx = camPreviews.findIndex((p) => p.src === currentPreview.src);
    const urlsToPrefetch: string[] = [];

    const toUrl = (preview: Preview) => `${baseUrl}${preview.src.substring(1)}`;
    urlsToPrefetch.push(toUrl(currentPreview));
    if (idx > 0) {
      urlsToPrefetch.push(toUrl(camPreviews[idx - 1]));
    }
    if (idx >= 0 && idx < camPreviews.length - 1) {
      urlsToPrefetch.push(toUrl(camPreviews[idx + 1]));
    }

    previewBlobCache.prefetch(urlsToPrefetch);
  }, [camera, cameraPreviews, currentPreview, isVisible]);

  // Keep <video> wired to the in-memory Blob URL whenever available for the
  // active preview, falling back to the child <source> element otherwise.
  useEffect(() => {
    const video = previewRef.current;
    if (!video || !currentPreview || !isVisible) {
      return;
    }

    const originalUrl = `${baseUrl}${currentPreview.src.substring(1)}`;
    const cachedBlobUrl = previewBlobCache.get(originalUrl);

    if (cachedBlobUrl) {
      if (video.getAttribute("src") !== cachedBlobUrl) {
        video.src = cachedBlobUrl;
        video.load();
      }
      return;
    }

    if (video.hasAttribute("src")) {
      video.removeAttribute("src");
    }
    video.load();
  }, [currentPreview, isVisible]);

  const onPreviewSeeked = useCallback(() => {
    if (!controller) {
      return;
    }

    if (currentHourFrame) {
      setCurrentHourFrame(undefined);
    }

    if (isAndroid && isChrome) {
      // android/chrome glitches when setting currentTime at the same time as onSeeked
      setTimeout(() => controller.finishedSeeking(), 25);
    } else {
      controller.finishedSeeking();
    }
    // we only want to update on controller change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller]);

  const paintHoldFrame = useCallback((video: HTMLVideoElement | null) => {
    const canvas = holdCanvasRef.current;
    if (
      !canvas ||
      !video ||
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return;
    }

    if (
      canvas.width !== video.videoWidth ||
      canvas.height !== video.videoHeight
    ) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.style.opacity = "1";
    }
  }, []);

  const changeSource = useCallback(
    (newPreview: Preview | undefined, video: HTMLVideoElement | null) => {
      if (!newPreview || !video) {
        setCurrentPreview(newPreview);
        return;
      }

      // Draw directly onto the hold canvas in <0.2ms instead of encoding a
      // WebP data URL or waiting on a 1000ms changeover timeout.
      paintHoldFrame(video);
      setCurrentPreview(newPreview);
    },
    [paintHoldFrame],
  );

  useEffect(() => {
    if (!controller) {
      return;
    }

    const preview = getPreviewForTimeRange(cameraPreviews, camera, timeRange);

    if (preview != currentPreview) {
      controller.newPreviewLoaded = false;
      changeSource(preview, previewRef.current);
    }

    controller.newPlayback({
      preview,
      timeRange,
    });

    // we only want this to change when recordings update
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller, timeRange, changeSource]);

  return (
    <div
      ref={visibilityRef}
      className={cn(
        "relative flex w-full justify-center overflow-hidden rounded-lg bg-black md:rounded-2xl",
        onClick && "cursor-pointer",
        className,
      )}
      data-camera={camera}
      onClick={onClick}
    >
      {currentHourFrame && (
        <img
          className="absolute size-full object-contain"
          src={currentHourFrame}
        />
      )}
      {isVisible && (
        <video
          ref={previewRef}
          className="absolute size-full"
          preload="auto"
          autoPlay
          playsInline
          muted
          disableRemotePlayback
          disablePictureInPicture
          onSeeked={onPreviewSeeked}
          onError={() => controller?.handleSeekError()}
          onLoadedData={() => {
            if (firstLoad) {
              setFirstLoad(false);
            }

            if (controller) {
              controller.previewReady();
            } else {
              previewRef.current?.pause();
            }

            if (previewRef.current && startTime && currentPreview) {
              const target = Math.max(0, startTime - currentPreview.start);
              if (Math.abs(previewRef.current.currentTime - target) > 0.1) {
                previewRef.current.currentTime = target;
              }
            }
          }}
        >
          {currentPreview != undefined && (
            <source
              src={`${baseUrl}${currentPreview.src.substring(1)}`}
              type={currentPreview.type}
            />
          )}
        </video>
      )}
      <canvas
        ref={holdCanvasRef}
        className="pointer-events-none absolute size-full object-contain opacity-0"
      />
      {cameraPreviews && !currentPreview && (
        <div className="absolute inset-0 flex items-center justify-center rounded-lg bg-background_alt text-primary dark:bg-black md:rounded-2xl">
          {t("noPreviewFoundFor", { cameraName: cameraName })}
        </div>
      )}
      {firstLoad && (
        <Skeleton className="absolute aspect-video size-full rounded-lg md:rounded-2xl" />
      )}
    </div>
  );
}

class PreviewVideoController extends PreviewController {
  // main state
  private previewRef: MutableRefObject<HTMLVideoElement | null>;
  private holdCanvasRef: MutableRefObject<HTMLCanvasElement | null>;
  private timeRange: TimeRange | undefined = undefined;

  // preview
  private preview: Preview | undefined = undefined;
  private timeToSeek: number | undefined = undefined;
  private seekWatchdog: ReturnType<typeof setTimeout> | undefined = undefined;
  private settleTimer: ReturnType<typeof setTimeout> | undefined = undefined;
  public scrubbing = false;
  public newPreviewLoaded = true;
  private seeking = false;

  constructor(
    camera: string,
    previewRef: MutableRefObject<HTMLVideoElement | null>,
    holdCanvasRef: MutableRefObject<HTMLCanvasElement | null>,
  ) {
    super(camera);
    this.previewRef = previewRef;
    this.holdCanvasRef = holdCanvasRef;
  }

  newPlayback(newPlayback: PreviewPlayback) {
    this.preview = newPlayback.preview;
    this.seeking = false;
    this.clearTimers();
    this.timeRange = newPlayback.timeRange;
  }

  dispose() {
    this.clearTimers();
  }

  handleSeekError() {
    this.clearWatchdog();
    this.seeking = false;
    this.timeToSeek = undefined;
  }

  private clearWatchdog() {
    if (this.seekWatchdog !== undefined) {
      clearTimeout(this.seekWatchdog);
      this.seekWatchdog = undefined;
    }
  }

  private clearTimers() {
    this.clearWatchdog();
    if (this.settleTimer !== undefined) {
      clearTimeout(this.settleTimer);
      this.settleTimer = undefined;
    }
  }

  private paintBitmap(bitmap: ImageBitmap) {
    const canvas = this.holdCanvasRef.current;
    if (!canvas) {
      return;
    }
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
    }
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      canvas.style.opacity = "1";
    }
  }

  private hideHoldCanvas() {
    const canvas = this.holdCanvasRef.current;
    if (canvas && canvas.style.opacity !== "0") {
      canvas.style.opacity = "0";
    }
  }

  private applySeek(seekTime: number, allowFastSeek: boolean) {
    const video = this.previewRef.current;
    if (!video) {
      return;
    }

    this.seeking = true;
    this.clearWatchdog();
    this.seekWatchdog = setTimeout(() => {
      this.seeking = false;
      if (this.timeToSeek !== undefined) {
        const queued = this.timeToSeek;
        this.timeToSeek = undefined;
        this.applySeek(queued, false);
      }
    }, SEEK_WATCHDOG_MS);

    if (
      allowFastSeek &&
      this.scrubbing &&
      typeof video.fastSeek === "function"
    ) {
      video.fastSeek(seekTime);
      if (this.settleTimer !== undefined) {
        clearTimeout(this.settleTimer);
      }
      this.settleTimer = setTimeout(() => {
        this.settleTimer = undefined;
        if (!this.previewRef.current) {
          return;
        }
        if (
          Math.abs(this.previewRef.current.currentTime - seekTime) >=
          MIN_SEEK_DELTA_S
        ) {
          if (this.seeking) {
            this.timeToSeek = seekTime;
          } else {
            this.applySeek(seekTime, false);
          }
        }
      }, FAST_SEEK_SETTLE_MS);
    } else {
      video.currentTime = seekTime;
    }
  }

  override scrubToTimestamp(time: number): boolean {
    if (
      !this.newPreviewLoaded ||
      !this.previewRef.current ||
      !this.preview ||
      !this.timeRange
    ) {
      return false;
    }

    if (time < this.preview.start || time > this.preview.end) {
      return false;
    }

    // Paint cached decoded frame immediately (<0.2ms) when re-scrubbing
    const tsBucket = Math.round(time);
    const cachedBitmap =
      previewBitmapCache.get(this.camera, tsBucket) ??
      previewBitmapCache.findNearest(this.camera, tsBucket, 2);
    if (cachedBitmap) {
      this.paintBitmap(cachedBitmap);
    }

    const seekTime = Math.max(0, time - this.preview.start);

    if (
      Math.abs(this.previewRef.current.currentTime - seekTime) <
        MIN_SEEK_DELTA_S &&
      !this.seeking
    ) {
      this.hideHoldCanvas();
      return true;
    }

    if (this.seeking) {
      this.timeToSeek = seekTime;
    } else {
      this.applySeek(seekTime, true);
    }

    return true;
  }

  override finishedSeeking() {
    this.clearWatchdog();

    const video = this.previewRef.current;
    if (!video || !this.preview) {
      this.seeking = false;
      return;
    }

    this.hideHoldCanvas();

    // Asynchronously snapshot the decoded frame into the LRU ImageBitmap cache
    if (
      typeof createImageBitmap === "function" &&
      video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
      video.videoWidth > 0 &&
      video.videoHeight > 0
    ) {
      const tsBucket = Math.round(this.preview.start + video.currentTime);
      const camera = this.camera;
      if (!previewBitmapCache.get(camera, tsBucket)) {
        createImageBitmap(video)
          .then((bitmap) => {
            previewBitmapCache.set(camera, tsBucket, bitmap);
          })
          .catch(() => {
            // ignore transient decode errors
          });
      }
    }

    if (this.timeToSeek !== undefined) {
      const nextTarget = this.timeToSeek;
      this.timeToSeek = undefined;

      if (Math.abs(nextTarget - video.currentTime) >= MIN_SEEK_DELTA_S) {
        this.applySeek(nextTarget, true);
      } else {
        this.seeking = false;
      }
    } else {
      this.seeking = false;
    }
  }

  override setNewPreviewStartTime(time: number) {
    if (this.preview) {
      this.timeToSeek = Math.max(0, time - this.preview.start);
    }
  }

  previewReady() {
    this.newPreviewLoaded = true;
    this.seeking = false;
    this.clearWatchdog();
    this.previewRef.current?.pause();
    this.hideHoldCanvas();

    if (this.timeToSeek !== undefined) {
      this.finishedSeeking();
    }
  }
}

type PreviewFramesPlayerProps = {
  className?: string;
  camera: string;
  timeRange: TimeRange;
  startTime?: number;
  onControllerReady: (controller: PreviewController) => void;
  onClick?: () => void;
  setCurrentHourFrame: (src: string) => void;
};
function PreviewFramesPlayer({
  className,
  camera,
  timeRange,
  startTime,
  setCurrentHourFrame,
  onControllerReady,
  onClick,
}: PreviewFramesPlayerProps) {
  const { t } = useTranslation(["components/player"]);

  const cameraName = useCameraFriendlyName(camera);
  // frames data

  const { data: previewFrames } = useSWR<string[]>(
    `preview/${camera}/start/${Math.floor(timeRange.after)}/end/${Math.ceil(
      timeRange.before,
    )}/frames`,
    { revalidateOnFocus: false },
  );
  const frameTimes = useMemo(() => {
    if (!previewFrames) {
      return undefined;
    }

    return previewFrames.map((frame) =>
      // @ts-expect-error we know this item will exist
      parseFloat(frame.split("-").at(-1).slice(undefined, -5)),
    );
  }, [previewFrames]);

  const hourStart = Math.floor(timeRange.after);

  // Stream the current hour's raw WebP frames in a single binary pack into RAM
  // so long random scrub jumps decode locally (~1-2ms) without per-frame HTTP
  // roundtrips. On subsequent SWR updates for the same camera/hour, only fetch
  // the delta range beyond the highest packed timestamp.
  useEffect(() => {
    if (!frameTimes || frameTimes.length === 0) {
      return;
    }

    const scopeKey = `${camera}|${hourStart}`;
    const lastTs = frameTimes[frameTimes.length - 1];
    const highWater = previewFrameImageCache.getPackedHighWater(scopeKey);
    if (highWater !== undefined && lastTs <= highWater) {
      return;
    }

    const startTs =
      highWater === undefined
        ? frameTimes[0]
        : frameTimes.find((ts) => ts > highWater);
    if (startTs === undefined) {
      return;
    }

    const urlForFrame = (ts: number) =>
      `${baseUrl}api/preview/preview_${camera}-${ts}.webp/thumbnail.webp`;
    const packUrl = `${baseUrl}api/preview/${camera}/start/${startTs}/end/${lastTs}/frame_pack`;

    void previewFrameImageCache.loadPack(packUrl, urlForFrame).then((ok) => {
      if (ok) {
        previewFrameImageCache.setPackedHighWater(scopeKey, lastTs);
      } else if (highWater === undefined) {
        previewFrameImageCache.prefetchOverview(frameTimes, urlForFrame);
      }
    });
  }, [camera, frameTimes, hourStart]);

  // controlling frames

  const imgRef = useRef<HTMLImageElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [firstLoad, setFirstLoad] = useState(true);
  const handleFrameReady = useCallback(() => {
    setFirstLoad(false);
  }, []);

  // Clear the canvas overlay whenever camera changes so a prior camera's frame
  // never lingers on top of the <img> element.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas && canvas.style.opacity !== "0") {
      canvas.style.opacity = "0";
    }
  }, [camera]);

  const controller = useMemo(() => {
    if (!frameTimes || !imgRef.current) {
      return undefined;
    }

    return new PreviewFramesController(
      camera,
      imgRef,
      canvasRef,
      frameTimes,
      setCurrentHourFrame,
      handleFrameReady,
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imgRef, frameTimes, imgRef.current]);

  // initial state

  useEffect(() => {
    if (previewFrames != undefined && previewFrames.length == 0) {
      setFirstLoad(false);
      const canvas = canvasRef.current;
      if (canvas && canvas.style.opacity !== "0") {
        canvas.style.opacity = "0";
      }
    }
  }, [previewFrames]);

  useEffect(() => {
    if (!controller) {
      return;
    }

    onControllerReady(controller);

    // we only want to fire once when players are ready
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller]);

  const onImageLoaded = useCallback(() => {
    setFirstLoad(false);

    if (!controller) {
      return;
    }

    controller.finishedSeeking();
  }, [controller]);

  const onImageError = useCallback(() => {
    setFirstLoad(false);
    controller?.finishedSeeking();
  }, [controller]);

  useEffect(() => {
    if (!controller) {
      return;
    }

    if (!startTime) {
      controller.scrubToTimestamp(frameTimes?.at(-1) ?? timeRange.after);
    } else {
      controller.scrubToTimestamp(startTime);
    }
    // we only want to calculate this once
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller]);

  return (
    <div
      className={cn(
        "relative flex w-full justify-center",
        className,
        onClick && "cursor-pointer",
      )}
      onClick={onClick}
    >
      <img
        ref={imgRef}
        className={`size-full rounded-lg bg-black object-contain md:rounded-2xl`}
        decoding="async"
        onLoad={onImageLoaded}
        onError={onImageError}
      />
      <canvas
        ref={canvasRef}
        className="pointer-events-none absolute size-full rounded-lg bg-black object-contain opacity-0 md:rounded-2xl"
      />
      {previewFrames?.length === 0 && (
        <div className="-y-translate-1/2 align-center absolute inset-x-0 top-1/2 rounded-lg bg-background_alt text-center text-primary dark:bg-black md:rounded-2xl">
          {t("noPreviewFoundFor", { cameraName: cameraName })}
        </div>
      )}
      {firstLoad && (
        <Skeleton className="absolute aspect-video size-full rounded-lg md:rounded-2xl" />
      )}
    </div>
  );
}

class PreviewFramesController extends PreviewController {
  imgController: MutableRefObject<HTMLImageElement | null>;
  canvasController: MutableRefObject<HTMLCanvasElement | null>;
  frameTimes: number[];
  seeking: boolean = false;
  private latestTargetUrl: string | undefined = undefined;
  private timeToSeek: number | undefined = undefined;
  private setCurrentFrame: (src: string) => void;
  private onFrameReady: () => void;

  constructor(
    camera: string,
    imgController: MutableRefObject<HTMLImageElement | null>,
    canvasController: MutableRefObject<HTMLCanvasElement | null>,
    frameTimes: number[],
    setCurrentFrame: (src: string) => void,
    onFrameReady: () => void,
  ) {
    super(camera);
    this.imgController = imgController;
    this.canvasController = canvasController;
    this.frameTimes = frameTimes;
    this.setCurrentFrame = setCurrentFrame;
    this.onFrameReady = onFrameReady;
  }

  private urlForFrame = (frameTs: number): string =>
    `${baseUrl}api/preview/preview_${this.camera}-${frameTs}.webp/thumbnail.webp`;

  private paintBitmap(bitmap: ImageBitmap): boolean {
    const canvas = this.canvasController.current;
    if (!canvas) {
      return false;
    }
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return false;
    }
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    if (canvas.style.opacity !== "1") {
      canvas.style.opacity = "1";
    }
    this.onFrameReady();
    return true;
  }

  private hideCanvas(): void {
    const canvas = this.canvasController.current;
    if (canvas && canvas.style.opacity !== "0") {
      canvas.style.opacity = "0";
    }
  }

  override scrubToTimestamp(time: number): boolean {
    const imgEl = this.imgController.current;
    if (!imgEl || this.frameTimes.length === 0) {
      return false;
    }

    const idx = findNearestFrameIndex(this.frameTimes, time);
    if (idx < 0) {
      return false;
    }

    const frameTs = this.frameTimes[idx];
    const targetUrl = this.urlForFrame(frameTs);
    this.latestTargetUrl = targetUrl;

    // Fast path 1: already-decoded ImageBitmap from frame pack (<0.2ms)
    const cachedBitmap = previewFrameImageCache.getBitmap(targetUrl);
    if (cachedBitmap && this.paintBitmap(cachedBitmap)) {
      previewFrameImageCache.prefetchBitmapWindow(
        this.frameTimes,
        idx,
        this.urlForFrame,
      );
      this.seeking = false;
      this.timeToSeek = undefined;
      return true;
    }

    // Fast path 2: raw WebP bytes already in RAM from frame pack (~1-2ms local
    // off-thread decode, zero HTTP roundtrip)
    if (previewFrameImageCache.hasBlob(targetUrl)) {
      const nearestBitmap = previewFrameImageCache.findNearestBitmap(
        this.frameTimes,
        idx,
        this.urlForFrame,
      );
      if (nearestBitmap) {
        this.paintBitmap(nearestBitmap);
      }

      previewFrameImageCache.prefetchBitmapWindow(
        this.frameTimes,
        idx,
        this.urlForFrame,
      );

      this.seeking = true;
      void previewFrameImageCache.decodeBitmap(targetUrl).then((bitmap) => {
        if (this.latestTargetUrl !== targetUrl) {
          return;
        }
        if (bitmap) {
          this.paintBitmap(bitmap);
        }
        this.finishedSeeking();
      });
      return true;
    }

    // Fallback path: pack not yet loaded or unavailable; prefetch surrounding
    // +/- 6 frames and use individual thumbnail.webp requests.
    previewFrameImageCache.prefetchWindow(
      this.frameTimes,
      idx,
      this.urlForFrame,
    );

    const cached = previewFrameImageCache.get(targetUrl);
    if (cached) {
      this.hideCanvas();
      if (imgEl.src !== targetUrl) {
        imgEl.src = targetUrl;
      }
      this.seeking = false;
      this.timeToSeek = undefined;
      return true;
    }

    // Show the closest already-decoded frame immediately while the exact frame
    // loads in parallel so scrubbing stays fluid with zero blank stalls.
    const nearest = previewFrameImageCache.findNearestLoaded(
      this.frameTimes,
      idx,
      this.urlForFrame,
    );
    if (nearest && imgEl.src !== nearest.url) {
      this.hideCanvas();
      imgEl.src = nearest.url;
    }

    this.seeking = true;
    void previewFrameImageCache.load(targetUrl, true).then((loadedImg) => {
      if (
        !loadedImg ||
        !this.imgController.current ||
        this.latestTargetUrl !== targetUrl
      ) {
        return;
      }
      this.hideCanvas();
      if (this.imgController.current.src !== targetUrl) {
        this.imgController.current.src = targetUrl;
      }
      this.seeking = false;
    });

    // Ensure the DOM img gets its initial src even if prefetch hasn't populated
    if (!imgEl.getAttribute("src")) {
      imgEl.src = targetUrl;
    }

    return true;
  }

  override finishedSeeking() {
    this.seeking = false;
    if (this.timeToSeek !== undefined) {
      const target = this.timeToSeek;
      this.timeToSeek = undefined;
      const idx = findNearestFrameIndex(this.frameTimes, target);
      if (idx >= 0) {
        const url = this.urlForFrame(this.frameTimes[idx]);
        this.setCurrentFrame(url);
        this.scrubToTimestamp(target);
      }
    }
  }

  override setNewPreviewStartTime(time: number) {
    this.timeToSeek = time;
  }
}
