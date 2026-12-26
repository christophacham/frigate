import { Recording } from "@/types/record";
import { DynamicPlayback } from "@/types/playback";
import { PreviewController } from "../PreviewController";
import { TimeRange, TrackingDetailsSequence } from "@/types/timeline";
import {
  calculateInpointOffset,
  calculateSeekPosition,
} from "@/utils/videoUtil";
import { playWithTemporaryMuteFallback } from "@/utils/videoUtil.ts";

type PlayerMode = "playback" | "scrubbing";

// how long a seek may wait for its `seeked` event before playback starts
// anyway; long enough that a normally completing seek always wins
const SEEK_PLAY_FALLBACK_MS = 1000;

// pause threshold while dragging before speculatively pre-seeking the hidden
// HLS player so releasing the handlebar reveals an already-decoded HD frame
const PRESEEK_DEBOUNCE_MS = 80;

// within this window of an already-decoded frame, resume immediately without
// waiting for another seeked cycle
const INSTANT_RESUME_TOLERANCE_S = 0.25;

export class DynamicVideoController {
  // main state
  public camera = "";
  private playerController: HTMLVideoElement;
  private getPreviewController: () => PreviewController | null;
  private setNoRecording: (noRecs: boolean) => void;
  private setFocusedItem: (timeline: TrackingDetailsSequence) => void;
  private onPreseek?: (seekSeconds: number) => void;
  private playerMode: PlayerMode = "playback";

  // playback
  private recordings: Recording[] = [];
  private timeRange: TimeRange = { after: 0, before: 0 };
  private inpointOffset: number = 0;
  private annotationOffset: number;
  private preseekTimer: ReturnType<typeof setTimeout> | undefined = undefined;

  constructor(
    camera: string,
    playerController: HTMLVideoElement,
    getPreviewController: () => PreviewController | null,
    annotationOffset: number,
    defaultMode: PlayerMode,
    setNoRecording: (noRecs: boolean) => void,
    setFocusedItem: (timeline: TrackingDetailsSequence) => void,
    onPreseek?: (seekSeconds: number) => void,
  ) {
    this.camera = camera;
    this.playerController = playerController;
    this.getPreviewController = getPreviewController;
    this.annotationOffset = annotationOffset;
    this.playerMode = defaultMode;
    this.setNoRecording = setNoRecording;
    this.setFocusedItem = setFocusedItem;
    this.onPreseek = onPreseek;
  }

  newPlayback(newPlayback: DynamicPlayback) {
    this.recordings = newPlayback.recordings;
    this.timeRange = newPlayback.timeRange;
    this.inpointOffset = calculateInpointOffset(
      this.timeRange.after,
      this.recordings[0],
    );
  }

  dispose() {
    this.cancelPreseek();
  }

  private cancelPreseek() {
    if (this.preseekTimer !== undefined) {
      clearTimeout(this.preseekTimer);
      this.preseekTimer = undefined;
    }
  }

  play() {
    this.cancelPreseek();
    this.playerController.play();
  }

  pause() {
    this.cancelPreseek();
    this.playerController.pause();
  }

  isPlaying(): boolean {
    return !this.playerController.paused && !this.playerController.ended;
  }

  isTimeBuffered(time: number): boolean {
    if (time < this.timeRange.after || time > this.timeRange.before) {
      return false;
    }
    const seekSeconds = calculateSeekPosition(
      time,
      this.recordings,
      this.inpointOffset,
    );
    if (seekSeconds === undefined) {
      return false;
    }

    const buffered = this.playerController.buffered;
    for (let i = 0; i < buffered.length; i++) {
      if (seekSeconds >= buffered.start(i) && seekSeconds <= buffered.end(i)) {
        return true;
      }
    }
    return false;
  }

  isDecodedNearTime(time: number): boolean {
    if (
      this.playerController.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      time < this.timeRange.after ||
      time > this.timeRange.before
    ) {
      return false;
    }
    const seekSeconds = calculateSeekPosition(
      time,
      this.recordings,
      this.inpointOffset,
    );
    if (seekSeconds === undefined) {
      return false;
    }
    return (
      Math.abs(this.playerController.currentTime - seekSeconds) <=
      INSTANT_RESUME_TOLERANCE_S
    );
  }

  /**
   * Speculatively positions the hidden paused HLS player while the user pauses
   * mid-drag so the target 2s segment is already fetched and decoded by the
   * time the handlebar is released.
   */
  preseekToTimestamp(time: number) {
    if (time < this.timeRange.after || time > this.timeRange.before) {
      return;
    }

    const seekSeconds = calculateSeekPosition(
      time,
      this.recordings,
      this.inpointOffset,
    );
    if (seekSeconds === undefined) {
      return;
    }

    if (
      Math.abs(this.playerController.currentTime - seekSeconds) <=
      INSTANT_RESUME_TOLERANCE_S
    ) {
      return;
    }

    if (!this.playerController.paused) {
      this.playerController.pause();
    }

    this.onPreseek?.(seekSeconds);
    this.playerController.currentTime = seekSeconds;
  }

  seekToTimestamp(time: number, play: boolean = false) {
    this.cancelPreseek();

    // a seek outside the current playback window is a no-op: the view
    // moves its anchor and chunk on such seeks, and the rebuilt source
    // resumes at the anchor (startPosition plus the post-load seek).
    // Seeking here would only reposition the outgoing source's media
    if (time < this.timeRange.after || time > this.timeRange.before) {
      return;
    }

    if (this.playerMode != "playback") {
      this.playerMode = "playback";
    }

    const seekSeconds = calculateSeekPosition(
      time,
      this.recordings,
      this.inpointOffset,
    );

    if (seekSeconds === undefined) {
      this.setNoRecording(true);
      return;
    }

    // Fast path: if already at the target frame (e.g. from speculative
    // pre-seek while dragging or seeking to the exact current position),
    // skip the seeked roundtrip and play immediately in <16ms.
    if (
      this.playerController.currentTime === seekSeconds ||
      (Math.abs(this.playerController.currentTime - seekSeconds) <=
        INSTANT_RESUME_TOLERANCE_S &&
        this.playerController.readyState >=
          HTMLMediaElement.HAVE_CURRENT_DATA &&
        !this.playerController.seeking)
    ) {
      if (play) {
        playWithTemporaryMuteFallback(this.playerController);
      } else {
        this.playerController.pause();
      }
      return;
    }

    this.playerController.currentTime = seekSeconds;

    if (play) {
      this.waitAndPlay();
    } else {
      this.playerController.pause();
    }
  }

  waitAndPlay() {
    return new Promise((resolve) => {
      let fallback: NodeJS.Timeout | undefined;

      const onSeekedHandler = () => {
        clearTimeout(fallback);
        this.playerController.removeEventListener("seeked", onSeekedHandler);
        playWithTemporaryMuteFallback(this.playerController);
        resolve(undefined);
      };

      this.playerController.addEventListener("seeked", onSeekedHandler, {
        once: true,
      });

      // iOS ManagedMediaSource pauses hls.js buffering, so `seeked` may
      // never fire; playing is what prompts WebKit to resume streaming
      if ("ManagedMediaSource" in window) {
        fallback = setTimeout(onSeekedHandler, SEEK_PLAY_FALLBACK_MS);
      }
    });
  }

  seekToTimelineItem(timeline: TrackingDetailsSequence) {
    this.playerController.pause();
    this.seekToTimestamp(timeline.timestamp + this.annotationOffset);
    this.setFocusedItem(timeline);
  }

  getProgress(playerTime: number): number {
    // take a player time in seconds and convert to timestamp in timeline
    const recordings = this.recordings || [];
    let totalTime = 0;
    for (const segment of recordings) {
      if (totalTime + segment.duration > playerTime) {
        // playlist media from before the span's wall start (keyframe
        // back-snap lead-in) clamps to the span start
        const wallLength = segment.end_time - segment.start_time;
        const leadIn = Math.max(0, segment.duration - wallLength);
        return (
          segment.start_time + Math.max(0, playerTime - totalTime - leadIn)
        );
      }
      totalTime += segment.duration;
    }

    // past the modeled total: clamp to the covered end rather than
    // reporting wall-clock zero
    return recordings.length > 0
      ? recordings[recordings.length - 1].end_time
      : 0;
  }

  scrubToTimestamp(time: number, saveIfNotReady: boolean = false) {
    const preview = this.getPreviewController();
    if (preview && !preview.scrubToTimestamp(time) && saveIfNotReady) {
      preview.setNewPreviewStartTime(time);
    }

    // pause even when no preview can render this range: a hidden player
    // left running reports stale times once the drag releases, bouncing
    // the handlebar back and sometimes swallowing the release seek
    if (this.playerMode != "scrubbing") {
      this.playerMode = "scrubbing";
      this.playerController.pause();
    }

    // Speculatively pre-seek the hidden HLS player when the user pauses on a
    // timestamp while dragging so release starts HD playback in <16ms.
    this.cancelPreseek();
    if (time >= this.timeRange.after && time <= this.timeRange.before) {
      this.preseekTimer = setTimeout(() => {
        this.preseekTimer = undefined;
        if (this.playerMode === "scrubbing") {
          this.preseekToTimestamp(time);
        }
      }, PRESEEK_DEBOUNCE_MS);
    }
  }

  hasRecordingAtTime(time: number): boolean {
    if (!this.recordings || this.recordings.length == 0) {
      return false;
    }

    return (
      this.recordings.find(
        (segment) => segment.start_time <= time && segment.end_time >= time,
      ) != undefined
    );
  }
}

export default typeof DynamicVideoController;
