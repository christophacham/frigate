import { baseUrl } from "@/api/baseUrl";
import {
  LiveHealthSample,
  LivePlayerError,
  PlayerStatsType,
  TwoWayTalkError,
  VideoResolutionType,
} from "@/types/live";
import { FrigateConfig } from "@/types/frigateConfig";
import { webRTCIceServers } from "@/utils/webrtcUtil";
import {
  PooledWebRTCSession,
  startParallelSignaling,
  webrtcSessionPool,
} from "@/utils/webrtcSessionPool";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import useSWR from "swr";

type WebRtcPlayerProps = {
  className?: string;
  camera: string;
  playbackEnabled?: boolean;
  audioEnabled?: boolean;
  volume?: number;
  microphoneEnabled?: boolean;
  iOSCompatFullScreen?: boolean; // ios doesn't support fullscreen divs so we must support the video element
  pip?: boolean;
  getStats?: boolean;
  setStats?: (stats: PlayerStatsType) => void;
  setFullResolution?: React.Dispatch<React.SetStateAction<VideoResolutionType>>;
  onPlaying?: () => void;
  onError?: (error: LivePlayerError) => void;
  onHealthSample?: (sample: LiveHealthSample) => void;
  onMicrophoneError?: (error: TwoWayTalkError) => void;
};

export default function WebRtcPlayer({
  className,
  camera,
  playbackEnabled = true,
  audioEnabled = false,
  volume,
  microphoneEnabled = false,
  iOSCompatFullScreen = false,
  pip = false,
  getStats = false,
  setStats,
  setFullResolution,
  onPlaying,
  onError,
  onHealthSample,
  onMicrophoneError,
}: WebRtcPlayerProps) {
  // metadata

  const { data: config } = useSWR<FrigateConfig>("config");

  // Keyed on the serialized list so an unrelated config update doesn't
  // reconnect every WebRTC player.
  const iceServersKey = JSON.stringify(
    config?.go2rtc?.webrtc?.ice_servers ?? [],
  );
  const iceServers = useMemo(
    () => webRTCIceServers(JSON.parse(iceServersKey)),
    [iceServersKey],
  );

  const wsURL = useMemo(() => {
    return `${baseUrl.replace(/^http/, "ws")}live/webrtc/api/ws?src=${camera}`;
  }, [camera]);

  // error handler
  const handleError = useCallback(
    (error: LivePlayerError, description: string = "Unknown error") => {
      // eslint-disable-next-line no-console
      console.error(
        `${camera} - WebRTC error '${error}': ${description} See the documentation: https://docs.frigate.video/configuration/live/#live-player-error-messages`,
      );
      sessionFailedRef.current = true;
      onError?.(error);
    },
    [camera, onError],
  );
  const handleErrorRef = useRef(handleError);
  useEffect(() => {
    handleErrorRef.current = handleError;
  }, [handleError]);

  // camera states

  const sessionRef = useRef<PooledWebRTCSession | undefined>(undefined);
  const pcRef = useRef<RTCPeerConnection | undefined>(undefined);
  const sessionFailedRef = useRef(false);
  const playingReportedRef = useRef(false);
  const [sessionEpoch, setSessionEpoch] = useState(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  // Separate sendonly-audio connection for two-way talk: go2rtc only wires the
  // backchannel from a connection's initial offer.
  const micPcRef = useRef<RTCPeerConnection | undefined>(undefined);
  const micWsRef = useRef<WebSocket | null>(null);
  const bufferTimeoutRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const videoLoadTimeoutRef = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );

  const reportReady = useCallback(() => {
    if (videoLoadTimeoutRef.current) {
      clearTimeout(videoLoadTimeoutRef.current);
      videoLoadTimeoutRef.current = undefined;
    }

    if (videoRef.current && videoRef.current.videoWidth > 0) {
      setFullResolution?.({
        width: videoRef.current.videoWidth,
        height: videoRef.current.videoHeight,
      });
    }

    if (sessionRef.current) {
      sessionRef.current.hasPlayedFrame = true;
    }

    if (!playingReportedRef.current) {
      playingReportedRef.current = true;
      onPlaying?.();
    }
  }, [onPlaying, setFullResolution]);
  const reportReadyRef = useRef(reportReady);
  useEffect(() => {
    reportReadyRef.current = reportReady;
  }, [reportReady]);

  async function getMediaTracks(
    media: string,
    constraints: MediaStreamConstraints,
  ) {
    try {
      const stream =
        media === "user"
          ? await navigator.mediaDevices.getUserMedia(constraints)
          : await navigator.mediaDevices.getDisplayMedia(constraints);
      return stream.getTracks();
    } catch {
      return [];
    }
  }

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !playbackEnabled) {
      return;
    }

    sessionFailedRef.current = false;
    playingReportedRef.current = false;

    const { session } = webrtcSessionPool.acquire(camera, wsURL, iceServers, {
      onError: (description) => {
        if (sessionRef.current === session) {
          handleErrorRef.current("startup", description);
        }
      },
    });

    sessionRef.current = session;
    pcRef.current = session.pc;
    setSessionEpoch((epoch) => epoch + 1);

    video.srcObject = session.stream;

    // An adopted warm session may already have decoded data ready immediately
    // on attach; ensure playback starts and clear the load timeout right away.
    const playPromise = video.play();
    if (playPromise) {
      playPromise.catch(() => {
        // Autoplay policies or rapid unmount aborts are handled by video events
      });
    }

    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      reportReadyRef.current();
    } else {
      videoLoadTimeoutRef.current = setTimeout(() => {
        handleErrorRef.current("stalled", "WebRTC connection timed out.");
      }, 5000);
    }

    return () => {
      if (videoLoadTimeoutRef.current) {
        clearTimeout(videoLoadTimeoutRef.current);
        videoLoadTimeoutRef.current = undefined;
      }
      if (bufferTimeoutRef.current) {
        clearTimeout(bufferTimeoutRef.current);
        bufferTimeoutRef.current = undefined;
      }

      if (video.srcObject === session.stream) {
        video.srcObject = null;
      }

      sessionRef.current = undefined;
      pcRef.current = undefined;

      if (sessionFailedRef.current) {
        session.close();
      } else {
        // Park healthy connections briefly so route handoffs (dashboard <->
        // single camera) and brief remounts attach in <16ms without waiting
        // for a new ICE/DTLS handshake and keyframe.
        webrtcSessionPool.park(session);
      }
    };
  }, [camera, wsURL, iceServers, playbackEnabled]);

  // Backchannel connection, alive only while the mic is on.
  useEffect(() => {
    if (!microphoneEnabled || !playbackEnabled) {
      return;
    }

    let cancelled = false;

    (async () => {
      const tracks = await getMediaTracks("user", {
        video: false,
        audio: true,
      });

      if (cancelled) {
        tracks.forEach((track) => track.stop());
        return;
      }

      if (tracks.length === 0) {
        onMicrophoneError?.("microphone");
        return;
      }

      const pc = new RTCPeerConnection({
        bundlePolicy: "max-bundle",
        iceCandidatePoolSize: 2,
        iceServers,
      });
      tracks.forEach((track) =>
        pc.addTransceiver(track, { direction: "sendonly" }),
      );

      micPcRef.current = pc;
      const ws = new WebSocket(wsURL);
      micWsRef.current = ws;
      startParallelSignaling(pc, ws, {
        onError: (detail) => {
          if (cancelled) {
            return;
          }
          // eslint-disable-next-line no-console
          console.error(
            `${camera} - Two-way talk error: ${detail} See the documentation: https://docs.frigate.video/configuration/live/#two-way-talk`,
          );
          onMicrophoneError?.("refused");
        },
      });
    })();

    return () => {
      cancelled = true;
      micPcRef.current?.getSenders().forEach((sender) => sender.track?.stop());
      if (micWsRef.current) {
        micWsRef.current.close();
        micWsRef.current = null;
      }
      if (micPcRef.current) {
        micPcRef.current.close();
        micPcRef.current = undefined;
      }
    };
  }, [
    microphoneEnabled,
    playbackEnabled,
    wsURL,
    iceServers,
    camera,
    onMicrophoneError,
  ]);

  // ios compat

  const [iOSCompatControls, setiOSCompatControls] = useState(false);

  // control pip

  useEffect(() => {
    if (!videoRef.current || !pip) {
      return;
    }

    videoRef.current.requestPictureInPicture();
  }, [pip, videoRef]);

  // control volume

  useEffect(() => {
    if (!videoRef.current || volume == undefined) {
      return;
    }

    videoRef.current.volume = volume;
  }, [volume, videoRef]);

  // stats and health samples

  const onHealthSampleRef = useRef(onHealthSample);
  useEffect(() => {
    onHealthSampleRef.current = onHealthSample;
  }, [onHealthSample]);
  const sampleHealth = onHealthSample !== undefined;

  useEffect(() => {
    if (!pcRef.current || (!getStats && !sampleHealth)) return;

    let lastBytesReceived = 0;
    let lastTimestamp = 0;
    let lastFreezeSeconds: number | undefined;

    const interval = setInterval(async () => {
      if (pcRef.current && videoRef.current && !videoRef.current.paused) {
        const report = await pcRef.current.getStats();
        let bytesReceived = 0;
        let timestamp = 0;
        let framesReceived = 0;
        let framesDecoded = 0;
        let freezeSeconds: number | undefined;

        report.forEach((stat) => {
          if (stat.type === "inbound-rtp" && stat.kind === "video") {
            bytesReceived = stat.bytesReceived;
            timestamp = stat.timestamp;
            framesReceived = stat.framesReceived;
            framesDecoded = stat.framesDecoded;
            freezeSeconds = stat.totalFreezesDuration;
          }
        });

        const timeDiff = (timestamp - lastTimestamp) / 1000; // in seconds

        if (getStats) {
          const bitrate =
            timeDiff > 0
              ? (bytesReceived - lastBytesReceived) / timeDiff / 1000
              : 0; // in kBps

          setStats?.({
            streamType: "WebRTC",
            bandwidth: Math.round(bitrate),
            totalFrames: framesReceived,
            droppedFrames: undefined,
            decodedFrames: framesDecoded,
            droppedFrameRate: undefined,
          });
        }

        if (
          sampleHealth &&
          lastTimestamp > 0 &&
          timeDiff > 0 &&
          document.visibilityState === "visible"
        ) {
          // freeze time does not depend on the camera's frame rate. A
          // freeze is credited only when it ends, so media goes negative
          // to carry its full length. Browsers without the field report
          // full delivery and rely on the stall watchdog
          const frozen =
            freezeSeconds !== undefined && lastFreezeSeconds !== undefined
              ? Math.max(0, freezeSeconds - lastFreezeSeconds)
              : 0;

          onHealthSampleRef.current?.({
            bytes: bytesReceived - lastBytesReceived,
            mediaSeconds: timeDiff - frozen,
            wallSeconds: timeDiff,
          });
        }

        lastBytesReceived = bytesReceived;
        lastTimestamp = timestamp;
        lastFreezeSeconds = freezeSeconds;
      }
    }, 1000);

    return () => {
      clearInterval(interval);
      if (getStats) {
        setStats?.({
          streamType: "-",
          bandwidth: 0,
          totalFrames: 0,
          droppedFrames: undefined,
          decodedFrames: 0,
          droppedFrameRate: 0,
        });
      }
    };
    // sessionEpoch ensures we re-subscribe whenever a new PeerConnection attaches
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionEpoch, getStats, sampleHealth]);

  return (
    <video
      ref={videoRef}
      className={className}
      controls={iOSCompatControls}
      autoPlay
      playsInline
      muted={!audioEnabled}
      onLoadedData={reportReady}
      onPlaying={reportReady}
      onProgress={
        onError != undefined
          ? () => {
              if (videoRef.current?.paused) {
                return;
              }

              if (bufferTimeoutRef.current) {
                clearTimeout(bufferTimeoutRef.current);
                bufferTimeoutRef.current = undefined;
              }

              bufferTimeoutRef.current = setTimeout(() => {
                if (
                  document.visibilityState === "visible" &&
                  pcRef.current != undefined
                ) {
                  handleError(
                    "stalled",
                    "Media playback has stalled after 3 seconds due to insufficient buffering or a network interruption.",
                  );
                }
              }, 3000);
            }
          : undefined
      }
      onClick={
        iOSCompatFullScreen
          ? () => setiOSCompatControls(!iOSCompatControls)
          : undefined
      }
      onError={(e) => {
        if (
          // @ts-expect-error code does exist
          e.target.error.code == MediaError.MEDIA_ERR_NETWORK
        ) {
          handleError("startup", "Browser reported a network error.");
        }
      }}
    />
  );
}
