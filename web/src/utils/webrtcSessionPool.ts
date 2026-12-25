/**
 * Parallel WebRTC signaling and warm session pool for instant stream startup.
 *
 * Eliminates three major latency sources without touching media quality:
 * 1. Serial WS -> createOffer -> ICE waterfall: starts RTCPeerConnection,
 *    createOffer/setLocalDescription, and ICE candidate gathering on the exact
 *    same tick as opening the signaling WebSocket, buffering early local and
 *    remote ICE candidates so LAN host candidates are never dropped.
 * 2. Redundant probe teardown: allows webrtcProbe to hand off its already
 *    connected RTCPeerConnection directly to the first mounting WebRtcPlayer.
 * 3. Route/remount cold starts: parks healthy sessions briefly on unmount
 *    (e.g. dashboard <-> single camera navigation) and supports hover/pointer
 *    pre-warming so the next player attaches an already-live MediaStream in
 *    <16ms instead of waiting 1-4s for a new handshake and keyframe.
 */

export type SignalingHandlers = {
  onError?: (message: string) => void;
  onClose?: () => void;
};

export type PooledWebRTCSession = {
  key: string;
  camera: string;
  pc: RTCPeerConnection;
  ws: WebSocket;
  stream: MediaStream;
  createdAt: number;
  connectedAt?: number;
  hasPlayedFrame: boolean;
  closed: boolean;
  attachKeepaliveSink: () => void;
  detachKeepaliveSink: () => void;
  close: () => void;
};

const DEFAULT_HANDOFF_TTL_MS = 4000;
const DEFAULT_PREWARM_TTL_MS = 5000;
const DEFAULT_PROBE_HANDOFF_TTL_MS = 3000;
const MAX_POOLED_SESSIONS = 6;

export function buildIceServersKey(iceServers: RTCIceServer[]): string {
  return JSON.stringify(iceServers);
}

export function buildSessionKey(camera: string, iceServersKey: string): string {
  return `${camera}|${iceServersKey}`;
}

/**
 * Runs WebRTC offer/answer/trickle-ICE exchange in parallel with WebSocket
 * connection setup. Local candidates emitted before the socket opens are
 * queued and flushed immediately after the offer; remote candidates arriving
 * before setRemoteDescription resolves are queued and applied immediately
 * afterward so early LAN candidates are never lost.
 */
export function startParallelSignaling(
  pc: RTCPeerConnection,
  ws: WebSocket,
  handlers?: SignalingHandlers,
): void {
  let offerSdp: string | null = null;
  let offerSent = false;
  let remoteDescriptionSet = false;
  const pendingLocalCandidates: string[] = [];
  const pendingRemoteCandidates: string[] = [];

  const sendJson = (payload: { type: string; value: string }) => {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  };

  const flushOfferAndLocalCandidates = () => {
    if (offerSent || !offerSdp || ws.readyState !== WebSocket.OPEN) {
      return;
    }
    offerSent = true;
    sendJson({ type: "webrtc/offer", value: offerSdp });

    while (pendingLocalCandidates.length > 0) {
      const candidate = pendingLocalCandidates.shift();
      if (candidate) {
        sendJson({ type: "webrtc/candidate", value: candidate });
      }
    }
  };

  pc.addEventListener("icecandidate", (ev) => {
    const candidate = ev.candidate?.candidate;
    if (!candidate) {
      return;
    }
    if (offerSent && ws.readyState === WebSocket.OPEN) {
      sendJson({ type: "webrtc/candidate", value: candidate });
    } else {
      pendingLocalCandidates.push(candidate);
    }
  });

  ws.addEventListener("open", () => {
    flushOfferAndLocalCandidates();
  });

  ws.addEventListener("message", (ev) => {
    let msg: { type?: string; value?: string };
    try {
      msg = JSON.parse((ev as MessageEvent).data);
    } catch {
      return;
    }

    if (msg.type === "webrtc/candidate" && msg.value) {
      if (remoteDescriptionSet) {
        pc.addIceCandidate({ candidate: msg.value, sdpMid: "0" }).catch(() => {
          // ignore late/stale candidates after teardown
        });
      } else {
        pendingRemoteCandidates.push(msg.value);
      }
    } else if (msg.type === "webrtc/answer" && msg.value) {
      pc.setRemoteDescription({ type: "answer", sdp: msg.value })
        .then(() => {
          remoteDescriptionSet = true;
          while (pendingRemoteCandidates.length > 0) {
            const candidate = pendingRemoteCandidates.shift();
            if (candidate) {
              pc.addIceCandidate({ candidate, sdpMid: "0" }).catch(() => {
                // ignore individual rejected candidates
              });
            }
          }
        })
        .catch((err) => {
          handlers?.onError?.(err instanceof Error ? err.message : String(err));
        });
    } else if (msg.type === "error") {
      handlers?.onError?.(msg.value ?? "Unknown signaling error");
    }
  });

  ws.addEventListener("error", () => {
    handlers?.onError?.("WebSocket to go2rtc errored");
  });

  ws.addEventListener("close", () => {
    handlers?.onClose?.();
  });

  // Start offer creation + local ICE gathering immediately without waiting for ws.open
  pc.createOffer()
    .then((offer) => pc.setLocalDescription(offer))
    .then(() => {
      offerSdp = pc.localDescription?.sdp ?? null;
      flushOfferAndLocalCandidates();
    })
    .catch((err) => {
      handlers?.onError?.(err instanceof Error ? err.message : String(err));
    });
}

export function isSessionHealthy(session: PooledWebRTCSession): boolean {
  if (session.closed) {
    return false;
  }

  const iceState = session.pc.iceConnectionState;
  if (
    iceState === "failed" ||
    iceState === "closed" ||
    iceState === "disconnected"
  ) {
    return false;
  }

  const connState = session.pc.connectionState;
  if (
    connState === "failed" ||
    connState === "closed" ||
    connState === "disconnected"
  ) {
    return false;
  }

  // Once ICE is connected, go2rtc's signaling WS may close normally without
  // affecting the active media PeerConnection. Before ICE connects, a closed
  // signaling socket means the handshake cannot complete.
  const isConnected = iceState === "connected" || iceState === "completed";
  if (
    !isConnected &&
    session.ws.readyState !== WebSocket.CONNECTING &&
    session.ws.readyState !== WebSocket.OPEN
  ) {
    return false;
  }

  return true;
}

export function createRecvOnlyWebRTCSession(
  camera: string,
  wsURL: string,
  iceServers: RTCIceServer[],
  handlers?: SignalingHandlers,
): PooledWebRTCSession {
  const iceServersKey = buildIceServersKey(iceServers);
  const key = buildSessionKey(camera, iceServersKey);

  const pc = new RTCPeerConnection({
    bundlePolicy: "max-bundle",
    iceCandidatePoolSize: 2,
    iceServers,
  });

  const tracks = (["video", "audio"] as const).map(
    (kind) => pc.addTransceiver(kind, { direction: "recvonly" }).receiver.track,
  );
  const stream = new MediaStream(tracks);
  const ws = new WebSocket(wsURL);
  let keepaliveVideo: HTMLVideoElement | null = null;

  const detachKeepaliveSink = () => {
    if (!keepaliveVideo) {
      return;
    }
    try {
      keepaliveVideo.pause();
      keepaliveVideo.srcObject = null;
      keepaliveVideo.remove();
    } catch {
      // ignore
    }
    keepaliveVideo = null;
  };

  // Chromium does not initialize the H.264/H.265 decoder or stay locked onto
  // the live GOP for an unattached MediaStream. Keeping a tiny offscreen muted
  // <video> sink attached while a session is parked or pre-warming eliminates
  // the 1-2s IDR keyframe wait when the visible WebRtcPlayer adopts it.
  const attachKeepaliveSink = () => {
    if (
      keepaliveVideo ||
      typeof document === "undefined" ||
      typeof document.createElement !== "function" ||
      !document.body
    ) {
      return;
    }
    const video = document.createElement("video");
    video.muted = true;
    video.autoplay = true;
    video.playsInline = true;
    video.setAttribute("aria-hidden", "true");
    video.style.cssText =
      "position:fixed;width:1px;height:1px;opacity:0;pointer-events:none;left:-9999px;top:-9999px;";
    video.srcObject = stream;
    document.body.appendChild(video);
    const playPromise = video.play();
    if (playPromise) {
      playPromise.catch(() => {
        // Autoplay may be blocked before user interaction; harmless
      });
    }
    keepaliveVideo = video;
  };

  const session: PooledWebRTCSession = {
    key,
    camera,
    pc,
    ws,
    stream,
    createdAt: Date.now(),
    hasPlayedFrame: false,
    closed: false,
    attachKeepaliveSink,
    detachKeepaliveSink,
    close() {
      if (this.closed) {
        return;
      }
      this.closed = true;
      detachKeepaliveSink();
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      try {
        this.pc.close();
      } catch {
        // ignore
      }
    },
  };

  pc.addEventListener("iceconnectionstatechange", () => {
    const state = pc.iceConnectionState;
    if (
      (state === "connected" || state === "completed") &&
      session.connectedAt === undefined
    ) {
      session.connectedAt = Date.now();
    }
  });

  startParallelSignaling(pc, ws, handlers);
  return session;
}

type ParkedEntry = {
  session: PooledWebRTCSession;
  timer: ReturnType<typeof setTimeout>;
  onStateChange: () => void;
};

export class WebRTCSessionPool {
  private readonly parked = new Map<string, ParkedEntry>();
  private readonly maxSize: number;

  constructor(maxSize: number = MAX_POOLED_SESSIONS) {
    this.maxSize = maxSize;
  }

  acquire(
    camera: string,
    wsURL: string,
    iceServers: RTCIceServer[],
    handlers?: SignalingHandlers,
  ): { session: PooledWebRTCSession; reused: boolean } {
    const key = buildSessionKey(camera, buildIceServersKey(iceServers));
    const existing = this.take(key);
    if (existing && isSessionHealthy(existing)) {
      existing.detachKeepaliveSink();
      return { session: existing, reused: true };
    }
    existing?.close();

    return {
      session: createRecvOnlyWebRTCSession(camera, wsURL, iceServers, handlers),
      reused: false,
    };
  }

  park(
    session: PooledWebRTCSession,
    ttlMs: number = DEFAULT_HANDOFF_TTL_MS,
  ): boolean {
    if (
      !isSessionHealthy(session) ||
      (typeof document !== "undefined" && document.visibilityState === "hidden")
    ) {
      session.close();
      return false;
    }

    // Replace any older parked session for the same key
    const existing = this.take(session.key);
    existing?.close();

    // Evict oldest entry if pool is at capacity
    while (this.parked.size >= this.maxSize) {
      const oldestKey = this.parked.keys().next().value;
      if (!oldestKey) {
        break;
      }
      const evicted = this.take(oldestKey);
      evicted?.close();
    }

    const onStateChange = () => {
      if (!isSessionHealthy(session)) {
        const entry = this.take(session.key);
        entry?.close();
      }
    };

    session.attachKeepaliveSink();
    session.pc.addEventListener("iceconnectionstatechange", onStateChange);

    const timer = setTimeout(() => {
      const expired = this.take(session.key);
      expired?.close();
    }, ttlMs);

    this.parked.set(session.key, { session, timer, onStateChange });
    return true;
  }

  prewarm(
    camera: string,
    wsURL: string,
    iceServers: RTCIceServer[],
    ttlMs: number = DEFAULT_PREWARM_TTL_MS,
  ): PooledWebRTCSession | undefined {
    if (
      typeof window === "undefined" ||
      !("RTCPeerConnection" in window) ||
      (typeof document !== "undefined" && document.visibilityState === "hidden")
    ) {
      return undefined;
    }

    const key = buildSessionKey(camera, buildIceServersKey(iceServers));
    const existing = this.parked.get(key);
    if (existing && isSessionHealthy(existing.session)) {
      // Refresh TTL and move to MRU position
      clearTimeout(existing.timer);
      existing.timer = setTimeout(() => {
        const expired = this.take(key);
        expired?.close();
      }, ttlMs);
      this.parked.delete(key);
      this.parked.set(key, existing);
      return existing.session;
    }

    if (existing) {
      this.take(key)?.close();
    }

    const session = createRecvOnlyWebRTCSession(camera, wsURL, iceServers, {
      onError: () => {
        const current = this.parked.get(key);
        if (current?.session === session) {
          this.take(key)?.close();
        } else {
          session.close();
        }
      },
    });
    this.park(session, ttlMs);
    return session;
  }

  parkProbeSession(session: PooledWebRTCSession): boolean {
    return this.park(session, DEFAULT_PROBE_HANDOFF_TTL_MS);
  }

  has(camera: string, iceServers: RTCIceServer[]): boolean {
    const key = buildSessionKey(camera, buildIceServersKey(iceServers));
    const entry = this.parked.get(key);
    return entry !== undefined && isSessionHealthy(entry.session);
  }

  get size(): number {
    return this.parked.size;
  }

  invalidate(camera?: string): void {
    for (const [key, entry] of [...this.parked.entries()]) {
      if (!camera || entry.session.camera === camera) {
        this.take(key)?.close();
      }
    }
  }

  private take(key: string): PooledWebRTCSession | undefined {
    const entry = this.parked.get(key);
    if (!entry) {
      return undefined;
    }
    this.parked.delete(key);
    clearTimeout(entry.timer);
    entry.session.pc.removeEventListener(
      "iceconnectionstatechange",
      entry.onStateChange,
    );
    return entry.session;
  }
}

export const webrtcSessionPool = new WebRTCSessionPool();

if (typeof document !== "undefined") {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") {
      webrtcSessionPool.invalidate();
    }
  });
}
