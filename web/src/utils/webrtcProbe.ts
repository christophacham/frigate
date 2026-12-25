import { baseUrl } from "@/api/baseUrl";
import {
  createRecvOnlyWebRTCSession,
  webrtcSessionPool,
} from "@/utils/webrtcSessionPool";

/**
 * Performs a real WebRTC handshake against go2rtc to verify that a media
 * connection can actually be established (validates candidates, port 8555
 * reachability, and STUN/TURN end-to-end). A success is cached for the page
 * session, and the live connected session is parked in webrtcSessionPool so
 * the first mounting WebRtcPlayer adopts it immediately instead of repeating
 * the handshake. A failure is cached for PROBE_FAILURE_TTL_MS and only for
 * probes that start from the same stream.
 */

export type WebRTCProbeResult = {
  ok: boolean;
  detail?: string;
  // go2rtc could not open the stream's source, which says nothing about
  // whether WebRTC itself can connect
  streamError?: boolean;
};

const PROBE_FAILURE_TTL_MS = 30_000;

let cachedProbe: {
  promise: Promise<WebRTCProbeResult>;
  firstStream: string;
  failedAt?: number;
} | null = null;

function describeError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function runProbe(
  testStream: string,
  iceServers: RTCIceServer[],
  timeoutMs: number,
): Promise<WebRTCProbeResult> {
  return new Promise<WebRTCProbeResult>((resolve) => {
    let settled = false;
    const wsURL = `${baseUrl.replace(/^http/, "ws")}live/webrtc/api/ws?src=${testStream}`;

    let session: ReturnType<typeof createRecvOnlyWebRTCSession> | null = null;

    const finish = (result: WebRTCProbeResult, keepSession: boolean) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (session) {
        session.pc.removeEventListener(
          "iceconnectionstatechange",
          onIceStateChange,
        );
        if (keepSession) {
          webrtcSessionPool.parkProbeSession(session);
        } else {
          session.close();
        }
      }
      resolve(result);
    };

    const fail = (detail: string) => finish({ ok: false, detail }, false);

    const timer = setTimeout(
      () => fail(`no ICE connection within ${timeoutMs}ms`),
      timeoutMs,
    );

    const onIceStateChange = () => {
      if (!session) return;
      const state = session.pc.iceConnectionState;
      if (state === "connected" || state === "completed") {
        finish({ ok: true }, true);
      } else if (state === "failed" || state === "closed") {
        fail(`ICE connection state: ${state}`);
      }
    };

    try {
      session = createRecvOnlyWebRTCSession(testStream, wsURL, iceServers, {
        onError: (detail) => {
          if (detail === "WebSocket to go2rtc errored") {
            fail(detail);
          } else {
            finish({ ok: false, streamError: true, detail }, false);
          }
        },
        onClose: () => {
          if (!settled && session) {
            const state = session.pc.iceConnectionState;
            if (state !== "connected" && state !== "completed") {
              fail("WebSocket to go2rtc closed before ICE connected");
            }
          }
        },
      });
    } catch (err) {
      fail(`WebSocket to go2rtc could not be opened: ${describeError(err)}`);
      return;
    }

    session.attachKeepaliveSink();
    session.pc.addEventListener("iceconnectionstatechange", onIceStateChange);
  });
}

async function runProbes(
  testStreams: string[],
  iceServers: RTCIceServer[],
  timeoutMs: number,
): Promise<WebRTCProbeResult> {
  let result: WebRTCProbeResult = { ok: false, detail: "no stream to probe" };

  for (const stream of testStreams) {
    result = await runProbe(stream, iceServers, timeoutMs);

    if (!result.ok) {
      result.detail = `stream '${stream}': ${result.detail}`;
    }

    if (!result.streamError) {
      break;
    }
  }

  return result;
}

/** Probes the streams in order, moving on only when go2rtc refuses one. */
export function probeWebRTCAvailability(
  testStreams: string[],
  iceServers: RTCIceServer[],
  timeoutMs: number = 5000,
): Promise<WebRTCProbeResult> {
  const firstStream = testStreams[0];

  if (cachedProbe) {
    const { promise, failedAt } = cachedProbe;

    if (
      cachedProbe.firstStream === firstStream &&
      (failedAt === undefined || Date.now() - failedAt < PROBE_FAILURE_TTL_MS)
    ) {
      return promise;
    }

    // a pass from any stream proves the connection, but another stream's
    // failure says nothing about this one
    if (failedAt === undefined) {
      return promise.then((result) =>
        result.ok
          ? result
          : probeWebRTCAvailability(testStreams, iceServers, timeoutMs),
      );
    }
  }

  const entry: NonNullable<typeof cachedProbe> = {
    firstStream,
    promise: runProbes(testStreams, iceServers, timeoutMs)
      .catch((err): WebRTCProbeResult => ({
        ok: false,
        detail: describeError(err),
      }))
      .then((result) => {
        if (!result.ok) {
          entry.failedAt = Date.now();
        }
        return result;
      }),
  };
  cachedProbe = entry;
  return entry.promise;
}

/** Clears the cached probe result (e.g. when go2rtc config changes). */
export function resetWebRTCProbe(): void {
  cachedProbe = null;
  webrtcSessionPool.invalidate();
}
