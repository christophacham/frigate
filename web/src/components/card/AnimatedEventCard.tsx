import { useApiHost } from "@/api";
import { useCameraFriendlyName } from "@/hooks/use-camera-friendly-name";
import {
  use24HourTime,
  useFormattedTimestamp,
  useTimezone,
} from "@/hooks/use-date-utils";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { FrigateConfig } from "@/types/frigateConfig";
import { ReviewSegment, ThreatLevel } from "@/types/review";
import { reviewLabels } from "@/utils/groupReviews";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { LuTriangleAlert } from "react-icons/lu";
import { Link } from "react-router-dom";
import useSWR from "swr";

type AnimatedEventCardProps = {
  events: ReviewSegment[];
  to: string;
  playOnIntent?: boolean;
};

export function AnimatedEventCard({
  events,
  to,
  playOnIntent = false,
}: AnimatedEventCardProps) {
  const [active, setActive] = useState(false);
  const { t } = useTranslation(["views/live", "common"]);
  const { data: config } = useSWR<FrigateConfig>("config");
  const apiHost = useApiHost();
  const [playAlerts] = useUserPersistence("alertVideos", true);
  const event = events.find((item) => item.severity === "alert") ?? events[0];
  const cameraName = useCameraFriendlyName(event.camera);
  const count = new Set(events.map((item) => item.camera)).size;
  const time = useFormattedTimestamp(
    events[0].start_time,
    use24HourTime(config) ? "HH:mm" : "h:mm a",
    useTimezone(config),
  );
  const title =
    event.data.metadata?.title ||
    reviewLabels(events) ||
    t("menu.review", { ns: "common" });
  const warning = events.some(
    (item) =>
      (item.data.metadata?.potential_threat_level ?? 0) >=
      ThreatLevel.NEEDS_REVIEW,
  );
  const recent = Date.now() / 1000 - event.start_time < 3600;
  const thumbnail = apiHost + event.thumb_path.replace("/media/frigate/", "");
  return (
    <Link
      to={to}
      onMouseEnter={playOnIntent ? () => setActive(true) : undefined}
      onMouseLeave={playOnIntent ? () => setActive(false) : undefined}
      onFocus={playOnIntent ? () => setActive(true) : undefined}
      onBlur={playOnIntent ? () => setActive(false) : undefined}
      className="group flex min-w-0 flex-1 items-center gap-2 rounded-md text-sm hover:text-selected md:gap-3"
      title={title}
    >
      <div className="relative aspect-video w-16 shrink-0 overflow-hidden rounded-md bg-secondary sm:w-1/3 sm:max-w-20">
        <img
          loading="lazy"
          className="size-full object-cover"
          src={thumbnail}
          alt=""
        />
        {recent &&
          playAlerts &&
          (!playOnIntent || active) &&
          event.severity === "alert" && (
            <video
              className="absolute inset-0 size-full object-cover"
              poster={thumbnail}
              autoPlay
              muted
              playsInline
              disableRemotePlayback
              disablePictureInPicture
              loop
              src={apiHost + "api/review/" + event.id + "/preview?format=mp4"}
            />
          )}
        {events.length > 1 && (
          <span className="absolute bottom-1 right-1 rounded bg-black/75 px-1 text-xs text-white">
            {events.length}
          </span>
        )}
      </div>
      <div className="flex min-w-0 flex-1 items-center justify-between gap-1 sm:block">
        <div className="flex min-w-0 items-center gap-1 font-medium">
          {warning && <LuTriangleAlert className="shrink-0 text-orange-400" />}
          <span className="truncate">{title}</span>
        </div>
        <div className="truncate text-xs text-muted-foreground sm:mt-1">
          <span className="smart-capitalize">
            {count === 1
              ? cameraName
              : t("menu.live.cameras.count", { ns: "common", count })}
          </span>{" "}
          · {time}
        </div>
      </div>
    </Link>
  );
}
