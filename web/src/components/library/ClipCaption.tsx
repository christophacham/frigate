import TimeAgo from "@/components/dynamic/TimeAgo";
import { useCameraFriendlyName } from "@/hooks/use-camera-friendly-name";
import { useFormattedTimestamp, useTimeFormat } from "@/hooks/use-date-utils";
import { FrigateConfig } from "@/types/frigateConfig";
import { ReviewSegment } from "@/types/review";
import { SearchResult } from "@/types/search";
import { getDurationFromTimestamps } from "@/utils/dateUtil";
import { reviewLabels } from "@/utils/groupReviews";
import { getTranslatedLabel } from "@/utils/i18n";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import BookmarkButton from "./BookmarkButton";

type Clip = SearchResult | ReviewSegment;

export function ClipOverlay({ item }: { item: Clip }) {
  const { data: config } = useSWR<FrigateConfig>("config");
  const { t } = useTranslation(["common"]);
  const timeFormat = useTimeFormat(config);
  const time = useFormattedTimestamp(
    item.start_time,
    t(`time.formattedTimestampHourMinuteSecond.${timeFormat}`),
    config?.ui.timezone,
  );
  const camera = useCameraFriendlyName(item.camera);
  return (
    <div className="pointer-events-none absolute inset-0 flex flex-col justify-between text-left text-white">
      <span className="m-1.5 w-fit rounded bg-black/65 px-1.5 py-0.5 text-[11px] tabular-nums">
        {time}
      </span>
      <span className="truncate bg-gradient-to-t from-black/90 to-transparent pb-1.5 pl-2 pr-7 pt-6 text-xs font-semibold smart-capitalize">
        {camera}
      </span>
    </div>
  );
}

export default function ClipCaption({
  item,
  children,
}: {
  item: Clip;
  children?: React.ReactNode;
}) {
  const { data: config } = useSWR<FrigateConfig>("config");
  const { t } = useTranslation(["common"]);
  const date = useFormattedTimestamp(
    item.start_time,
    t("time.formattedTimestampMonthDay"),
    config?.ui.timezone,
  );
  const duration = getDurationFromTimestamps(
    item.start_time,
    item.end_time ?? null,
    true,
  );
  const score =
    "label" in item
      ? (item.data.score ?? item.data.top_score ?? item.top_score)
      : undefined;
  const label =
    "severity" in item
      ? reviewLabels([item]) || item.camera
      : [
          getTranslatedLabel(item.label, item.data.type),
          item.sub_label ?? item.data.recognized_license_plate,
        ]
          .filter(Boolean)
          .join(" · ");
  return (
    <div className="flex items-center gap-1 pt-1.5">
      <div className="min-w-0 flex-1">
        <div
          title={label}
          className="truncate text-sm font-semibold smart-capitalize"
        >
          {label}
          {score != null && (
            <span className="ml-1.5 text-xs font-normal text-muted-foreground">
              {Math.floor(score * 100)}%
            </span>
          )}
        </div>
        <div className="flex flex-wrap gap-x-1 text-xs text-muted-foreground">
          <span>{date}</span>
          {item.end_time && (
            <span>
              · <TimeAgo time={item.start_time * 1000} dense />
            </span>
          )}
          {duration && <span>· {duration}</span>}
        </div>
      </div>
      {children}
      <BookmarkButton item={item} />
    </div>
  );
}
