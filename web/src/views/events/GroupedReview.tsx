import { useApiHost } from "@/api";
import CalendarFilterButton from "@/components/filter/CalendarFilterButton";
import ReviewActionGroup from "@/components/filter/ReviewActionGroup";
import ReviewFilterGroup from "@/components/filter/ReviewFilterGroup";
import ActivityIndicator from "@/components/indicators/activity-indicator";
import BookmarkButton from "@/components/library/BookmarkButton";
import PreviewThumbnailPlayer from "@/components/player/PreviewThumbnailPlayer";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Toaster } from "@/components/ui/sonner";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { resolveCameraName } from "@/hooks/use-camera-friendly-name";
import { use24HourTime, useTimezone } from "@/hooks/use-date-utils";
import useKeyboardListener from "@/hooks/use-keyboard-listener";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { cn } from "@/lib/utils";
import { FilterList, LAST_24_HOURS_KEY } from "@/types/filter";
import { FrigateConfig } from "@/types/frigateConfig";
import { REVIEW_PADDING, ReviewSegment, ReviewSeverity } from "@/types/review";
import { getEndOfDayTimestamp } from "@/utils/dateUtil";
import {
  groupReviews,
  reviewHourFormatter,
  reviewLabels,
} from "@/utils/groupReviews";
import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  LuCheck,
  LuChevronLeft,
  LuChevronRight,
  LuClock,
  LuGrid2X2,
  LuLayers,
  LuPlay,
  LuRefreshCw,
  LuUndo2,
  LuVideo,
  LuTriangleAlert,
  LuX,
} from "react-icons/lu";
import { Link } from "react-router-dom";
import type { EventViewProps } from "./EventView";

export type ReviewPosition = {
  focusId?: string;
  hour?: number;
  detail?: boolean;
};

export type GroupedReviewProps = {
  groupedSeverity: ReviewSeverity | "all";
  setGroupedSeverity: (severity: ReviewSeverity | "all") => void;
  timeline: boolean;
  setTimeline: (value: boolean) => void;
  position: ReviewPosition;
  setPosition: (value: ReviewPosition) => void;
  setItemsReviewed: (ids: string[], reviewed: boolean) => Promise<boolean>;
};

type Props = GroupedReviewProps &
  Pick<
    EventViewProps,
    | "reviewSummary"
    | "recordingsSummary"
    | "filter"
    | "updateFilter"
    | "onOpenRecording"
    | "timeRange"
    | "relevantPreviews"
    | "showReviewed"
    | "setShowReviewed"
    | "pullLatestData"
  > & {
    reviews?: ReviewSegment[];
    config: FrigateConfig;
    filterList: FilterList;
    onExport: (id: string) => void;
  };

type Change = {
  ids: string[];
  reviewed: boolean;
  position: ReviewPosition;
};

const ALERT = "bg-severity_alert";
const DETECTION = "bg-severity_detection";

export default function GroupedReview({
  config,
  reviews,
  groupedSeverity: severity,
  setGroupedSeverity: setSeverity,
  setTimeline,
  reviewSummary,
  recordingsSummary,
  filter,
  filterList,
  updateFilter,
  onExport,
  timeRange,
  relevantPreviews,
  onOpenRecording,
  position,
  setPosition,
  showReviewed,
  setShowReviewed,
  setItemsReviewed,
  pullLatestData,
}: Props) {
  const { t, i18n } = useTranslation(["views/groupedReview", "views/events"]);
  const apiHost = useApiHost();
  const timezone = useTimezone(config);
  const is24Hour = use24HourTime(config);
  const [gap = 60, setGap] = useUserPersistence("reviewGroupGap", 60);
  const [changes, setChanges] = useState<Change[]>([]);
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<ReviewSegment[]>([]);
  const activeRow = useRef<HTMLButtonElement>(null);
  const activeThumb = useRef<HTMLButtonElement>(null);

  const format = useMemo(() => {
    const options: Intl.DateTimeFormatOptions = {
      hour: "2-digit",
      minute: "2-digit",
      timeZone: timezone,
      hourCycle: is24Hour ? "h23" : "h12",
    };
    const minute = new Intl.DateTimeFormat(i18n.language, options);
    const second = new Intl.DateTimeFormat(i18n.language, {
      ...options,
      second: "2-digit",
    });
    return (ts: number, seconds = false) =>
      (seconds ? second : minute).format(ts * 1000);
  }, [timezone, is24Hour, i18n.language]);

  const { hour, focusId } = position;
  const allGroups = useMemo(
    () => groupReviews(reviews ?? [], gap),
    [reviews, gap],
  );
  const { groups, visible, bins, counts } = useMemo(() => {
    const getHour = reviewHourFormatter(
      timezone ?? Intl.DateTimeFormat().resolvedOptions().timeZone,
    );
    const bins = Array.from({ length: 24 }, () => ({ alert: 0, detection: 0 }));
    const counts = { all: 0, alert: 0, detection: 0 };
    // Group first so a status change or severity filter cannot join two groups.
    const groups = allGroups
      .map((group) =>
        group.filter((review) => {
          const kind = review.severity;
          if (
            kind === "significant_motion" ||
            (!showReviewed && review.has_been_reviewed)
          )
            return false;
          const bucket = getHour(review);
          const matches = severity === "all" || severity === kind;
          if (matches) bins[bucket][kind]++;
          if (hour != null && hour !== bucket) return false;
          counts[kind]++;
          counts.all++;
          return matches;
        }),
      )
      .filter((group) => group.length);
    return { groups, visible: groups.flat(), bins, counts };
  }, [allGroups, showReviewed, severity, hour, timezone]);
  const peak = Math.max(1, ...bins.map((bin) => bin.alert + bin.detection));
  const index = Math.max(
    0,
    groups.findIndex((group) => group.some((review) => review.id === focusId)),
  );
  const group = groups[index] ?? [];
  const detail = position.detail
    ? group.find((review) => review.id === focusId)
    : undefined;
  const first = group[0];
  const lastEnd = Math.max(
    ...group.map((item) => item.end_time ?? item.start_time),
  );
  const progress =
    reviews?.filter((item) => item.has_been_reviewed).length ?? 0;
  const inFocus = detail ? [detail] : group;
  const finished = (selected.length ? selected : inFocus).filter(
    (item) => item.end_time,
  );
  const pending = finished.filter((item) => !item.has_been_reviewed);
  const hasFilter =
    hour != null ||
    !showReviewed ||
    severity !== "all" ||
    filter?.cameras?.length ||
    filter?.zones?.length ||
    filter?.labels?.length;
  const selectGroup = (i: number) => {
    const target = groups[i]?.[0];
    if (target) setPosition({ hour, focusId: target.id });
  };

  useEffect(() => {
    activeRow.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
    activeThumb.current?.scrollIntoView({
      block: "nearest",
      inline: "nearest",
    });
  }, [first?.id, detail?.id, index]);

  useEffect(() => {
    setSelected([]);
    setChanges([]);
  }, [filter, hour, severity, showReviewed]);

  function advance(skipReviewed = false) {
    if (detail) {
      const next = group
        .slice(group.indexOf(detail) + 1)
        .find((item) => !skipReviewed || !item.has_been_reviewed);
      if (next) {
        setPosition({ hour, focusId: next.id, detail: true });
        return;
      }
    }
    for (let j = 1; j <= groups.length; j++) {
      const target = (index + j) % groups.length;
      if (
        !skipReviewed ||
        groups[target].some(
          (item) =>
            !item.has_been_reviewed && item.end_time && !inFocus.includes(item),
        )
      ) {
        selectGroup(target);
        return;
      }
    }
    setPosition({ hour, focusId: first?.id });
  }

  async function mark(undo = false, swiped?: ReviewSegment) {
    if (busy) return;
    const change = undo
      ? changes.at(-1)
      : {
          ids: swiped
            ? [swiped.id]
            : (pending.length ? pending : finished).map((item) => item.id),
          reviewed: !!swiped || pending.length > 0,
          position: { ...position, focusId: detail?.id ?? first?.id },
        };
    if (!change?.ids.length) return;
    setBusy(true);
    const ok = await setItemsReviewed(
      change.ids,
      undo ? !change.reviewed : change.reviewed,
    );
    setBusy(false);
    if (!ok) return;
    setSelected([]);
    if (undo) {
      setChanges((history) => history.slice(0, -1));
      setPosition(change.position);
    } else {
      setChanges((history) => [...history, change]);
      if (!swiped && !selected.length && change.reviewed) advance(true);
    }
  }

  function openRecording(review: ReviewSegment, details = false) {
    onOpenRecording({
      camera: review.camera,
      severity: review.severity,
      startTime: Math.max(timeRange.after, review.start_time - REVIEW_PADDING),
      timelineType: details ? "detail" : undefined,
    });
  }
  function activate(review: ReviewSegment, multi: boolean) {
    if (multi || selected.length) {
      setSelected((prev) =>
        prev.some((item) => item.id === review.id)
          ? prev.filter((item) => item.id !== review.id)
          : [...prev, review],
      );
    } else if (detail) openRecording(review);
    else setPosition({ hour, focusId: review.id, detail: true });
  }
  function selectAll() {
    setSelected(selected.length === visible.length ? [] : visible);
  }

  useKeyboardListener(
    ["a", "j", "r", "u", "Escape", "ArrowLeft", "ArrowRight"],
    (key, modifiers) => {
      if (
        !modifiers.down ||
        modifiers.repeat ||
        document.querySelector(
          '[role="dialog"],[role="alertdialog"],[role="listbox"],[role="menu"]',
        )
      )
        return false;
      if (modifiers.ctrl) {
        if (key !== "a") return false;
        selectAll();
      } else {
        switch (key) {
          case "r":
            mark();
            break;
          case "u":
            mark(true);
            break;
          case "j":
            advance();
            break;
          case "ArrowLeft":
          case "ArrowRight":
            if (document.activeElement?.closest('[role="radiogroup"]'))
              return false;
            selectGroup(index + (key === "ArrowLeft" ? -1 : 1));
            break;
          case "Escape":
            if (selected.length) setSelected([]);
            else if (detail) selectGroup(index);
            else return false;
            break;
          default:
            return false;
        }
      }
      return true;
    },
  );

  const summary = reviewSummary?.[LAST_24_HOURS_KEY];
  const fresh =
    !filter?.after &&
    reviews &&
    summary &&
    summary.total_alert + summary.total_detection > reviews.length;
  const tabs = [
    ["all", t("all")],
    ["alert", t("alerts", { ns: "views/events" })],
    ["detection", t("detections", { ns: "views/events" })],
    ["significant_motion", t("motion.label", { ns: "views/events" })],
  ] as const;

  return (
    <div className="flex size-full flex-col overflow-hidden text-xs tabular-nums">
      <Toaster closeButton />
      <div className="flex shrink-0 items-center gap-2 border-b px-2 py-1.5 sm:px-4">
        <div className="[&_button]:h-8 [&_button]:px-2 [&_button]:text-xs [&_button_div]:block">
          <CalendarFilterButton
            reviewSummary={reviewSummary}
            recordingsSummary={recordingsSummary}
            day={filter?.after ? new Date(filter.after * 1000) : undefined}
            updateSelectedDay={(date) => {
              setPosition({});
              updateFilter({
                ...filter,
                after: date ? date.getTime() / 1000 : undefined,
                before: date ? getEndOfDayTimestamp(date) : undefined,
              });
            }}
          />
        </div>
        <Button
          size="sm"
          className="h-8 gap-1 px-2 text-xs"
          title={t("timeline")}
          aria-label={t("timeline")}
          onClick={() => setTimeline(true)}
        >
          <LuClock />
          <span className="hidden sm:inline">{t("timeline")}</span>
        </Button>
        <Button
          variant="ghost"
          size="icon"
          className="size-8"
          title={
            fresh
              ? t("newReviewItems.label", { ns: "views/events" })
              : t("refresh")
          }
          aria-label={
            fresh
              ? t("newReviewItems.label", { ns: "views/events" })
              : t("refresh")
          }
          onClick={pullLatestData}
        >
          <LuRefreshCw className={fresh ? "text-selected" : undefined} />
        </Button>
        <span className="ml-auto flex items-center gap-2 text-muted-foreground">
          <span
            className="size-4 rounded-full p-0.5"
            style={{
              background: `conic-gradient(hsl(var(--selected)) ${(progress / (reviews?.length || 1)) * 100}%, hsl(var(--border)) 0)`,
            }}
          >
            <span className="block size-full rounded-full bg-background" />
          </span>
          {t("reviewed", { progress, total: reviews?.length ?? 0 })}
        </span>
      </div>
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-1 px-2 pt-1.5 sm:px-4">
        <ToggleGroup
          type="single"
          size="sm"
          className="gap-0"
          value={severity}
          onValueChange={(value: ReviewSeverity | "all") => {
            if (value) setSeverity(value);
          }}
        >
          {tabs.map(([key, label]) => (
            <ToggleGroupItem
              key={key}
              value={key}
              aria-label={label}
              className="h-8 gap-1 px-1 text-[11px] text-muted-foreground data-[state=on]:bg-secondary data-[state=on]:text-foreground sm:px-2 sm:text-xs"
            >
              {(key === "alert" || key === "detection") && (
                <span
                  className={cn(
                    "hidden size-2 rounded-full sm:block",
                    key === "alert" ? ALERT : DETECTION,
                  )}
                />
              )}
              {label}
              {key !== "significant_motion" && (
                <b className="font-medium text-foreground">{counts[key]}</b>
              )}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <div className="ml-auto [&_button]:h-8 [&_button]:px-2 [&_button]:text-xs">
          <ReviewFilterGroup
            filters={["cameras", "general"]}
            filter={filter}
            filterList={filterList}
            showReviewed={showReviewed}
            setShowReviewed={setShowReviewed}
            motionOnly={false}
            setMotionOnly={() => {}}
            onUpdateFilter={(value) => {
              setPosition({});
              updateFilter(value);
            }}
          />
        </div>
      </div>
      <div className="flex shrink-0 px-2 py-1.5 sm:px-4">
        {bins.map(({ alert, detection }, i) => {
          const total = alert + detection;
          const caption = t("filterTime", {
            time: `${String(i).padStart(2, "0")}:00`,
            alerts: alert,
            detections: detection,
          });
          return (
            <button
              type="button"
              key={i}
              title={caption}
              aria-label={caption}
              aria-pressed={i === hour}
              disabled={total === 0 && hour !== i}
              className={cn(
                "group flex h-16 min-w-0 flex-1 flex-col items-center justify-end rounded text-[9px] text-muted-foreground enabled:hover:bg-secondary sm:h-[78px] sm:text-[11px]",
                hour === i &&
                  "bg-selected/15 text-selected ring-1 ring-inset ring-selected",
              )}
              onClick={() => setPosition({ hour: i === hour ? undefined : i })}
            >
              <div className="flex h-9 w-4/5 max-w-9 flex-col justify-end sm:h-11">
                {total > 0 ? (
                  <>
                    <span className="font-medium">{total}</span>
                    <div
                      className={cn(DETECTION, "shrink-0 rounded-t-sm")}
                      style={{ height: `${(detection / peak) * 100}%` }}
                    />
                    <div
                      className={cn(
                        ALERT,
                        "shrink-0",
                        !detection && "rounded-t-sm",
                      )}
                      style={{ height: `${(alert / peak) * 100}%` }}
                    />
                  </>
                ) : (
                  <div className="h-0.5 bg-border" />
                )}
              </div>
              <span className={cn("mt-1", i % 2 && "invisible sm:visible")}>
                {String(i).padStart(2, "0")}
              </span>
            </button>
          );
        })}
      </div>
      <div className="relative flex min-h-11 shrink-0 flex-wrap items-center gap-2 border-y px-2 py-1 sm:px-4">
        {selected.length ? (
          <ReviewActionGroup
            selectedReviews={selected}
            setSelectedReviews={setSelected}
            totalItems={visible.length}
            onSelectAllReviews={selectAll}
            onExport={onExport}
            pullLatestData={pullLatestData}
          />
        ) : (
          <>
            <span className="font-semibold sm:text-sm">
              {gap
                ? t("groupCount", { count: groups.length })
                : t("eventCount", { count: visible.length })}
            </span>
            {hour != null && (
              <Button
                size="sm"
                className="h-7 gap-1 px-1.5 text-xs"
                onClick={() => setPosition({})}
              >
                {String(hour).padStart(2, "0")}:00 <LuX />
              </Button>
            )}
            {!!hasFilter && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 px-1 text-xs"
                onClick={() => {
                  setPosition({});
                  setShowReviewed(true);
                  setSeverity("all");
                  updateFilter({
                    after: filter?.after,
                    before: filter?.before,
                  });
                }}
              >
                {t("clear")}
              </Button>
            )}
            <label className="ml-auto flex cursor-pointer items-center gap-1.5 text-muted-foreground sm:mr-2">
              <Checkbox
                checked={!showReviewed}
                onCheckedChange={(value) => setShowReviewed(!value)}
              />
              {t("pending")}
            </label>
            <Select
              value={String(gap)}
              onValueChange={(value) => setGap(Number(value))}
            >
              <SelectTrigger
                className="h-8 w-auto gap-1 px-2 text-xs"
                aria-label={t("changeGap")}
              >
                <LuLayers className="hidden sm:inline" />
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {[60, 30, 0].map((s) => (
                  <SelectItem key={s} value={String(s)}>
                    {s ? t("seconds", { seconds: s }) : t("off")}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </>
        )}
      </div>
      {!reviews ? (
        <ActivityIndicator />
      ) : !first ? (
        <div className="flex flex-1 items-center justify-center text-base text-muted-foreground">
          {t("empty")}
        </div>
      ) : (
        <div className="flex min-h-0 flex-1 flex-col sm:flex-row">
          <div className="flex shrink-0 gap-1 overflow-x-auto border-b bg-card p-1.5 sm:w-[30%] sm:max-w-[330px] sm:flex-col sm:overflow-y-auto sm:border-b-0 sm:border-r">
            {groups.map((items, i) => {
              const representative =
                items.find((x) => x.severity === "alert") ?? items[0];
              const name = reviewLabels(items);
              return (
                <button
                  key={items[0].id}
                  type="button"
                  aria-current={i === index}
                  ref={i === index ? activeRow : undefined}
                  className={cn(
                    "flex w-36 shrink-0 items-center gap-2 rounded-md border border-transparent p-1 text-left sm:w-full sm:p-2",
                    index === i
                      ? "border-selected/40 bg-selected/15"
                      : "hover:bg-secondary",
                  )}
                  onClick={() => selectGroup(i)}
                >
                  <img
                    className="aspect-square w-[30%] max-w-24 rounded object-cover sm:aspect-[1.5]"
                    alt=""
                    loading="lazy"
                    src={
                      apiHost +
                      representative.thumb_path.replace("/media/frigate/", "")
                    }
                  />
                  <span className="min-w-0 flex-1">
                    <span
                      className={cn(
                        "flex items-center gap-1 font-semibold sm:text-sm",
                        index === i && "text-selected",
                      )}
                    >
                      {format(items[0].start_time)}
                      {items.every((r) => r.has_been_reviewed) && (
                        <LuCheck className="text-selected" />
                      )}
                    </span>
                    <span
                      className="block truncate text-muted-foreground"
                      title={name}
                    >
                      {name}
                    </span>
                  </span>
                  <span className="rounded bg-secondary px-1.5 py-0.5">
                    {items.length}
                  </span>
                </button>
              );
            })}
          </div>
          <div className="flex min-h-0 min-w-0 flex-1 flex-col">
            <div className="flex shrink-0 items-center justify-between gap-2 px-2 py-2 sm:px-4 sm:py-3">
              <div className="min-w-0">
                <h2 className="truncate text-sm font-semibold tracking-tight md:text-lg">
                  {detail
                    ? resolveCameraName(config, detail.camera)
                    : format(first.start_time, true) +
                      (group.length > 1 ? " – " + format(lastEnd, true) : "")}
                </h2>
                <p className="truncate text-muted-foreground">
                  {detail
                    ? reviewLabels([detail])
                    : [
                        t("eventCount", { count: group.length }),
                        t("cameraCount", {
                          count: new Set(group.map((x) => x.camera)).size,
                        }),
                        t("alertCount", {
                          count: group.filter((x) => x.severity === "alert")
                            .length,
                        }),
                      ].join(" · ")}
                </p>
              </div>
              {detail ? (
                <Button
                  size="sm"
                  className="gap-1 text-xs"
                  onClick={() => selectGroup(index)}
                >
                  <LuGrid2X2 />
                  {t("overview")}
                </Button>
              ) : (
                <div className="flex gap-1">
                  <Button
                    aria-label={t("prev")}
                    size="icon"
                    className="size-8"
                    disabled={!index}
                    onClick={() => selectGroup(index - 1)}
                  >
                    <LuChevronLeft />
                  </Button>
                  <Button
                    aria-label={t("next")}
                    size="icon"
                    className="size-8"
                    disabled={index >= groups.length - 1}
                    onClick={() => selectGroup(index + 1)}
                  >
                    <LuChevronRight />
                  </Button>
                </div>
              )}
            </div>
            <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-2 pb-2 sm:px-4">
              <ReviewSheet key={first.id} count={inFocus.length}>
                {inFocus.map((item) => {
                  const name = resolveCameraName(config, item.camera);
                  const active = selected.some((r) => r.id === item.id);
                  const stamp = format(item.start_time, true);
                  return (
                    <div
                      key={item.id}
                      data-start={item.start_time}
                      tabIndex={0}
                      role="button"
                      title={item.data.metadata?.title || reviewLabels([item])}
                      aria-label={t("open", { camera: name, time: stamp })}
                      aria-pressed={active}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          activate(item, e.metaKey || e.ctrlKey);
                        }
                      }}
                      className={cn(
                        "review-item relative isolate aspect-video w-full overflow-hidden rounded-md bg-black outline-offset-1 hover:outline hover:outline-1 hover:outline-selected",
                        active && "ring-2 ring-selected",
                      )}
                    >
                      <PreviewThumbnailPlayer
                        review={item}
                        timeRange={timeRange}
                        allPreviews={relevantPreviews}
                        onSwipeReviewed={
                          selected.length
                            ? undefined
                            : (item) => mark(false, item)
                        }
                        onClick={activate}
                      >
                        <span className="pointer-events-none absolute left-1.5 top-1.5 rounded bg-black/65 px-1 py-0.5 text-[10px] text-white sm:text-xs">
                          {stamp}
                          {!!item.data.metadata?.potential_threat_level && (
                            <LuTriangleAlert className="ml-1 inline text-severity_alert" />
                          )}
                        </span>
                        <span className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center gap-1.5 bg-gradient-to-t from-black/90 to-transparent px-2 pb-1.5 pt-5 text-[11px] font-medium text-white sm:text-xs">
                          <span
                            className={cn(
                              "size-2 shrink-0 rounded-full",
                              item.severity === "alert" ? ALERT : DETECTION,
                            )}
                          />
                          <span className="truncate">{name}</span>
                          {!item.end_time && <span>{t("ongoing")}</span>}
                          {(item.has_been_reviewed || active) && (
                            <LuCheck className="ml-auto" />
                          )}
                        </span>
                      </PreviewThumbnailPlayer>
                    </div>
                  );
                })}
              </ReviewSheet>
              {detail && (
                <>
                  <div className="flex shrink-0 gap-1.5 overflow-x-auto py-2">
                    {group.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        ref={detail === item ? activeThumb : undefined}
                        className={cn(
                          "w-1/5 max-w-28 shrink-0 overflow-hidden rounded border-2",
                          item === detail
                            ? "border-selected"
                            : "border-transparent",
                        )}
                        onClick={() =>
                          setPosition({ hour, focusId: item.id, detail: true })
                        }
                      >
                        <img
                          className="aspect-video w-full object-cover"
                          alt={
                            resolveCameraName(config, item.camera) +
                            " " +
                            format(item.start_time, true)
                          }
                          src={
                            apiHost +
                            item.thumb_path.replace("/media/frigate/", "")
                          }
                        />
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      size="sm"
                      className="gap-1 px-2 text-xs"
                      onClick={() => openRecording(detail)}
                    >
                      <LuPlay />
                      {t("play")}
                    </Button>
                    <BookmarkButton item={detail} />
                    <Button size="sm" className="gap-1 px-2 text-xs" asChild>
                      <Link to={`/#${detail.camera}`}>
                        <LuVideo />
                        {t("live")}
                      </Link>
                    </Button>
                    <Button
                      size="sm"
                      className="px-2 text-xs"
                      onClick={() => openRecording(detail, true)}
                    >
                      {t("details")}
                    </Button>
                  </div>
                </>
              )}
            </div>
            <div className="flex shrink-0 items-center justify-end gap-2 border-t p-2 sm:px-4">
              <Button
                size="sm"
                variant="ghost"
                className="mr-auto gap-1 px-1 text-xs"
                onClick={() => mark(true)}
                disabled={busy || !changes.length}
              >
                <LuUndo2 />
                {t("undo")}
              </Button>
              <Button
                size="sm"
                className="gap-1 px-2 text-xs"
                onClick={() => advance()}
                disabled={
                  groups.length === 1 && (!detail || group.length === 1)
                }
              >
                {t("skip")}
                <LuChevronRight />
              </Button>
              <Button
                size="sm"
                variant="select"
                className="gap-1 px-2 text-xs"
                onClick={() => mark()}
                disabled={busy || !finished.length}
              >
                <LuCheck />
                {pending.length
                  ? t("mark", { count: pending.length })
                  : finished.length
                    ? t("reopen", { count: finished.length })
                    : t("ongoing")}
              </Button>
            </div>
          </div>
        </div>
      )}
      {!first && changes.length > 0 && (
        <Button
          size="sm"
          className="m-2 self-center"
          disabled={busy}
          onClick={() => mark(true)}
        >
          {t("undo")}
        </Button>
      )}
      {!!gap && (
        <div className="hidden border-t px-4 py-2 text-muted-foreground md:block">
          {t("gapHint")}
        </div>
      )}
    </div>
  );
}

/** Fit whole frames above the actions. Scroll only if fitting all of them would make camera names illegible. */
function ReviewSheet({
  count,
  children,
}: {
  count: number;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [layout, setLayout] = useState({ columns: 1, width: 0 });
  const gap = 6;

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      const maximum = Math.min(
        count,
        Math.max(1, Math.floor((width + gap) / (140 + gap))),
      );
      let bestWidth = 0,
        columns = maximum;
      for (let i = maximum; i >= 1; i--) {
        const rows = Math.ceil(count / i);
        const tileWidth = Math.min(
          (width + gap) / i - gap,
          (((height + gap) / rows - gap) * 16) / 9,
        );
        if (tileWidth > bestWidth) {
          bestWidth = tileWidth;
          columns = i;
        }
      }
      setLayout({
        columns,
        width: Math.floor(
          bestWidth >= 140 ? (bestWidth + gap) * columns - gap : width,
        ),
      });
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [count]);

  return (
    <div ref={ref} className="min-h-24 flex-1 overflow-y-auto">
      <div
        className="mx-auto grid"
        style={{
          gridTemplateColumns: "repeat(" + layout.columns + ", minmax(0, 1fr))",
          maxWidth: layout.width || undefined,
          gap,
        }}
      >
        {children}
      </div>
    </div>
  );
}
