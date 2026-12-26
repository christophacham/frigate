import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import axios from "axios";
import { useFrigateReviews } from "@/api/ws";
import { AnimatedEventCard } from "@/components/card/AnimatedEventCard";
import { useAllowedCameras } from "@/hooks/use-allowed-cameras";
import { useTimezone } from "@/hooks/use-date-utils";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { FrigateConfig } from "@/types/frigateConfig";
import { ReviewSegment } from "@/types/review";
import { groupReviews, reviewHourFormatter } from "@/utils/groupReviews";
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { LuArrowRight, LuBell, LuCheck } from "react-icons/lu";
import { Link } from "react-router-dom";
import useSWR from "swr";

export default function RecentActivity({ cameras }: { cameras: string[] }) {
  const { t } = useTranslation([
    "views/live",
    "views/events",
    "views/groupedReview",
  ]);
  const [marking, setMarking] = useState<string>();
  const [markError, setMarkError] = useState(false);
  const { data: config } = useSWR<FrigateConfig>("config");
  const timezone = useTimezone(config);
  const allowed = useAllowedCameras();
  const [gap = 60] = useUserPersistence("reviewGroupGap", 60);
  const [visible] = useUserPersistence("showLiveActivity", true);
  const scope = cameras.filter(
    (name) =>
      allowed.includes(name) && config?.cameras[name]?.ui.review !== false,
  );
  const filter = scope.join(",");
  const { data, mutate, error } = useSWR<ReviewSegment[]>(
    visible && filter ? ["review", { cameras: filter }] : null,
    { refreshInterval: 60000 },
  );
  const update = useFrigateReviews();
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!visible || !filter) return;
    const tick = setInterval(() => setNow(Date.now() / 1000), 60000);
    return () => clearInterval(tick);
  }, [visible, filter]);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => {
    if (
      !visible ||
      !update ||
      !filter.split(",").includes(update.after.camera) ||
      timer.current !== undefined
    )
      return;
    // Coalesce simultaneous reports from multiple cameras.
    timer.current = setTimeout(() => {
      timer.current = undefined;
      mutate();
    }, 1500);
  }, [update, mutate, filter, visible]);
  useEffect(
    () => () => {
      clearTimeout(timer.current);
      timer.current = undefined;
    },
    [filter],
  );
  const { bins, peak, groups, items } = useMemo(() => {
    const hour = reviewHourFormatter(
      timezone ?? Intl.DateTimeFormat().resolvedOptions().timeZone,
    );
    const permitted = new Set(filter.split(","));
    const items = (data ?? []).filter(
      (x) =>
        permitted.has(x.camera) &&
        x.severity !== "significant_motion" &&
        Number.isFinite(x.start_time),
    );
    const bins = Array.from({ length: 24 }, () => ({
      alert: 0,
      detection: 0,
      total: 0,
    }));
    for (const event of items) {
      const bin = bins[hour(event)];
      if (event.severity === "alert") bin.alert++;
      else bin.detection++;
      bin.total++;
    }
    return {
      bins,
      peak: Math.max(1, ...bins.map((b) => b.total)),
      groups: groupReviews(items, gap).slice(0, 3),
      items,
    };
  }, [data, timezone, filter, gap]);
  if (!visible || !filter || (!data && !error)) return null;
  // Keep the most recent individual alerts available even when several cameras
  // triggered together and only one thumbnail represents the group.
  const alerts = items
    .filter(
      (x) =>
        x.severity === "alert" &&
        !x.has_been_reviewed &&
        x.start_time > now - 3600,
    )
    .slice(0, 10);
  async function markAlert(id: string) {
    if (marking) return;
    setMarking(id);
    setMarkError(false);
    try {
      await axios.post("reviews/viewed", { ids: [id], reviewed: true });
      await mutate(
        (current) =>
          current?.map((item) =>
            item.id === id ? { ...item, has_been_reviewed: true } : item,
          ),
        { revalidate: false },
      );
    } catch {
      setMarkError(true);
    } finally {
      setMarking(undefined);
    }
  }
  const reviewLink = (extra: Record<string, string> = {}) =>
    "/review?" + new URLSearchParams({ cameras: filter, ...extra });
  return (
    <section className="mt-2" aria-label={t("activity.title")}>
      <div className="flex flex-wrap items-center justify-between gap-1">
        <div className="flex items-baseline gap-2">
          <h2 className="text-base font-semibold tracking-tight md:text-lg">
            {t("activity.title")}
          </h2>
          <span className="hidden text-xs text-muted-foreground sm:inline">
            {t("activity.range")}
          </span>
          {!!alerts.length && (
            <Popover>
              <PopoverTrigger asChild>
                <Button
                  size="sm"
                  variant="ghost"
                  aria-label={t("activity.alerts")}
                  className="h-7 gap-1 px-1.5 text-xs text-severity_alert"
                >
                  <LuBell className="size-4" />
                  {alerts.length}
                </Button>
              </PopoverTrigger>
              <PopoverContent
                align="start"
                aria-label={t("activity.alerts")}
                className="scrollbar-container max-h-[min(65dvh,var(--radix-popover-content-available-height))] w-[min(23rem,95vw)] overflow-y-auto p-3"
              >
                <h3 className="text-sm font-semibold">
                  {t("activity.alerts")}
                </h3>
                {markError && (
                  <p role="alert" className="text-sm text-danger">
                    {t("updateFailed", { ns: "views/groupedReview" })}
                  </p>
                )}
                <div className="mt-1 divide-y">
                  {alerts.map((item) => (
                    <div key={item.id} className="flex items-center gap-2 py-2">
                      <AnimatedEventCard
                        events={[item]}
                        playOnIntent
                        to={"/review?id=" + encodeURIComponent(item.id)}
                      />
                      <Button
                        size="icon"
                        variant="ghost"
                        className="ml-auto size-9 shrink-0"
                        disabled={!!marking}
                        onClick={() => markAlert(item.id)}
                        title={t("markAsReviewed", { ns: "views/events" })}
                        aria-label={t("markAsReviewed", { ns: "views/events" })}
                      >
                        <LuCheck className="size-4" />
                      </Button>
                    </div>
                  ))}
                </div>
              </PopoverContent>
            </Popover>
          )}
        </div>
        {!!items.length && (
          <Link
            className="flex items-center gap-1 text-xs font-medium text-selected hover:underline sm:text-sm"
            to={reviewLink()}
          >
            {t("activity.review", { count: items.length })}
            <LuArrowRight />
          </Link>
        )}
      </div>
      {!items.length ? (
        <p className="py-3 text-sm text-muted-foreground">
          {error ? t("activity.error") : t("activity.empty")}
        </p>
      ) : (
        <>
          <div
            className="my-1.5 grid grid-cols-[repeat(24,minmax(0,1fr))] border-y py-1"
            data-testid="activity-hours"
          >
            {bins.map(({ total, alert, detection }, hour) => {
              const label = String(hour).padStart(2, "0");
              const desc = t("activity.hour", {
                hour: label,
                alerts: alert,
                detections: detection,
              });
              const bar = (
                <>
                  <span className="mx-auto flex h-6 w-[84%] max-w-10 flex-col justify-end">
                    {total ? (
                      <>
                        <span
                          className="rounded-t-sm bg-severity_detection"
                          style={{
                            height: `${(100 * detection) / peak}%`,
                          }}
                        />
                        <span
                          className={
                            detection
                              ? "bg-severity_alert"
                              : "rounded-t-sm bg-severity_alert"
                          }
                          style={{ height: `${(100 * alert) / peak}%` }}
                        />
                      </>
                    ) : (
                      <span className="h-0.5 bg-border" />
                    )}
                  </span>
                  <span className="mt-1 text-[10px] tabular-nums max-sm:group-even:invisible sm:text-xs">
                    {label}
                  </span>
                </>
              );
              const styling =
                "group flex flex-col items-center rounded text-muted-foreground";
              return total ? (
                <Link
                  key={hour}
                  to={reviewLink({ hour: String(hour) })}
                  className={styling + " hover:bg-muted hover:text-foreground"}
                  aria-label={desc}
                  title={desc}
                >
                  {bar}
                </Link>
              ) : (
                <div key={hour} className={styling}>
                  {bar}
                </div>
              );
            })}
          </div>
          <div className="grid gap-2 sm:grid-cols-3 sm:gap-4">
            {groups.map((group) => (
              <AnimatedEventCard
                key={group[0].id}
                events={group}
                to={reviewLink({ focus: group[0].id })}
              />
            ))}
          </div>
        </>
      )}
    </section>
  );
}
