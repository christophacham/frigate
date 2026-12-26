import useSWR from "swr";
import { FrigateStats } from "@/types/stats";
import { useEffect, useMemo, useRef, useState } from "react";
import TimeAgo from "@/components/dynamic/TimeAgo";
import { AdministrationTabs } from "@/components/AdministrationTabs";
import { isDesktop } from "react-device-detect";
import GeneralMetrics from "@/views/system/GeneralMetrics";
import StorageMetrics from "@/views/system/StorageMetrics";
import useOptimisticState from "@/hooks/use-optimistic-state";
import CameraMetrics from "@/views/system/CameraMetrics";
import { useHashState } from "@/hooks/use-overlay-state";
import { Toaster } from "@/components/ui/sonner";
import { FrigateConfig } from "@/types/frigateConfig";
import EnrichmentMetrics from "@/views/system/EnrichmentMetrics";
import HealthMetrics from "@/views/system/HealthMetrics";
import NoticeFilterButton from "@/components/health/NoticeFilterButton";
import { DEFAULT_NOTICE_FILTER, NoticeFilter } from "@/types/health";
import { useTranslation } from "react-i18next";
const allMetrics = [
  "health",
  "cameras",
  "storage",
  "general",
  "enrichments",
] as const;
type SystemMetric = (typeof allMetrics)[number];

function System() {
  const { t } = useTranslation(["views/system"]);
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });

  const metrics = useMemo(() => {
    const metrics = [...allMetrics];

    if (
      !config?.semantic_search.enabled &&
      !config?.lpr.enabled &&
      !config?.face_recognition.enabled
    ) {
      const index = metrics.indexOf("enrichments");
      metrics.splice(index, 1);
    }

    return metrics;
  }, [config]);

  // stats page

  const [page, setPage] = useHashState<SystemMetric>();
  // useHashState yields "" with no hash, which ?? would not catch
  const [pageToggle, setPageToggle] = useOptimisticState(
    page && metrics.includes(page) ? page : "health",
    setPage,
    100,
  );
  const [lastUpdated, setLastUpdated] = useState<number>(
    Math.floor(Date.now() / 1000),
  );
  const [noticeFilter, setNoticeFilter] = useState<NoticeFilter>(
    DEFAULT_NOTICE_FILTER,
  );

  // Track which tabs have been visited so we can keep them mounted after first visit.
  // Using a ref updated during render avoids extra render cycles from state/effects.
  const visitedTabsRef = useRef(new Set<string>());
  visitedTabsRef.current.add(pageToggle);
  const visitedTabs = visitedTabsRef.current;

  useEffect(() => {
    if (pageToggle) {
      document.title = t("documentTitle." + pageToggle);
    }
  }, [pageToggle, t]);

  // stats collection

  const { data: statsSnapshot } = useSWR<FrigateStats>("stats", {
    revalidateOnFocus: false,
  });

  return (
    <div className="flex size-full flex-col p-3 md:p-5">
      <Toaster position="top-center" />
      <div className="mb-4 flex min-h-9 items-center justify-between gap-3">
        <h1 className="text-xl font-semibold tracking-tight md:text-2xl">
          {t("title")}
        </h1>
        <div className="flex items-center gap-3 text-xs text-muted-foreground">
          {statsSnapshot && <span>{statsSnapshot.service.version}</span>}
          {pageToggle === "health" ? (
            <NoticeFilterButton
              filter={noticeFilter}
              onFilterChange={setNoticeFilter}
            />
          ) : (
            <div>
              {isDesktop && t("lastRefreshed")}
              <TimeAgo time={lastUpdated * 1000} dense />
            </div>
          )}
        </div>
      </div>
      <div className="border-b border-border pb-3">
        <AdministrationTabs<SystemMetric>
          value={pageToggle}
          onChange={setPageToggle}
          items={metrics.map((value) => ({
            value,
            label:
              value === "general"
                ? t("health.hardware.title")
                : t(value + ".title"),
          }))}
        />
      </div>
      {visitedTabs.has("health") && (
        <div className={pageToggle == "health" ? "contents" : "hidden"}>
          <HealthMetrics noticeFilter={noticeFilter} />
        </div>
      )}
      {visitedTabs.has("general") && (
        <div className={pageToggle == "general" ? "contents" : "hidden"}>
          <GeneralMetrics
            lastUpdated={lastUpdated}
            setLastUpdated={setLastUpdated}
            isActive={pageToggle == "general"}
          />
        </div>
      )}
      {metrics.includes("enrichments") && visitedTabs.has("enrichments") && (
        <div className={pageToggle == "enrichments" ? "contents" : "hidden"}>
          <EnrichmentMetrics
            lastUpdated={lastUpdated}
            setLastUpdated={setLastUpdated}
            isActive={pageToggle == "enrichments"}
          />
        </div>
      )}
      {visitedTabs.has("storage") && (
        <div className={pageToggle == "storage" ? "contents" : "hidden"}>
          <StorageMetrics setLastUpdated={setLastUpdated} />
        </div>
      )}
      {visitedTabs.has("cameras") && (
        <div className={pageToggle == "cameras" ? "contents" : "hidden"}>
          <CameraMetrics
            lastUpdated={lastUpdated}
            setLastUpdated={setLastUpdated}
            isActive={pageToggle == "cameras"}
          />
        </div>
      )}
    </div>
  );
}

export default System;
