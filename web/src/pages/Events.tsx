import ActivityIndicator from "@/components/indicators/activity-indicator";
import useApiFilter from "@/hooks/use-api-filter";
import { useAllowedCameras } from "@/hooks/use-allowed-cameras";
import { useCameraPreviews } from "@/hooks/use-camera-previews";
import { useTimezone } from "@/hooks/use-date-utils";
import { useOverlayState, useSearchEffect } from "@/hooks/use-overlay-state";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { FrigateConfig } from "@/types/frigateConfig";
import { RecordingStartingPoint } from "@/types/record";
import {
  RecordingsSummary,
  REVIEW_PADDING,
  ReviewFilter,
  ReviewSegment,
  ReviewSeverity,
  ReviewSummary,
  SegmentedReviewData,
} from "@/types/review";
import { TimelineType } from "@/types/timeline";
import {
  getBeginningOfDayTimestamp,
  getEndOfDayTimestamp,
} from "@/utils/dateUtil";
import {
  parseRecordingReviewLink,
  RECORDING_REVIEW_LINK_PARAM,
} from "@/utils/recordingReviewUrl";
import EventView from "@/views/events/EventView";
import type { ReviewPosition } from "@/views/events/GroupedReview";
import { useSearchParams } from "react-router-dom";
import MotionSearchView from "@/views/motion-search/MotionSearchView";
import { RecordingView } from "@/views/recording/RecordingView";
import { useFrigateReviews } from "@/api/ws";
import axios from "axios";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import useSWR from "swr";

export default function Events() {
  const { t } = useTranslation(["views/events", "views/groupedReview"]);

  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });
  const timezone = useTimezone(config);
  const allowedCameras = useAllowedCameras();

  // recordings viewer

  const [severity, setSeverity] = useOverlayState<ReviewSeverity | "all">(
    "severity",
    "all",
  );
  const [position, setPosition] = useState<ReviewPosition>({});
  const [timeline, setTimeline] = useState(false);

  const [showReviewed, setShowReviewed] = useUserPersistence(
    "showReviewed",
    true,
  );
  // Live includes reviewed activity. Open its links without hiding the target
  // or overwriting the user's usual queue preference.
  const [includeLinkedActivity, setIncludeLinkedActivity] = useState(false);

  const [recording, setRecording] = useOverlayState<
    RecordingStartingPoint | undefined
  >("recording", undefined, false);
  const [motionPreviewsCamera, setMotionPreviewsCamera] = useOverlayState<
    string | undefined
  >("motionPreviewsCamera", undefined);

  const [motionSearchCamera, setMotionSearchCamera] = useState<string | null>(
    null,
  );
  const [motionSearchDay, setMotionSearchDay] = useState<Date | undefined>(
    undefined,
  );

  const reviewCameras = useMemo(() => {
    if (!config?.cameras) {
      return [] as string[];
    }

    return Object.values(config.cameras)
      .filter(
        (conf) =>
          allowedCameras.includes(conf.name) && conf.ui?.review !== false,
      )
      .sort((aConf, bConf) => aConf.ui.order - bConf.ui.order)
      .map((conf) => conf.name);
  }, [allowedCameras, config?.cameras]);

  const selectedMotionSearchCamera = useMemo(() => {
    if (!motionSearchCamera) {
      return null;
    }

    if (reviewCameras.includes(motionSearchCamera)) {
      return motionSearchCamera;
    }

    return reviewCameras[0] ?? null;
  }, [motionSearchCamera, reviewCameras]);

  const motionSearchTimeRange = useMemo(() => {
    if (motionSearchDay) {
      return {
        after: getBeginningOfDayTimestamp(new Date(motionSearchDay)),
        before: getEndOfDayTimestamp(new Date(motionSearchDay)),
      };
    }

    const now = Date.now() / 1000;
    return {
      after: now - 86400,
      before: now,
    };
  }, [motionSearchDay]);

  const closeMotionSearch = useCallback(() => {
    setMotionSearchCamera(null);
    setMotionSearchDay(undefined);
    setBeforeTs(Date.now() / 1000);
  }, []);

  const handleMotionSearchCameraSelect = useCallback((camera: string) => {
    setMotionSearchCamera(camera);
  }, []);

  const handleMotionSearchDaySelect = useCallback((day: Date | undefined) => {
    if (day == undefined) {
      setMotionSearchDay(undefined);
      return;
    }

    const normalizedDay = new Date(day);
    normalizedDay.setHours(0, 0, 0, 0);
    setMotionSearchDay(normalizedDay);
  }, []);

  const [notificationTab, setNotificationTab] = useState<TimelineType>();

  const getReviewDayBounds = useCallback((date: Date) => {
    const now = Date.now() / 1000;
    return {
      after: getBeginningOfDayTimestamp(date),
      before: Math.min(getEndOfDayTimestamp(date), now),
    };
  }, []);

  useSearchEffect("tab", (tab: string) => {
    if (tab === "timeline" || tab === "events" || tab === "detail") {
      setNotificationTab(tab as TimelineType);
    }
    return true;
  });

  const [resolvingReview, setResolvingReview] = useState(false);
  useSearchEffect("id", (reviewId: string) => {
    setResolvingReview(true);
    axios
      .get(`review/${reviewId}`)
      .then((resp) => {
        if (resp.status == 200 && resp.data) {
          const startTime = resp.data.start_time - REVIEW_PADDING;
          const date = new Date(startTime * 1000);

          setReviewFilter(getReviewDayBounds(date));
          setRecording(
            {
              camera: resp.data.camera,
              startTime,
              severity: resp.data.severity,
              timelineType: notificationTab,
            },
            true,
          );
        }
      })
      .catch(() => {})
      .finally(() => setResolvingReview(false));

    return true;
  });

  const [startTime, setStartTime] = useState<number>();

  useEffect(() => {
    if (recording) {
      document.title = t("recordings.documentTitle");
    } else {
      document.title = t("documentTitle");
    }
  }, [recording, severity, t]);

  // review filter

  const [reviewFilter, setReviewFilter, reviewSearchParams] =
    useApiFilter<ReviewFilter>();

  // Consume all Live links together so one filter cannot overwrite another.
  const [params, setParams] = useSearchParams();
  useEffect(() => {
    const keys = [
      "cameras",
      "group",
      "labels",
      "zones",
      "day",
      "hour",
      "focus",
    ];
    if (!config || !keys.some((key) => params.has(key))) return;

    const list = (key: string) => params.get(key)?.split(",").filter(Boolean);
    const group = config.camera_groups?.[params.get("group") ?? ""];
    const date = new Date(Number(params.get("day")) * 1000);
    const hour = Number(params.get("hour"));
    setReviewFilter({
      ...(params.has("day") &&
      !isNaN(date.getTime()) &&
      date.getTime() <= Date.now()
        ? getReviewDayBounds(date)
        : {}),
      cameras:
        list("cameras") ??
        (group?.cameras.some((cam) => cam !== "birdseye")
          ? group.cameras
          : undefined),
      labels: list("labels"),
      zones: list("zones"),
    });
    setTimeline(false);
    setIncludeLinkedActivity(params.has("focus") || params.has("hour"));
    setPosition({
      focusId: params.get("focus") ?? undefined,
      hour:
        params.has("hour") && Number.isInteger(hour) && hour >= 0 && hour < 24
          ? hour
          : undefined,
    });
    const next = new URLSearchParams(params);
    keys.forEach((key) => next.delete(key));
    setParams(next, { replace: true });
  }, [config, getReviewDayBounds, params, setParams, setReviewFilter]);

  const reviewCamerasParam = useMemo(() => {
    const selected: string | undefined = reviewSearchParams["cameras"];

    if (!selected) {
      return reviewCameras.join(",");
    }

    const selectedCameras = new Set(selected.split(","));
    return reviewCameras
      .filter((camera) => selectedCameras.has(camera))
      .join(",");
  }, [reviewCameras, reviewSearchParams]);

  const onUpdateFilter = useCallback(
    (newFilter: ReviewFilter) => {
      setReviewFilter(newFilter);

      // update recording start time if filter
      // was changed on recording page
      if (recording != undefined && newFilter.after != undefined) {
        setRecording({ ...recording, startTime: newFilter.after }, true);
      }
    },
    [recording, setRecording, setReviewFilter],
  );

  useSearchEffect(RECORDING_REVIEW_LINK_PARAM, (reviewLinkValue: string) => {
    if (!config) {
      return false;
    }

    const reviewLink = parseRecordingReviewLink(reviewLinkValue);

    if (!reviewLink) {
      toast.error(t("recordings.invalidSharedLink"), {
        position: "top-center",
      });
      return true;
    }

    const validCamera =
      config.cameras[reviewLink.camera] &&
      allowedCameras.includes(reviewLink.camera);

    if (!validCamera) {
      toast.error(t("recordings.invalidSharedCamera"), {
        position: "top-center",
      });
      return true;
    }

    setReviewFilter({
      ...reviewFilter,
      ...getReviewDayBounds(new Date(reviewLink.timestamp * 1000)),
    });
    setRecording(
      {
        camera: reviewLink.camera,
        startTime: reviewLink.timestamp,
        // severity not actually applicable here, but the type requires it
        // this pattern is also used LiveCameraView to enter recording view
        severity: "alert",
        timelineType: notificationTab,
        navigationSource: "shared-link",
      },
      true,
    );

    return true;
  });

  // review paging

  const [beforeTs, setBeforeTs] = useState(Math.ceil(Date.now() / 1000));
  const last24Hours = useMemo(() => {
    return { before: beforeTs, after: getHoursAgo(24) };
  }, [beforeTs]);
  const selectedTimeRange = useMemo(() => {
    if (reviewSearchParams["after"] == undefined) {
      return last24Hours;
    }

    return {
      before: Math.ceil(reviewSearchParams["before"]),
      after: Math.floor(reviewSearchParams["after"]),
    };
  }, [last24Hours, reviewSearchParams]);

  // we want to update the items whenever the severity changes
  useEffect(() => {
    if (recording) {
      return;
    }

    const now = Date.now() / 1000;

    if (now - beforeTs > 60) {
      setBeforeTs(now);
    }

    // only refresh when severity changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [severity]);

  const reviewSegmentFetcher = useCallback((key: Array<string> | string) => {
    const [path, params] = Array.isArray(key) ? key : [key, undefined];
    return axios.get(path, { params }).then((res) => res.data);
  }, []);

  const getKey = useCallback(() => {
    if (!timezone) {
      return null;
    }

    const params = {
      cameras: reviewCamerasParam,
      labels: reviewSearchParams["labels"],
      zones: reviewSearchParams["zones"],
      reviewed: null, // We want both reviewed and unreviewed items as we filter in the UI
      before: reviewSearchParams["before"] || last24Hours.before,
      after: reviewSearchParams["after"] || last24Hours.after,
    };
    return ["review", params];
  }, [reviewSearchParams, reviewCamerasParam, last24Hours, timezone]);

  const {
    data: reviews,
    mutate: updateSegments,
    error: reviewError,
  } = useSWR<ReviewSegment[]>(getKey, reviewSegmentFetcher, {
    revalidateOnFocus: false,
    revalidateOnReconnect: false,
  });

  const reviewItems = useMemo<SegmentedReviewData>(() => {
    if (!reviews) {
      return undefined;
    }

    const all: ReviewSegment[] = [];
    const alerts: ReviewSegment[] = [];
    const detections: ReviewSegment[] = [];
    const motion: ReviewSegment[] = [];

    reviews?.forEach((segment) => {
      all.push(segment);

      switch (segment.severity) {
        case "alert":
          alerts.push(segment);
          break;
        case "detection":
          detections.push(segment);
          break;
        default:
          motion.push(segment);
          break;
      }
    });

    return {
      all: all,
      alert: alerts,
      detection: detections,
      significant_motion: motion,
    };
  }, [reviews]);

  // update review items in place when a review segment ends
  const reviewUpdate = useFrigateReviews();

  useEffect(() => {
    if (reviewUpdate?.type === "end" && reviews) {
      updateSegments(
        (data) => {
          if (!data) return data;
          return data.map((seg) =>
            seg.id === reviewUpdate.after.id
              ? {
                  ...reviewUpdate.after,
                  has_been_reviewed: seg.has_been_reviewed,
                }
              : seg,
          );
        },
        { revalidate: false, populateCache: true },
      );
    }
    // reviews is intentionally excluded - only used to guard against
    // updating the SWR cache before data has loaded
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reviewUpdate, updateSegments]);

  // Keep a hover preview in place while it plays, but always use fresh
  // segment metadata. An explicit bulk review must clear pending cards.
  const [previewed, setPreviewed] = useState<Set<string>>(() => new Set());
  useEffect(() => {
    setPreviewed(new Set());
  }, [severity, reviewFilter, showReviewed, timeline, beforeTs]);

  const displayItems = useMemo(() => {
    if (!reviewItems || !severity) return null;
    const items = reviewFilter?.showAll
      ? reviewItems.all
      : reviewItems[severity === "all" ? "alert" : severity];
    if (showReviewed || includeLinkedActivity) return items;
    return items.filter(
      (item) => !item.has_been_reviewed || previewed.has(item.id),
    );
  }, [
    reviewItems,
    severity,
    reviewFilter,
    showReviewed,
    includeLinkedActivity,
    previewed,
  ]);

  // review summary

  const { data: reviewSummary, mutate: updateSummary } = useSWR<ReviewSummary>(
    timezone
      ? [
          "review/summary",
          {
            timezone: timezone,
            cameras: reviewCamerasParam,
            labels: reviewSearchParams["labels"] ?? null,
            zones: reviewSearchParams["zones"] ?? null,
          },
        ]
      : null,
    {
      revalidateOnFocus: true,
      refreshInterval: 30000,
      revalidateOnReconnect: false,
    },
  );

  const reloadData = useCallback(() => {
    setBeforeTs(Date.now() / 1000);
    updateSummary();
    if (reviewFilter?.after != undefined) updateSegments();
  }, [reviewFilter?.after, updateSummary, updateSegments]);

  // recordings summary

  const { data: recordingsSummary } = useSWR<RecordingsSummary>(
    timezone
      ? [
          "recordings/summary",
          {
            timezone: timezone,
            cameras: reviewCamerasParam,
          },
        ]
      : null,
  );

  // preview videos
  const previewTimes = useMemo(() => {
    const startDate = new Date(selectedTimeRange.after * 1000);
    startDate.setUTCMinutes(0, 0, 0);

    const endDate = new Date(selectedTimeRange.before * 1000);
    endDate.setHours(endDate.getHours() + 1, 0, 0, 0);

    return {
      after: startDate.getTime() / 1000,
      before: endDate.getTime() / 1000,
    };
  }, [selectedTimeRange]);

  // A direct History link renders here before its recording state is set.
  // Leave the preview list to the player until the user returns to Review.
  const allPreviews = useCameraPreviews(previewTimes, {
    fetchPreviews:
      !recording &&
      !params.has(RECORDING_REVIEW_LINK_PARAM) &&
      !params.has("id") &&
      !resolvingReview,
    refreshOnHourRollover: true,
  });

  // review status

  const setItemsReviewed = useCallback(
    async (ids: string[], reviewed: boolean) => {
      if (!ids.length) return false;
      const changed = new Set(ids);
      try {
        await axios.post("reviews/viewed", { ids, reviewed });
      } catch {
        toast.error(t("updateFailed", { ns: "views/groupedReview" }));
        return false;
      }

      await updateSegments(
        (data) =>
          data?.map((item) =>
            changed.has(item.id)
              ? { ...item, has_been_reviewed: reviewed }
              : item,
          ),
        { revalidate: false },
      );
      updateSummary();
      return true;
    },
    [t, updateSegments, updateSummary],
  );

  const markItemsAsReviewed = useCallback(
    async (items: ReviewSegment[], selected = items) => {
      const updated = await setItemsReviewed(
        selected.filter((item) => item.end_time).map((item) => item.id),
        true,
      );
      if (updated) setPreviewed(new Set());
    },
    [setItemsReviewed],
  );

  const markItemAsReviewed = useCallback(
    (review: ReviewSegment) => {
      if (!showReviewed) {
        setPreviewed((prev) => new Set(prev).add(review.id));
      }
      return setItemsReviewed([review.id], true);
    },
    [setItemsReviewed, showReviewed],
  );

  // selected items

  const selectedReviewData = useMemo(() => {
    if (!recording) {
      return undefined;
    }

    if (!config) {
      return undefined;
    }

    if (!reviews) {
      return undefined;
    }

    setStartTime(recording.startTime);
    const allCameras = reviewFilter?.cameras
      ? reviewCameras.filter((camera) => reviewFilter.cameras?.includes(camera))
      : reviewCameras;

    return {
      camera: recording.camera,
      start_time: recording.startTime,
      allCameras: allCameras,
    };

    // previews will not update after item is selected
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recording, reviews]);

  if (reviewError && !reviews) {
    return (
      <div className="flex size-full flex-col items-center justify-center gap-3">
        {t("loadFailed", { ns: "views/groupedReview" })}
        <button
          className="rounded-md bg-secondary px-3 py-2"
          onClick={() => updateSegments()}
        >
          {t("retry", { ns: "views/groupedReview" })}
        </button>
      </div>
    );
  }

  if (!timezone) {
    return <ActivityIndicator />;
  }

  if (recording) {
    if (selectedReviewData) {
      return (
        <RecordingView
          key={selectedTimeRange.before}
          startCamera={selectedReviewData.camera}
          startTime={selectedReviewData.start_time}
          allCameras={selectedReviewData.allCameras}
          reviewItems={reviews}
          reviewSummary={reviewSummary}
          previewTimes={previewTimes}
          timeRange={selectedTimeRange}
          filter={reviewFilter}
          updateFilter={onUpdateFilter}
          refreshData={reloadData}
          onMotionSearch={(camera) => {
            setMotionSearchCamera(camera);
            setRecording(undefined);
          }}
        />
      );
    }
  } else {
    return motionSearchCamera ? (
      !config || !selectedMotionSearchCamera ? (
        <ActivityIndicator />
      ) : (
        <MotionSearchView
          config={config}
          cameras={reviewCameras}
          selectedCamera={selectedMotionSearchCamera}
          onCameraSelect={handleMotionSearchCameraSelect}
          cameraLocked={true}
          selectedDay={motionSearchDay}
          onDaySelect={handleMotionSearchDaySelect}
          timeRange={motionSearchTimeRange}
          timezone={timezone}
          onBack={closeMotionSearch}
        />
      )
    ) : (
      <EventView
        reviewItems={reviewItems}
        currentReviewItems={displayItems}
        reviewSummary={reviewSummary}
        recordingsSummary={recordingsSummary}
        relevantPreviews={allPreviews}
        timeRange={selectedTimeRange}
        filter={reviewFilter}
        severity={severity === "all" ? "alert" : (severity ?? "alert")}
        groupedSeverity={severity ?? "all"}
        setGroupedSeverity={setSeverity}
        timeline={timeline}
        setTimeline={setTimeline}
        position={position}
        setPosition={setPosition}
        setItemsReviewed={setItemsReviewed}
        startTime={startTime}
        showReviewed={includeLinkedActivity || (showReviewed ?? true)}
        setShowReviewed={(value) => {
          setIncludeLinkedActivity(false);
          setShowReviewed(value);
        }}
        setSeverity={setSeverity}
        markItemAsReviewed={markItemAsReviewed}
        markItemsAsReviewed={markItemsAsReviewed}
        onOpenRecording={setRecording}
        motionPreviewsCamera={motionPreviewsCamera ?? null}
        setMotionPreviewsCamera={(camera) =>
          setMotionPreviewsCamera(camera ?? undefined)
        }
        setMotionSearchCamera={setMotionSearchCamera}
        pullLatestData={reloadData}
        updateFilter={onUpdateFilter}
      />
    );
  }
}

function getHoursAgo(hours: number): number {
  const now = new Date();
  now.setHours(now.getHours() - hours);
  return Math.ceil(now.getTime() / 1000);
}
