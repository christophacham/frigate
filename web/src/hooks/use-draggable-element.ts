import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isIOS } from "react-device-detect";
import { useTimelineUtils } from "./use-timeline-utils";
import { FrigateConfig } from "@/types/frigateConfig";
import useSWR from "swr";
import { formatUnixTimestampToDateTime } from "@/utils/dateUtil";
import { useDateLocale } from "./use-date-locale";
import { useTimeFormat } from "./use-date-utils";
import { useTranslation } from "react-i18next";
import useUserInteraction from "./use-user-interaction";

const DRAG_STATE_COMMIT_MS = 100;

// iOS Safari synthesizes a click shortly after a drag's touchend even
// though the touchend handler calls preventDefault; clicks observed in
// traces arrive ~50ms after release
const GHOST_CLICK_WINDOW_MS = 400;

type DraggableElementProps = {
  contentRef: React.RefObject<HTMLElement | null>;
  timelineRef: React.RefObject<HTMLDivElement | null>;
  segmentsRef: React.RefObject<HTMLDivElement | null>;
  draggableElementRef: React.RefObject<HTMLDivElement | null>;
  segmentDuration: number;
  showDraggableElement: boolean;
  draggableElementTime?: number;
  draggableElementEarliestTime?: number;
  draggableElementLatestTime?: number;
  setDraggableElementTime?: React.Dispatch<React.SetStateAction<number>>;
  onScrubTime?: (time: number) => void;
  alignSetTimeToSegment?: boolean;
  initialScrollIntoViewOnly?: boolean;
  draggableElementTimeRef: React.MutableRefObject<HTMLDivElement | null>;
  timelineDuration: number;
  timelineCollapsed?: boolean;
  timelineStartAligned: number;
  isDragging: boolean;
  setIsDragging: React.Dispatch<React.SetStateAction<boolean>>;
  setDraggableElementPosition?: React.Dispatch<React.SetStateAction<number>>;
  dense: boolean;
  segments: number[];
  scrollToSegment: (segmentTime: number, ifNeeded?: boolean) => void;
};

function useDraggableElement({
  contentRef,
  timelineRef,
  segmentsRef,
  draggableElementRef,
  segmentDuration,
  showDraggableElement,
  draggableElementTime,
  draggableElementEarliestTime,
  draggableElementLatestTime,
  setDraggableElementTime,
  onScrubTime,
  alignSetTimeToSegment = false,
  initialScrollIntoViewOnly,
  draggableElementTimeRef,
  timelineDuration,
  timelineCollapsed,
  timelineStartAligned,
  isDragging,
  setIsDragging,
  setDraggableElementPosition,
  dense,
  segments,
  scrollToSegment,
}: DraggableElementProps) {
  const { data: config } = useSWR<FrigateConfig>("config");

  const clientYPositionRef = useRef<number | null>(null);
  const initialClickAdjustmentRef = useRef(0);
  const dragRafRef = useRef<number | null>(null);
  const isDraggingRef = useRef(isDragging);
  isDraggingRef.current = isDragging;
  const onScrubTimeRef = useRef(onScrubTime);
  onScrubTimeRef.current = onScrubTime;
  const lastDragTimeCommitRef = useRef(0);
  const pendingDragTimeRef = useRef<number | null>(null);
  const [elementScrollIntoView, setElementScrollIntoView] = useState(true);
  const scrollEdgeSizeRef = useRef<number>(0);
  const fullTimelineHeightRef = useRef<number>(0);
  const { alignStartDateToTimeline, getCumulativeScrollTop, segmentHeight } =
    useTimelineUtils({
      segmentDuration: segmentDuration,
      timelineDuration: timelineDuration,
      timelineRef,
    });

  // track user interaction and adjust scrolling behavior

  const { userInteracting } = useUserInteraction({
    elementRef: timelineRef,
  });

  const handleMouseDown = useCallback(
    (
      e: React.MouseEvent<HTMLDivElement> | React.TouchEvent<HTMLDivElement>,
    ) => {
      // prevent default only for mouse events
      // to avoid chrome/android issues
      if (e.nativeEvent instanceof MouseEvent) {
        e.preventDefault();
      }
      e.stopPropagation();
      setIsDragging(true);
      isDraggingRef.current = true;
      pendingDragTimeRef.current = null;

      let clientY;
      if ("TouchEvent" in window && e.nativeEvent instanceof TouchEvent) {
        clientY = e.nativeEvent.touches[0].clientY;
      } else if (e.nativeEvent instanceof MouseEvent) {
        clientY = e.nativeEvent.clientY;
      }
      if (clientY && draggableElementRef.current) {
        const draggableElementRect =
          draggableElementRef.current.getBoundingClientRect();
        if (!isDragging) {
          initialClickAdjustmentRef.current =
            clientY - draggableElementRect.top;
        }
        clientYPositionRef.current = clientY;
      }
    },
    // we know that these deps are correct
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [setIsDragging, draggableElementRef],
  );

  const handleMouseUp = useCallback(
    (e: MouseEvent | TouchEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (dragRafRef.current !== null) {
        cancelAnimationFrame(dragRafRef.current);
        dragRafRef.current = null;
      }
      if (isDragging) {
        setIsDragging(false);
        isDraggingRef.current = false;
        initialClickAdjustmentRef.current = 0;
        clientYPositionRef.current = null;

        if (pendingDragTimeRef.current !== null && setDraggableElementTime) {
          setDraggableElementTime(pendingDragTimeRef.current);
          pendingDragTimeRef.current = null;
        }

        // iOS Safari synthesizes a click after touchend despite the
        // preventDefault, hit-tested at the drag origin where a segment
        // now sits; its onClick would yank the handlebar back
        if (isIOS && "TouchEvent" in window && e instanceof TouchEvent) {
          const swallow = (clickEvent: MouseEvent) => {
            cleanup();
            if (timelineRef.current?.contains(clickEvent.target as Node)) {
              clickEvent.preventDefault();
              clickEvent.stopPropagation();
            }
          };
          const cleanup = () => {
            document.removeEventListener("click", swallow, true);
            window.clearTimeout(timer);
          };
          const timer = window.setTimeout(cleanup, GHOST_CLICK_WINDOW_MS);
          document.addEventListener("click", swallow, true);
        }
      }
    },
    [isDragging, setIsDragging, setDraggableElementTime, timelineRef],
  );

  const timestampToPixels = useCallback(
    (time: number) => {
      return ((timelineStartAligned - time) / segmentDuration) * segmentHeight;
    },
    [segmentDuration, timelineStartAligned, segmentHeight],
  );

  const { t } = useTranslation(["common"]);
  const locale = useDateLocale();

  const timeFormat = useTimeFormat(config);
  const format = useMemo(() => {
    const formatKey = `time.${
      segmentDuration < 60 && !dense
        ? "formattedTimestampHourMinuteSecond"
        : "formattedTimestampHourMinute"
    }.${timeFormat}`;
    return t(formatKey);
  }, [t, timeFormat, segmentDuration, dense]);

  const getFormattedTimestamp = useCallback(
    (segmentStartTime: number) => {
      return formatUnixTimestampToDateTime(segmentStartTime, {
        timezone: config?.ui.timezone,
        date_format: format,
        locale,
      });
    },
    [config?.ui.timezone, format, locale],
  );

  const updateDraggableElementPosition = useCallback(
    (
      newElementPosition: number,
      segmentStartTime: number,
      scrollTimeline: boolean,
      updateHandle: boolean,
    ) => {
      const thumb = draggableElementRef.current;
      if (thumb) {
        requestAnimationFrame(() => {
          thumb.style.top = `${newElementPosition}px`;
          if (setDraggableElementPosition) {
            setDraggableElementPosition(newElementPosition);
          }

          if (draggableElementTimeRef.current) {
            draggableElementTimeRef.current.textContent =
              getFormattedTimestamp(segmentStartTime);
            if (scrollTimeline && !userInteracting) {
              scrollToSegment(segmentStartTime);
            }
          }
        });

        if (setDraggableElementTime && updateHandle) {
          setDraggableElementTime(segmentStartTime);
        }
      }
    },
    [
      draggableElementTimeRef,
      draggableElementRef,
      setDraggableElementTime,
      setDraggableElementPosition,
      getFormattedTimestamp,
      userInteracting,
      scrollToSegment,
    ],
  );

  // Process drag position in a single requestAnimationFrame loop off React's
  // render path so scrubbing runs at 60-120Hz with zero per-pixel re-renders.
  const processDragFrame = useCallback(() => {
    dragRafRef.current = null;
    const clientY = clientYPositionRef.current;
    const fullTimelineHeight = fullTimelineHeightRef.current;
    const scrollEdgeSize = scrollEdgeSizeRef.current;

    if (
      !timelineRef.current ||
      !showDraggableElement ||
      !isDraggingRef.current ||
      clientY === null ||
      segments.length === 0 ||
      !fullTimelineHeight
    ) {
      return;
    }

    const { scrollTop: scrolled } = timelineRef.current;
    const parentScrollTop = getCumulativeScrollTop(timelineRef.current);

    // bottom of timeline
    const elementEarliest = draggableElementEarliestTime
      ? timestampToPixels(draggableElementEarliestTime)
      : fullTimelineHeight - segmentHeight * 1.5;

    // top of timeline - default 2 segments added for draggableElement visibility
    const elementLatest = draggableElementLatestTime
      ? timestampToPixels(draggableElementLatestTime)
      : segmentHeight * 1.5;

    const timelineRect = timelineRef.current.getBoundingClientRect();
    const timelineTopAbsolute = timelineRect.top;
    const timelineHeightAbsolute = timelineRect.height;

    const newElementPosition = Math.min(
      elementEarliest,
      Math.max(
        elementLatest,
        clientY -
          timelineTopAbsolute +
          parentScrollTop -
          initialClickAdjustmentRef.current,
      ),
    );

    if (
      newElementPosition >= elementEarliest ||
      newElementPosition <= elementLatest
    ) {
      return;
    }

    const start = Math.max(0, Math.floor(scrolled / segmentHeight));
    const relativePosition = newElementPosition - scrolled;
    const segmentIndex =
      Math.floor(relativePosition / segmentHeight) + start + 1;

    const targetSegmentTime = segments[segmentIndex];
    if (targetSegmentTime === undefined) return;

    const segmentStart = segmentIndex * segmentHeight - scrolled;
    const offset = Math.min(segmentStart - relativePosition, segmentHeight);

    const atTopEdge =
      scrollEdgeSize > 0 && clientY - timelineTopAbsolute < scrollEdgeSize;
    const atBottomEdge =
      scrollEdgeSize > 0 &&
      timelineTopAbsolute + timelineHeightAbsolute - clientY < scrollEdgeSize;

    if (atTopEdge) {
      const intensity = Math.max(
        0,
        (scrollEdgeSize - (clientY - timelineTopAbsolute)) / scrollEdgeSize,
      );
      timelineRef.current.scrollTop -= segmentHeight * intensity;
    } else if (atBottomEdge) {
      const intensity = Math.max(
        0,
        (clientY -
          timelineTopAbsolute -
          (timelineHeightAbsolute - scrollEdgeSize)) /
          scrollEdgeSize,
      );
      const newScrollTop = Math.min(
        fullTimelineHeight - segmentHeight,
        timelineRef.current.scrollTop + segmentHeight * intensity,
      );
      timelineRef.current.scrollTop = newScrollTop;
    }

    const setTime = alignSetTimeToSegment
      ? targetSegmentTime
      : targetSegmentTime + segmentDuration * (offset / segmentHeight);

    // Mutate handlebar DOM directly inside this animation frame (no nested rAF)
    const thumb = draggableElementRef.current;
    if (thumb) {
      thumb.style.top = `${newElementPosition}px`;
      if (setDraggableElementPosition) {
        setDraggableElementPosition(newElementPosition);
      }
      if (draggableElementTimeRef.current) {
        draggableElementTimeRef.current.textContent =
          getFormattedTimestamp(setTime);
      }
    }

    const newTime =
      targetSegmentTime + segmentDuration * (offset / segmentHeight);

    // Imperative 60-120Hz scrub callback directly drives preview players
    // without waiting for React state commits
    onScrubTimeRef.current?.(newTime);

    if (setDraggableElementTime) {
      const now = performance.now();

      // Throttle React state commits while imperative preview scrubbing runs at full rAF rate
      if (now - lastDragTimeCommitRef.current >= DRAG_STATE_COMMIT_MS) {
        lastDragTimeCommitRef.current = now;
        pendingDragTimeRef.current = null;
        setDraggableElementTime(newTime);
      } else {
        // Hold the newest value; handleMouseUp flushes it so the
        // release still lands exactly where the handle was dropped.
        pendingDragTimeRef.current = newTime;
      }
    }

    if (atTopEdge || atBottomEdge) {
      dragRafRef.current = requestAnimationFrame(processDragFrame);
    }
  }, [
    alignSetTimeToSegment,
    draggableElementEarliestTime,
    draggableElementLatestTime,
    draggableElementRef,
    draggableElementTimeRef,
    getCumulativeScrollTop,
    getFormattedTimestamp,
    segmentDuration,
    segmentHeight,
    segments,
    setDraggableElementPosition,
    setDraggableElementTime,
    showDraggableElement,
    timelineRef,
    timestampToPixels,
  ]);

  const handleMouseMove = useCallback(
    (e: MouseEvent | TouchEvent) => {
      if (
        !contentRef.current ||
        !timelineRef.current ||
        !draggableElementRef.current
      ) {
        return;
      }

      let clientY: number | undefined;
      if ("TouchEvent" in window && e instanceof TouchEvent) {
        clientY = e.touches[0]?.clientY;
      } else if (e instanceof MouseEvent) {
        clientY = e.clientY;
      }

      if (clientY !== undefined) {
        clientYPositionRef.current = clientY;
        if (dragRafRef.current === null) {
          dragRafRef.current = requestAnimationFrame(processDragFrame);
        }
      }
    },
    [contentRef, draggableElementRef, timelineRef, processDragFrame],
  );

  useEffect(() => {
    return () => {
      if (dragRafRef.current !== null) {
        cancelAnimationFrame(dragRafRef.current);
        dragRafRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (
      timelineRef.current &&
      draggableElementRef.current &&
      showDraggableElement &&
      draggableElementTime &&
      !isDragging &&
      segments.length > 0
    ) {
      const alignedSegmentTime = alignStartDateToTimeline(draggableElementTime);
      if (!userInteracting) {
        scrollToSegment(alignedSegmentTime);
      }

      const segmentIndex = segments.findIndex(
        (time) => time === alignedSegmentTime,
      );

      if (segmentIndex >= 0) {
        const segmentStart = segmentIndex * segmentHeight;

        const offset =
          ((draggableElementTime - alignedSegmentTime) / segmentDuration) *
          segmentHeight;
        // subtract half the height of the handlebar cross bar (4px) for pixel perfection
        const newElementPosition = segmentStart - offset - 2;

        updateDraggableElementPosition(
          newElementPosition,
          draggableElementTime,
          elementScrollIntoView,
          true,
        );

        if (initialScrollIntoViewOnly) {
          setElementScrollIntoView(false);
        }
      }
    }
    // we know that these deps are correct
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    draggableElementTime,
    timelineDuration,
    segmentDuration,
    showDraggableElement,
    draggableElementRef,
    timelineStartAligned,
    timelineRef,
    timelineCollapsed,
    initialScrollIntoViewOnly,
    segments,
  ]);

  const findNextAvailableSegment = useCallback(
    (startTime: number) => {
      let searchTime = startTime;
      while (searchTime < timelineStartAligned + timelineDuration) {
        if (segments.includes(searchTime)) {
          return searchTime;
        }
        searchTime += segmentDuration;
      }
      return null;
    },
    [segments, timelineStartAligned, timelineDuration, segmentDuration],
  );

  useEffect(() => {
    if (
      timelineRef.current &&
      segmentsRef.current &&
      draggableElementTime &&
      timelineCollapsed &&
      segments.length > 0
    ) {
      fullTimelineHeightRef.current = Math.min(
        timelineRef.current.scrollHeight,
        segmentsRef.current.scrollHeight,
      );

      const alignedSegmentTime = alignStartDateToTimeline(draggableElementTime);

      if (segments.includes(alignedSegmentTime)) {
        scrollToSegment(alignedSegmentTime);
      } else {
        // segment not found, maybe we collapsed over a collapsible segment
        const nextAvailableSegment =
          findNextAvailableSegment(alignedSegmentTime);

        if (nextAvailableSegment !== null) {
          scrollToSegment(nextAvailableSegment);
          if (setDraggableElementTime) {
            setDraggableElementTime(nextAvailableSegment);
          }
        } else {
          // segment still not found, just start at the beginning of the timeline or at now()
          const firstAvailableSegment = segments[0] || timelineStartAligned;
          scrollToSegment(firstAvailableSegment);
          if (setDraggableElementTime) {
            setDraggableElementTime(firstAvailableSegment);
          }
        }
      }
    }
    // we know that these deps are correct
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [timelineCollapsed, segments]);

  useEffect(() => {
    if (timelineRef.current && segments && segmentsRef.current) {
      scrollEdgeSizeRef.current = timelineRef.current.clientHeight * 0.03;
      fullTimelineHeightRef.current = Math.min(
        timelineRef.current.scrollHeight,
        segmentsRef.current.scrollHeight,
      );
    }
  }, [timelineRef, segmentsRef, segments]);

  return { handleMouseDown, handleMouseUp, handleMouseMove };
}

export default useDraggableElement;
