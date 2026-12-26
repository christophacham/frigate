import { getTranslatedLabel } from "@/utils/i18n";
import type { ReviewSegment } from "@/types/review";

export const MAX_GROUP_SPAN = 5 * 60;

/**
 * Return newest groups first, with events inside each group in playback order.
 * Compare against the latest end across cameras so a short overlapping event
 * cannot split a longer one. Grouping is by time, not by object identity.
 */
export function groupReviews(
  reviews: readonly ReviewSegment[],
  gapSeconds: number,
): ReviewSegment[][] {
  const groups: ReviewSegment[][] = [];
  let end = 0;
  const ordered = [...reviews].sort((a, b) => a.start_time - b.start_time);
  for (const review of ordered) {
    const group = groups.at(-1);
    const finish = review.end_time ?? review.start_time;
    if (
      !group ||
      !gapSeconds ||
      review.start_time - end > gapSeconds ||
      review.start_time - group[0].start_time >= MAX_GROUP_SPAN
    ) {
      groups.push([review]);
      end = finish;
    } else {
      group.push(review);
      end = Math.max(end, finish);
    }
  }
  return groups.reverse();
}

export function reviewHourFormatter(timeZone: string) {
  const fmt = new Intl.DateTimeFormat("en-GB", {
    timeZone,
    hour: "2-digit",
    hourCycle: "h23",
  });
  return (review: ReviewSegment) =>
    Number(fmt.format(review.start_time * 1000));
}

export function reviewLabels(items: ReviewSegment[]) {
  const names = new Set<string>();
  for (const { data } of items) {
    data.objects.forEach((label) =>
      names.add(getTranslatedLabel(label.replace(/-verified$/, ""))),
    );
    data.audio.forEach((label) =>
      names.add(getTranslatedLabel(label, "audio")),
    );
    data.sub_labels?.forEach((label) => names.add(label));
  }
  return [...names].join(", ");
}
