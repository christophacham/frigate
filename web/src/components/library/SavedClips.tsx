import { useApiHost } from "@/api";
import ActivityIndicator from "@/components/indicators/activity-indicator";
import MultiExportDialog from "@/components/overlay/MultiExportDialog";
import SearchDetailDialog, {
  SearchTab,
} from "@/components/overlay/detail/SearchDetailDialog";
import { Button } from "@/components/ui/button";
import { useAllowedCameras } from "@/hooks/use-allowed-cameras";
import { Bookmark, useBookmarks } from "@/hooks/use-bookmarks";
import { ReviewSegment } from "@/types/review";
import { SearchResult } from "@/types/search";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import {
  LuBookmark,
  LuChevronLeft,
  LuChevronRight,
  LuDownload,
} from "react-icons/lu";
import { Link, useNavigate } from "react-router-dom";
import useSWR from "swr";
import BookmarkButton from "./BookmarkButton";
import ClipCaption, { ClipOverlay } from "./ClipCaption";

const PAGE_SIZE = 12;

export default function SavedClips({
  onExport,
}: {
  onExport: (caseId?: string | null) => void;
}) {
  const { t } = useTranslation(["views/library"]);
  const allowed = useAllowedCameras();
  const { bookmarks, error } = useBookmarks();
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState<SearchResult>();
  const [page, setPage] = useState<SearchTab>("snapshot");
  const [, setInputFocused] = useState(false);
  const navigate = useNavigate();

  if (error) return <div role="alert">{t("storageError")}</div>;
  if (!bookmarks) return <ActivityIndicator className="m-auto" />;
  const clips = bookmarks.filter((item) => allowed.includes(item.camera));
  if (!clips.length)
    return (
      <div className="m-auto flex max-w-sm flex-col items-center gap-3 text-center">
        <LuBookmark className="size-8 text-muted-foreground" />
        <h2 className="text-lg font-semibold">{t("empty")}</h2>
        <p className="text-sm text-muted-foreground">{t("emptyHelp")}</p>
        <Button asChild variant="select">
          <Link to="/explore">{t("browse")}</Link>
        </Button>
      </div>
    );
  const start = Math.min(
    offset,
    Math.floor((clips.length - 1) / PAGE_SIZE) * PAGE_SIZE,
  );
  const end = Math.min(start + PAGE_SIZE, clips.length);
  return (
    <>
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs text-muted-foreground">{t("retention")}</p>
        {clips.length > PAGE_SIZE && (
          <div className="flex shrink-0 items-center gap-2 text-sm">
            {t("position", { start: start + 1, end, total: clips.length })}
            <Button
              size="icon"
              aria-label={t("previous")}
              disabled={!start}
              onClick={() => setOffset(start - PAGE_SIZE)}
            >
              <LuChevronLeft />
            </Button>
            <Button
              size="icon"
              aria-label={t("next")}
              disabled={end === clips.length}
              onClick={() => setOffset(end)}
            >
              <LuChevronRight />
            </Button>
          </div>
        )}
      </div>
      <div
        key={start}
        className="scrollbar-container grid grid-cols-2 gap-x-3 gap-y-5 overflow-y-auto py-1 sm:grid-cols-3 md:grid-cols-4"
      >
        {clips.slice(start, end).map((item) => (
          <SavedClip
            key={item.source + item.id}
            bookmark={item}
            onExport={onExport}
            open={(clip) => {
              if ("severity" in clip)
                navigate(`/review?id=${encodeURIComponent(clip.id)}`);
              else {
                setPage(clip.has_clip ? "video" : "snapshot");
                setSearch(clip);
              }
            }}
          />
        ))}
      </div>
      {search && (
        <SearchDetailDialog
          search={search}
          page={page}
          setSearch={setSearch}
          setSearchPage={setPage}
          setInputFocused={setInputFocused}
        />
      )}
    </>
  );
}

type SavedClipProps = {
  bookmark: Bookmark;
  open: (clip: SearchResult | ReviewSegment) => void;
  onExport: (caseId?: string | null) => void;
};

function SavedClip({ bookmark, open, onExport }: SavedClipProps) {
  const { t } = useTranslation(["views/library"]);
  const apiHost = useApiHost();
  const { id, source } = bookmark;
  const { data: clip, error } = useSWR<SearchResult | ReviewSegment>(
    `${source}/${encodeURIComponent(id)}`,
    { shouldRetryOnError: false },
  );
  if (!clip && !error)
    return <div className="aspect-video animate-pulse rounded-lg bg-muted" />;
  if (error || !clip || clip.id !== id || clip.camera !== bookmark.camera)
    return (
      <div className="flex aspect-video items-center justify-center gap-1 rounded-lg bg-muted text-sm">
        {t("unavailable")}
        <BookmarkButton item={bookmark} />
      </div>
    );
  const thumbnail =
    "severity" in clip
      ? clip.thumb_path.replace("/media/frigate/", "")
      : `api/events/${clip.id}/thumbnail.webp`;
  return (
    <div className="min-w-0">
      <button
        className="relative block aspect-video w-full overflow-hidden rounded-lg bg-secondary"
        onClick={() => open(clip)}
      >
        <img
          alt=""
          src={apiHost + thumbnail}
          className="size-full object-cover"
        />
        <ClipOverlay item={clip} />
      </button>
      <ClipCaption item={clip}>
        {("severity" in clip || clip.has_clip) && (
          <MultiExportDialog selectedReviews={[clip]} onStarted={onExport}>
            <Button
              variant="ghost"
              size="icon"
              className="size-8 shrink-0"
              aria-label={t("exportClip")}
              title={t("exportClip")}
            >
              <LuDownload className="size-4" />
            </Button>
          </MultiExportDialog>
        )}
      </ClipCaption>
    </div>
  );
}
