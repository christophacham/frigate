import { Button } from "@/components/ui/button";
import { Bookmark, useBookmarks } from "@/hooks/use-bookmarks";
import { cn } from "@/lib/utils";
import { ReviewSegment } from "@/types/review";
import { SearchResult } from "@/types/search";
import { useTranslation } from "react-i18next";
import { LuBookmark, LuCheck } from "react-icons/lu";
import { toast } from "sonner";

type Props = {
  item: SearchResult | ReviewSegment | Bookmark;
  className?: string;
};

export default function BookmarkButton({ item, className }: Props) {
  const { t } = useTranslation(["views/library"]);
  const { bookmarks, setBookmark, error } = useBookmarks();
  const { camera, id } = item;
  const source =
    "source" in item ? item.source : "severity" in item ? "review" : "events";
  const saved =
    bookmarks?.some((entry) => entry.source === source && entry.id === id) ??
    false;
  const label = error ? t("storageError") : saved ? t("unsave") : t("save");

  return (
    <Button
      type="button"
      size="icon"
      variant="ghost"
      className={cn(
        "size-8 shrink-0 rounded-md",
        saved && "bg-selected/15 text-selected",
        className,
      )}
      aria-pressed={saved}
      aria-label={label}
      title={label}
      disabled={!bookmarks || !!error}
      onClick={(event) => {
        event.stopPropagation();
        setBookmark({ camera, id, source }, !saved).catch(() => {
          toast.error(t("storageError"));
        });
      }}
    >
      {saved ? (
        <LuCheck className="size-4" />
      ) : (
        <LuBookmark className="size-4" />
      )}
    </Button>
  );
}
