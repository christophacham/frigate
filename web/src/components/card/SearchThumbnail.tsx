import { useApiHost } from "@/api";
import useImageLoaded from "@/hooks/use-image-loaded";
import useContextMenu from "@/hooks/use-contextmenu";
import { SearchResult } from "@/types/search";
import { isIOS, isSafari } from "react-device-detect";
import { ClipOverlay } from "../library/ClipCaption";
import ImageLoadingIndicator from "../indicators/ImageLoadingIndicator";

type SearchThumbnailProps = {
  searchResult: SearchResult;
  onClick: (searchResult: SearchResult, ctrl: boolean, detail: boolean) => void;
};

export default function SearchThumbnail({
  searchResult,
  onClick,
}: SearchThumbnailProps) {
  const apiHost = useApiHost();
  const [imgRef, imgLoaded, onImgLoad] = useImageLoaded();
  useContextMenu(imgRef, () => onClick(searchResult, true, false));
  return (
    <button
      type="button"
      className="relative block size-full"
      onClick={(event) => {
        const select = event.metaKey || event.ctrlKey;
        onClick(searchResult, select, !select);
      }}
    >
      <ImageLoadingIndicator
        className="absolute inset-0"
        imgLoaded={imgLoaded}
      />
      <img
        ref={imgRef}
        className="size-full select-none object-cover"
        style={
          isIOS
            ? { WebkitUserSelect: "none", WebkitTouchCallout: "none" }
            : undefined
        }
        draggable={false}
        alt=""
        src={`${apiHost}api/events/${searchResult.id}/thumbnail.webp`}
        loading={isSafari ? "eager" : "lazy"}
        onLoad={onImgLoad}
      />
      <ClipOverlay item={searchResult} />
    </button>
  );
}
