import AutoUpdatingCameraImage from "@/components/camera/AutoUpdatingCameraImage";
import { resolveCameraName } from "@/hooks/use-camera-friendly-name";
import { cn } from "@/lib/utils";
import type { CameraConfig } from "@/types/frigateConfig";
import { useTranslation } from "react-i18next";
import { Link, useLocation } from "react-router-dom";

export default function CameraStrip({
  cameras,
  selected,
}: {
  cameras: CameraConfig[];
  selected: string;
}) {
  const { t } = useTranslation("views/live");
  const location = useLocation();
  return (
    <nav
      aria-label={t("activity.otherCameras")}
      className="scrollbar-container grid max-h-52 grid-cols-3 content-start gap-1.5 overflow-y-auto p-0.5 sm:grid-cols-6 lg:max-h-none lg:grid-cols-2 lg:gap-2"
    >
      {cameras.map((camera) => (
        <Link
          key={camera.name}
          to={"/#" + camera.name}
          replace
          state={location.state}
          aria-current={camera.name === selected ? "true" : undefined}
          className={cn(
            "relative aspect-video min-w-0 overflow-hidden rounded-lg bg-black hover:ring-2 hover:ring-selected",
            camera.name === selected && "ring-2 ring-selected",
          )}
        >
          <AutoUpdatingCameraImage
            camera={camera.name}
            className="size-full"
            cameraClasses="relative flex size-full items-center justify-center [&_img]:rounded-none"
            showFps={false}
            reloadInterval={60000}
          />
          <span className="absolute inset-x-0 bottom-0 truncate bg-gradient-to-t from-black/90 to-transparent px-1.5 pb-1 pt-4 text-[11px] font-medium text-white smart-capitalize lg:text-xs">
            {resolveCameraName(undefined, camera)}
          </span>
        </Link>
      ))}
    </nav>
  );
}
