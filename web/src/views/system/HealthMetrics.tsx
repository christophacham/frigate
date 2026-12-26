import HardwarePane from "@/components/health/HardwarePane";
import NoticesPane from "@/components/health/NoticesPane";
import { Button } from "@/components/ui/button";
import { useAutoFrigateStats } from "@/hooks/use-stats";
import type { FrigateConfig } from "@/types/frigateConfig";
import type { NoticeFilter } from "@/types/health";
import { activeCameras } from "@/utils/health";
import { useTranslation } from "react-i18next";
import { LuChevronRight } from "react-icons/lu";
import { Link } from "react-router-dom";
import useSWR from "swr";

type HealthMetricsProps = {
  noticeFilter: NoticeFilter;
};

export default function HealthMetrics({ noticeFilter }: HealthMetricsProps) {
  const { t } = useTranslation(["views/administration"]);
  const { data: config } = useSWR<FrigateConfig>("config");
  const stats = useAutoFrigateStats();
  const cameras = config ? activeCameras(config) : [];
  const online = cameras.filter(
    (camera) => (stats?.cameras[camera.name]?.camera_fps ?? 0) > 0,
  ).length;
  return (
    <div className="scrollbar-container mt-4 flex size-full flex-col gap-4 overflow-y-auto">
      {stats && cameras.length > 0 && (
        <div className="flex items-center justify-between gap-3 border-b border-border pb-4">
          <h2 className="flex items-center gap-2 font-semibold">
            <span
              className={
                online === cameras.length
                  ? "size-2 shrink-0 rounded-full bg-success"
                  : "size-2 shrink-0 rounded-full bg-orange-400"
              }
            />
            {t("online", { online, total: cameras.length })}
          </h2>
          <Button asChild variant="outline" size="sm" className="gap-1">
            <Link to="/system#cameras">
              {t("checkCameras")}
              <LuChevronRight className="size-4" />
            </Link>
          </Button>
        </div>
      )}
      <NoticesPane filter={noticeFilter} />
      <HardwarePane />
    </div>
  );
}
