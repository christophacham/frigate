import { useDetectState, useEnabledState, useRecordingsState } from "@/api/ws";
import CameraImage from "@/components/camera/CameraImage";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { CameraConfig } from "@/types/frigateConfig";
import { SettingsType } from "@/types/settings";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { LuChevronRight, LuHexagon, LuHistory, LuVideo } from "react-icons/lu";
import { Link } from "react-router-dom";

type CameraOverviewProps = {
  camera: CameraConfig;
  openSection: (section: SettingsType) => void;
};

export default function CameraOverview({
  camera,
  openSection,
}: CameraOverviewProps) {
  const { t } = useTranslation([
    "views/administration",
    "views/settings",
    "views/live",
    "common",
  ]);
  const { payload: detect, send: setDetect } = useDetectState(camera.name);
  const { payload: enabledState } = useEnabledState(camera.name);
  const enabled = enabledState ? enabledState === "ON" : camera.enabled;
  const { payload: recording, send: setRecording } = useRecordingsState(
    camera.name,
  );
  const zones = Object.entries(camera.zones);
  const [selected, setSelected] = useState(zones[0]?.[0]);
  const [visible, setVisible] = useState(true);
  const retention = camera.record.continuous?.days;
  const name = encodeURIComponent(camera.name);

  return (
    <div className="grid gap-5 md:grid-cols-[1.1fr_1fr] md:gap-7">
      <div className="min-w-0">
        <div
          className="relative mx-auto max-h-[50dvh] overflow-hidden rounded-lg bg-card"
          style={{ aspectRatio: camera.detect.width / camera.detect.height }}
        >
          <CameraImage camera={camera.name} className="size-full" />
          {visible && (
            <svg
              className="pointer-events-none absolute inset-0 size-full"
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {zones.map(([id, zone]) => (
                <polygon
                  key={id}
                  points={zone.coordinates}
                  className={
                    selected === id
                      ? "fill-selected/25 stroke-selected"
                      : "fill-orange-400/10 stroke-orange-300"
                  }
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
          )}
        </div>
        <div className="mt-3 flex items-center justify-between gap-2">
          <h3 className="text-sm font-medium">{t("zones.title")}</h3>
          {zones.length > 0 && (
            <Button
              variant="link"
              size="sm"
              className="px-0 text-selected"
              onClick={() => setVisible(!visible)}
            >
              {visible ? t("zones.hide") : t("zones.show")}
            </Button>
          )}
        </div>
        <div className="mt-1 flex flex-wrap gap-1.5">
          {zones.map(([id, zone]) => (
            <Button
              key={id}
              variant="outline"
              size="sm"
              aria-pressed={visible && selected === id}
              className="max-w-full gap-1.5 aria-pressed:border-selected/50 aria-pressed:bg-selected/15 aria-pressed:text-selected"
              onClick={() => {
                setSelected(id);
                setVisible(true);
              }}
            >
              <LuHexagon className="size-4 shrink-0" />
              <span className="truncate">{zone.friendly_name || id}</span>
            </Button>
          ))}
          <Button
            variant="ghost"
            size="sm"
            onClick={() => openSection("masksAndZones")}
          >
            {t("zones.edit")}
          </Button>
        </div>
      </div>
      <div className="min-w-0 divide-y divide-border text-sm">
        <div className="flex items-center justify-between gap-3 pb-4">
          <button
            className="min-w-0 text-left hover:text-selected"
            onClick={() => openSection("cameraDetect")}
          >
            <span className="font-medium">
              {t("menu.cameraDetect", { ns: "views/settings" })}
            </span>
            <span className="mt-1 block text-xs text-muted-foreground">
              {t("camera.detection")}
            </span>
          </button>
          <Switch
            aria-label={t("menu.cameraDetect", { ns: "views/settings" })}
            checked={detect ? detect === "ON" : camera.detect.enabled}
            disabled={!enabled || !detect}
            onCheckedChange={(on) => setDetect(on ? "ON" : "OFF")}
          />
        </div>
        <div className="flex items-center justify-between gap-3 py-4">
          <button
            className="min-w-0 text-left hover:text-selected"
            onClick={() => openSection("cameraRecording")}
          >
            <span className="font-medium">
              {t("menu.cameraRecording", { ns: "views/settings" })}
            </span>
            <span className="mt-1 block text-xs text-muted-foreground">
              {camera.record.enabled_in_config
                ? t("camera.recording")
                : t("recording.disabledInConfig", { ns: "views/live" })}
            </span>
          </button>
          <Switch
            aria-label={t("menu.cameraRecording", { ns: "views/settings" })}
            checked={recording ? recording === "ON" : camera.record.enabled}
            disabled={
              !enabled || !camera.record.enabled_in_config || !recording
            }
            onCheckedChange={(on) => setRecording(on ? "ON" : "OFF")}
          />
        </div>
        <button
          onClick={() => openSection("cameraRecording")}
          className="flex w-full items-center justify-between gap-2 py-4 text-left hover:text-selected"
        >
          <span className="font-medium">{t("camera.retention")}</span>
          <span className="flex shrink-0 items-center gap-2 text-muted-foreground">
            {retention !== undefined &&
              t("time.day", {
                ns: "common",
                count: retention,
                time: retention,
              })}
            <LuChevronRight className="size-4" />
          </span>
        </button>
        <Link
          state={{ canGoBack: true }}
          to={`/explore?cameras=${name}`}
          className="flex items-center gap-2 py-4 font-medium hover:text-selected"
        >
          <LuHistory className="size-4" />
          {t("camera.history")}
          <LuChevronRight className="ml-auto size-4" />
        </Link>
        <Link
          to={`/#${name}`}
          className="flex items-center gap-2 py-4 font-medium hover:text-selected"
        >
          <LuVideo className="size-4" />
          {t("camera.live")}
          <LuChevronRight className="ml-auto size-4" />
        </Link>
      </div>
    </div>
  );
}
