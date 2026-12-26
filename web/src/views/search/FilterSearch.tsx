import {
  Command,
  CommandEmpty,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { resolveCameraName } from "@/hooks/use-camera-friendly-name";
import { resolveZoneName } from "@/hooks/use-zone-friendly-name";
import { FrigateConfig } from "@/types/frigateConfig";
import { SearchFilter } from "@/types/search";
import { getTranslatedLabel } from "@/utils/i18n";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { LuCamera, LuClock, LuScan, LuTag } from "react-icons/lu";

type FilterSearchProps = {
  config: FrigateConfig;
  cameras: string[];
  labels: string[];
  zones: string[];
  onSelect: (values: SearchFilter) => void;
  onFocusChange: (focused: boolean) => void;
};

// A local search resolves to the same URL filters as the picker buttons.
// Free-form text goes to the server only on semantic-search installations.
export default function FilterSearch({
  config,
  cameras,
  labels,
  zones,
  onSelect,
  onFocusChange,
}: FilterSearchProps) {
  const { t } = useTranslation(["views/library"]);
  const input = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState("");
  const [focused, setFocused] = useState(false);
  const time = /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(value);
  const choices = [
    ...cameras.map((id) => ({
      id,
      key: "cameras",
      name: resolveCameraName(config, id),
      Icon: LuCamera,
    })),
    ...labels.map((id) => ({
      id,
      key: "labels",
      name: getTranslatedLabel(
        id,
        cameras.some((camera) =>
          config.cameras[camera]?.audio?.listen.includes(id),
        )
          ? "audio"
          : "object",
      ),
      Icon: LuTag,
    })),
    ...zones.map((id) => ({
      id,
      key: "zones",
      name: resolveZoneName(config, id).replaceAll("_", " "),
      Icon: LuScan,
    })),
  ];
  function apply(filter: SearchFilter) {
    setValue("");
    input.current?.blur();
    onSelect(filter);
  }
  function selectTime() {
    // The events API treats the end of a time range as exclusive.
    const [h, m] = value.split(":").map(Number);
    const end = new Date(Date.UTC(2000, 0, 1, h, m + 1))
      .toISOString()
      .slice(11, 16);
    apply({ time_range: `${value},${end}` });
  }
  return (
    <Command className="relative h-auto overflow-visible rounded-lg border bg-background focus-within:border-selected">
      <CommandInput
        ref={input}
        value={value}
        onValueChange={setValue}
        aria-label={t("searchPlaceholder")}
        placeholder={t("searchPlaceholder")}
        onFocus={() => {
          setFocused(true);
          onFocusChange(true);
        }}
        onBlur={() => {
          setFocused(false);
          onFocusChange(false);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            setValue("");
            input.current?.blur();
          }
        }}
      />
      {focused && value && (
        <CommandList
          onMouseDown={(e) => e.preventDefault()}
          className="absolute inset-x-0 top-full z-50 mt-1 max-h-56 rounded-lg border bg-popover p-1 shadow-lg"
        >
          <CommandEmpty>{t("searchNone")}</CommandEmpty>
          {time && (
            <CommandItem value={value} onSelect={selectTime}>
              <LuClock className="mr-2" />
              {value}
            </CommandItem>
          )}
          {choices.map(({ id, key, name, Icon }) => (
            <CommandItem
              key={key + id}
              className="cursor-pointer smart-capitalize"
              value={`${key}:${id}`}
              keywords={[name]}
              onSelect={() => apply({ [key]: [id] })}
            >
              <Icon className="mr-2" />
              {name}
            </CommandItem>
          ))}
        </CommandList>
      )}
    </Command>
  );
}
