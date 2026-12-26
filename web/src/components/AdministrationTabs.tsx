import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useTranslation } from "react-i18next";

type AdministrationTabsProps<T extends string> = {
  value: T;
  items: { value: T; label: string }[];
  onChange: (value: T) => void;
};

export function AdministrationTabs<T extends string>({
  value,
  items,
  onChange,
}: AdministrationTabsProps<T>) {
  const { t } = useTranslation(["common"]);
  return (
    <ToggleGroup
      type="single"
      value={value}
      className="flex-wrap justify-start gap-1"
      size="sm"
      onValueChange={(selected: T) => {
        if (selected) onChange(selected);
      }}
    >
      {items.map((item) => (
        <ToggleGroupItem
          key={item.value}
          value={item.value}
          aria-label={t("selectItem", { item: item.label })}
          className="h-9 px-2 text-xs text-muted-foreground data-[state=on]:bg-selected/15 data-[state=on]:text-selected sm:px-3 sm:text-sm"
        >
          {item.label}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}
