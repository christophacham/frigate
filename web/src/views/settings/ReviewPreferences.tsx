import { useUserPersistence } from "@/hooks/use-user-persistence";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useTranslation } from "react-i18next";

export default function ReviewPreferences() {
  const { t } = useTranslation(["views/administration", "common"]);
  const [gap, setGap, loadedGap] = useUserPersistence<number>(
    "reviewGroupGap",
    60,
  );
  const [showReviewed, setShowReviewed, loadedVisibility] = useUserPersistence(
    "showReviewed",
    true,
  );

  return (
    <div className="max-w-3xl divide-y divide-border text-sm">
      <div className="flex items-center justify-between gap-3 pb-4">
        <div>
          <label htmlFor="review-gap" className="font-medium">
            {t("review.gap")}
          </label>
          <p className="mt-1 text-xs text-muted-foreground">
            {t("review.gapHint")}
          </p>
        </div>
        <Select
          value={String(gap)}
          disabled={!loadedGap}
          onValueChange={(value) => setGap(Number(value))}
        >
          <SelectTrigger id="review-gap" className="w-fit shrink-0 gap-3">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {[60, 30, 0].map((seconds) => (
              <SelectItem key={seconds} value={String(seconds)}>
                {seconds
                  ? t("time.second", {
                      ns: "common",
                      count: seconds,
                      time: seconds,
                    })
                  : t("review.off")}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <div className="flex items-center justify-between gap-3 py-4">
        <label htmlFor="review-unreviewed" className="font-medium">
          {t("review.unreviewed")}
        </label>
        <Switch
          id="review-unreviewed"
          checked={!showReviewed}
          disabled={!loadedVisibility}
          onCheckedChange={(onlyUnreviewed) => setShowReviewed(!onlyUnreviewed)}
        />
      </div>
    </div>
  );
}
