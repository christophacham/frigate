import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { FaCircleCheck } from "react-icons/fa6";
import HealthProblemRow from "@/components/health/HealthProblemRow";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button, buttonVariants } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useHealthProblems } from "@/hooks/use-health-problems";
import type { NoticeFilter } from "@/types/health";

type NoticesPaneProps = {
  filter: NoticeFilter;
};

export default function NoticesPane({ filter }: NoticesPaneProps) {
  const { t } = useTranslation([
    "views/system",
    "views/settings",
    "common",
    "views/administration",
  ]);
  const { problems, hidden, loading, unhideAll } = useHealthProblems(
    t,
    filter.showHidden,
  );
  const [confirmClear, setConfirmClear] = useState(false);

  const shown = useMemo(
    () =>
      problems.filter((problem) =>
        filter.severities.includes(problem.severity),
      ),
    [problems, filter.severities],
  );

  const shownHidden = useMemo(
    () =>
      hidden?.filter((problem) => filter.severities.includes(problem.severity)),
    [hidden, filter.severities],
  );

  const skipped = shown.filter(
    (problem) => problem.kind === "skipped_detections",
  );

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2 font-medium">
        {t("health.notices.title")}
        {!loading && (
          <span className="rounded-md bg-secondary px-2 py-0.5 text-xs text-muted-foreground">
            {shown.length}
          </span>
        )}
      </div>
      <div className="border-b border-border pb-2">
        {loading ? (
          <Skeleton className="h-24 w-full" />
        ) : problems.length === 0 ? (
          <div className="flex items-center gap-2 px-1 py-2 text-sm">
            <FaCircleCheck className="size-4 text-success" />
            <span>{t("health.notices.empty")}</span>
          </div>
        ) : shown.length === 0 ? (
          <div className="px-1 py-2 text-sm text-muted-foreground">
            {t("health.notices.noMatches")}
          </div>
        ) : (
          <div className="flex flex-col">
            {shown.map((problem) => {
              if (problem.kind !== "skipped_detections" || skipped.length < 2) {
                return <HealthProblemRow key={problem.id} problem={problem} />;
              }
              if (problem !== skipped[0]) return null;
              return (
                <details
                  key="skipped"
                  className="border-b border-border py-2 last:border-b-0"
                >
                  <summary className="cursor-pointer px-1 text-sm font-medium">
                    {t("skipped", {
                      ns: "views/administration",
                      count: skipped.length,
                    })}
                  </summary>
                  <div className="pl-3">
                    {skipped.map((item) => (
                      <HealthProblemRow key={item.id} problem={item} />
                    ))}
                  </div>
                </details>
              );
            })}
          </div>
        )}
      </div>
      {filter.showHidden && (
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <div className="text-sm text-muted-foreground">
              {t("health.notices.hiddenTitle")}
            </div>
            {hidden && hidden.length > 0 && (
              <Button
                variant="ghost"
                size="sm"
                onClick={() => setConfirmClear(true)}
              >
                {t("health.notices.showAll")}
              </Button>
            )}
          </div>
          <div className="rounded-lg bg-background_alt p-2.5 md:rounded-2xl">
            {shownHidden === undefined ? (
              <Skeleton className="h-10 w-full" />
            ) : shownHidden.length === 0 ? (
              <div className="px-1 py-2 text-sm text-muted-foreground">
                {t("health.notices.noneHidden")}
              </div>
            ) : (
              <div className="flex flex-col">
                {shownHidden.map((problem) => (
                  <HealthProblemRow key={problem.id} problem={problem} />
                ))}
              </div>
            )}
          </div>
        </div>
      )}
      <AlertDialog open={confirmClear} onOpenChange={setConfirmClear}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t("health.notices.showAllTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {t("health.notices.showAllDesc")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>
              {t("button.cancel", { ns: "common" })}
            </AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "destructive" })}
              onClick={unhideAll}
            >
              {t("health.notices.showAll")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
