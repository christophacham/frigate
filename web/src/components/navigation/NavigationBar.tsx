import Logo from "../Logo";
import GeneralSettings from "../menu/GeneralSettings";
import useNavigation from "@/hooks/use-navigation";
import { NavLink, Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { LuActivity, LuSettings } from "react-icons/lu";
import { isMobile } from "react-device-detect";
import { cn } from "@/lib/utils";
import { useIsAdmin } from "@/hooks/use-is-admin";
import { IoIosWarning } from "react-icons/io";
import {
  Drawer,
  DrawerContent,
  DrawerTrigger,
  DrawerTitle,
} from "../ui/drawer";
import useStatusMessages from "@/hooks/use-status-messages";
import StatusMessageList from "../StatusMessageList";
import { ChromeErrorBoundary } from "../ErrorBoundaries";

const linkClass = ({ isActive }: { isActive: boolean }) =>
  cn(
    "flex min-h-9 shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[13px] font-medium transition-colors hover:bg-secondary lg:px-3",
    isActive
      ? "bg-selected/15 text-selected"
      : "text-muted-foreground hover:text-foreground",
  );

export default function NavigationBar() {
  const { t } = useTranslation("common");
  const links = useNavigation();
  const admin = useIsAdmin();
  return (
    <header className="flex shrink-0 flex-wrap items-center gap-x-2 border-b bg-background_alt px-2 py-1 sm:gap-x-3 sm:px-4 sm:py-2">
      <Link
        to="/"
        className="flex shrink-0 items-center gap-1 text-lg font-semibold tracking-tight"
      >
        <Logo className="size-7 text-selected" />
        <span>{t("menu.brand")}</span>
      </Link>
      <nav
        aria-label={t("menu.primary")}
        className="no-scrollbar order-last flex w-full items-center justify-between gap-0.5 overflow-x-auto sm:order-none sm:w-auto sm:flex-1 sm:justify-start [&_a]:grow sm:[&_a]:grow-0"
      >
        {links
          .filter((item) => !item.feature)
          .map(({ id, icon: Icon, url, title }) => (
            <NavLink key={id} end to={url} className={linkClass}>
              <Icon className="hidden size-4 lg:block" />
              {t(title)}
            </NavLink>
          ))}
      </nav>
      <div className="ml-auto flex min-w-0 items-center gap-0.5">
        {isMobile && (
          <ChromeErrorBoundary>
            <StatusAlertNav />
          </ChromeErrorBoundary>
        )}
        {admin && (
          <NavLink to="/system" className={linkClass}>
            <LuActivity className="hidden size-4 lg:block" />
            {t("menu.system")}
          </NavLink>
        )}
        <NavLink to="/settings" className={linkClass}>
          <LuSettings className="hidden size-4 lg:block" />
          {t("menu.settings")}
        </NavLink>
        <ChromeErrorBoundary>
          <GeneralSettings />
        </ChromeErrorBoundary>
      </div>
    </header>
  );
}

function StatusAlertNav() {
  const { t } = useTranslation("common");
  const messages = useStatusMessages();

  const isAdmin = useIsAdmin();

  // problems link to admin-only pages
  if (!isAdmin || messages.length === 0) {
    return;
  }

  return (
    <Drawer>
      <DrawerTrigger asChild>
        <button
          aria-label={t("menu.systemMetrics")}
          data-testid="status-alert-trigger"
          className="flex size-8 items-center justify-center"
        >
          <IoIosWarning className="size-5 text-danger" />
        </button>
      </DrawerTrigger>
      <DrawerContent className="mx-1 max-h-[75dvh] overflow-hidden rounded-t-2xl">
        <DrawerTitle className="sr-only">{t("menu.systemMetrics")}</DrawerTitle>
        <StatusMessageList
          messages={messages}
          className="scrollbar-container w-full overflow-y-auto overflow-x-hidden px-4 py-4"
        />
      </DrawerContent>
    </Drawer>
  );
}
