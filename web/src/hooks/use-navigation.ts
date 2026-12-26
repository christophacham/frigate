import { ENV } from "@/env";
import { FrigateConfig } from "@/types/frigateConfig";
import { NavData } from "@/types/navigation";
import { useMemo } from "react";
import {
  LuBookmark,
  LuConstruction,
  LuLayers,
  LuSearch,
  LuVideo,
} from "react-icons/lu";
import { MdCategory, MdChat } from "react-icons/md";
import { TbFaceId } from "react-icons/tb";
import useSWR from "swr";
import { useIsAdmin } from "./use-is-admin";

export const ID_LIVE = 1;
export const ID_REVIEW = 2;
export const ID_EXPLORE = 3;
export const ID_EXPORT = 4;
export const ID_PLAYGROUND = 5;
export const ID_FACE_LIBRARY = 6;
export const ID_CLASSIFICATION = 7;
export const ID_CHAT = 8;

export default function useNavigation() {
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });
  const isAdmin = useIsAdmin();

  const hasChatAgent = useMemo(
    () =>
      Object.values(config?.genai ?? {}).some((agent) =>
        agent?.roles?.includes("chat"),
      ),
    [config?.genai],
  );

  return useMemo(
    () =>
      [
        {
          id: ID_LIVE,
          icon: LuVideo,
          title: "menu.live.title",
          url: "/",
        },
        {
          id: ID_REVIEW,
          icon: LuLayers,
          title: "menu.review",
          url: "/review",
        },
        {
          id: ID_EXPLORE,
          icon: LuSearch,
          title: "menu.explore",
          url: "/explore",
        },
        {
          id: ID_EXPORT,
          icon: LuBookmark,
          title: "menu.saved",
          url: "/export",
        },
        {
          id: ID_PLAYGROUND,
          icon: LuConstruction,
          title: "menu.uiPlayground",
          url: "/playground",
          feature: true,
          enabled: isAdmin && ENV !== "production",
        },
        {
          id: ID_FACE_LIBRARY,
          icon: TbFaceId,
          title: "menu.faceLibrary",
          url: "/faces",
          feature: true,
          enabled: !!config?.face_recognition.enabled && isAdmin,
        },
        {
          id: ID_CLASSIFICATION,
          icon: MdCategory,
          title: "menu.classification",
          url: "/classification",
          feature: true,
          enabled: isAdmin,
        },
        {
          id: ID_CHAT,
          icon: MdChat,
          title: "menu.chat",
          url: "/chat",
          feature: true,
          enabled: isAdmin && hasChatAgent,
        },
      ] as NavData[],
    [config?.face_recognition?.enabled, hasChatAgent, isAdmin],
  );
}
