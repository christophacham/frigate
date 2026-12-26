import { baseUrl } from "@/api/baseUrl";
import { AuthContext } from "@/context/auth-context";
import { getUserNamespacedKey } from "@/hooks/use-user-persistence";
import { get, update } from "idb-keyval";
import { useContext } from "react";
import useSWR from "swr";

// Store references only. Access to the original media and its metadata is
// checked again on the server whenever the saved list is opened.
export type Bookmark = {
  source: "review" | "events";
  id: string;
  camera: string;
};

export function useBookmarks() {
  const { auth } = useContext(AuthContext);
  const key =
    auth.isLoading || (auth.isAuthenticated && !auth.user)
      ? null
      : getUserNamespacedKey(`bookmarks:${baseUrl}`, auth.user?.username);
  const { data, error, mutate } = useSWR(
    key,
    async (id: string) => (await get<Bookmark[]>(id)) ?? [],
    { shouldRetryOnError: false },
  );

  async function setBookmark(bookmark: Bookmark, saved: boolean) {
    if (!key) return;
    // Update atomically so changes from another tab survive this write.
    await update<Bookmark[]>(key, (items = []) => {
      const rest = items.filter(
        (item) => item.id !== bookmark.id || item.source !== bookmark.source,
      );
      return saved ? [bookmark, ...rest] : rest;
    });
    await mutate();
  }

  return { bookmarks: data, error, setBookmark };
}
