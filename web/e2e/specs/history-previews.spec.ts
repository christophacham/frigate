import { test, expect, type FrigateApp } from "../fixtures/frigate-test";
import { BASE_CONFIG } from "../fixtures/mock-data/config";
import { PLACEHOLDER_PNG } from "../helpers/api-mocker";
import { mockRecordingCoverage } from "../helpers/mock-overrides";
import { LivePage } from "../pages/live.page";

const hour = 3600;
const now = Date.parse("2026-07-01T15:30:00Z") / 1000;
const cameras = ["front_door", "backyard", "garage"];

async function mockHistory({ page }: FrigateApp, archived: boolean) {
  await page.clock.setFixedTime(now * 1000);
  const target = now - 30 - (archived ? 3 * hour : 0);
  const start = Math.floor(target / hour) * hour;
  await mockRecordingCoverage(page, target);

  // The preview endpoint includes clips touching either end of the range.
  const previews = cameras.flatMap((camera) =>
    [start - hour, start, start + hour].map((time) => ({
      camera,
      start: time,
      end: time + hour,
      src: `/clips/previews/${camera}-${time}.mp4`,
      type: "video/mp4",
    })),
  );
  const requests: string[] = [];
  await page.route(/\/(api\/preview|clips\/previews)\//, (route) => {
    const path = new URL(route.request().url()).pathname;
    requests.push(path);
    const camera = path.split("/")[3];
    if (path.endsWith("/frames")) {
      return route.fulfill({
        json: [-2, 0, 2].map((dt) => `preview_${camera}-${target + dt}.webp`),
      });
    }
    if (path.endsWith(".webp")) {
      return route.fulfill({ contentType: "image/png", body: PLACEHOLDER_PNG });
    }
    if (path.endsWith("/frame_pack") || path.endsWith(".mp4")) {
      return route.fulfill({ status: 204 });
    }
    return route.fulfill({
      json: archived
        ? previews.filter((p) => camera === "all" || p.camera === camera)
        : [],
    });
  });
  return { requests, target, start };
}

test.describe("History preview traffic @high @mobile", () => {
  for (const archived of [false, true]) {
    test(`${archived ? "MP4" : "WebP"} previews wait for recording playback`, async ({
      frigateApp,
    }) => {
      const { page } = frigateApp;
      const { requests, target, start } = await mockHistory(
        frigateApp,
        archived,
      );

      // The mock VOD playlist never starts. Wait through the loading indicator
      // so a slow first segment cannot silently trigger background downloads.
      const playlist = page.waitForRequest("**/vod/front_door/**/master.m3u8");
      await frigateApp.goto(`/review?timestamp=front_door_${target}`);
      await playlist;
      const recording = page.locator("video").first();
      await recording.dispatchEvent("play");
      await expect(page.getByLabel("Loading…").first()).toBeVisible();
      expect(requests).toEqual([]);

      await recording.dispatchEvent("playing");
      for (const camera of frigateApp.isMobile ? ["front_door"] : cameras) {
        await expect
          .poll(() =>
            requests.some((path) =>
              archived
                ? path.endsWith(`/${camera}-${start}.mp4`)
                : path.includes(`/${camera}/`) && path.endsWith("/frame_pack"),
            ),
          )
          .toBe(true);
      }
      if (frigateApp.isMobile) {
        expect(requests.filter((path) => /backyard|garage/.test(path))).toEqual(
          [],
        );
      }
    });
  }

  test("scrubbing a notification before playback loads only the target hour", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Mouse drag");
    const { page } = frigateApp;
    const { requests, target, start } = await mockHistory(frigateApp, true);
    await page.route("**/api/review/item", (route) =>
      route.fulfill({
        json: { camera: "front_door", start_time: target, severity: "alert" },
      }),
    );
    await frigateApp.goto("/review?id=item");
    const handle = page.getByRole("scrollbar").first();
    await handle.hover();
    expect(requests).toEqual([]);
    await page.mouse.down();
    const src = `/clips/previews/front_door-${start}.mp4`;
    await expect.poll(() => requests).toContain(src);
    await page.mouse.up();
    expect([...new Set(requests)]).toEqual([
      `/api/preview/front_door/start/${start}/end/${start + hour}`,
      src,
    ]);
  });

  test("a camera can be switched while History from Live is still loading", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Desktop camera row");
    const { page } = frigateApp;
    const { requests } = await mockHistory(frigateApp, false);
    await frigateApp.goto("/#front_door");
    const live = new LivePage(page, true);
    await live.historyButton.click();
    const playlist = page.waitForRequest("**/vod/backyard/**/master.m3u8");
    await page.getByRole("button", { name: "Backyard", exact: true }).click();
    await playlist;
    await expect(page.getByLabel("Loading…").first()).toBeVisible();
    expect(requests).toEqual([]);
  });

  test("offscreen cameras wait for the user to scroll to them", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Desktop camera row");
    const { page } = frigateApp;
    const extra = Object.fromEntries(
      Array.from({ length: 12 }, (_, i) => {
        const name = `extra_${i}`;
        return [
          name,
          { ...BASE_CONFIG.cameras.garage, name, friendly_name: name },
        ];
      }),
    );
    await frigateApp.installDefaults({ config: { cameras: extra } });
    const { requests, target } = await mockHistory(frigateApp, false);
    await frigateApp.goto(`/review?timestamp=front_door_${target}`);
    const last = page.getByRole("button", { name: "extra_11" });
    await expect(last).not.toBeInViewport();
    await page.locator("video").dispatchEvent("playing");
    await expect
      .poll(() => requests)
      .toContainEqual(expect.stringMatching(/backyard.*frame_pack/));
    expect(requests.some((path) => path.includes("extra_11"))).toBe(false);

    await last.scrollIntoViewIfNeeded();
    await expect(last.locator("img")).toHaveAttribute(
      "src",
      /extra_11.*thumbnail.webp/,
    );
  });
});
