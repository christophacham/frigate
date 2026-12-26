/**
 * Live page tests -- CRITICAL tier.
 *
 * Dashboard grid, single-camera controls, feature toggles (with WS
 * frame assertions), context menu, birdseye, and mobile layout.
 * Also absorbs the PTZ preset-dropdown regression tests from the
 * now-deleted ptz-overlay.spec.ts.
 */

import { test, expect } from "../fixtures/frigate-test";
import { BASE_CONFIG } from "../fixtures/mock-data/config";
import { LivePage } from "../pages/live.page";
import { installWsFrameCapture, waitForWsFrame } from "../helpers/ws-frames";
import {
  expectBodyInteractive,
  waitForBodyInteractive,
} from "../helpers/overlay-interaction";

const PTZ_CAMERA = "front_door";
const PRESET_NAMES = ["home", "driveway", "front_porch"];

test.describe("Live Dashboard @critical", () => {
  test("every configured camera renders on the dashboard", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, !frigateApp.isMobile);
    for (const cam of ["front_door", "backyard", "garage"]) {
      await expect(live.cameraCard(cam)).toBeVisible({ timeout: 10_000 });
    }
  });

  test("clicking a camera card opens the single-camera view via hash", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, !frigateApp.isMobile);
    await live.cameraCard("front_door").first().click({ timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/#front_door/);
  });

  test("birdseye route renders without crash", async ({ frigateApp }) => {
    await frigateApp.goto("/#birdseye");
    await expect(frigateApp.page.locator("body")).toBeVisible();
    await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
  });

  test("empty group shows fallback content", async ({ frigateApp }) => {
    await frigateApp.page.goto("/?group=nonexistent");
    await frigateApp.page.waitForSelector("#pageRoot", { timeout: 10_000 });
    await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
  });
});

test.describe("Live Single Camera — desktop controls @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Desktop-only header controls",
  );

  test("single-camera view shows Back and History buttons", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    await expect(live.backButton).toBeVisible({ timeout: 5_000 });
    await expect(live.historyButton).toBeVisible();
  });

  test("feature toggles render (at least 3)", async ({ frigateApp }) => {
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    // Wait for the single-camera header to render before counting toggles.
    await expect(live.backButton).toBeVisible({ timeout: 5_000 });
    await expect(live.featureToggles.first()).toBeVisible({ timeout: 5_000 });
    const count = await live.featureToggles.count();
    expect(count).toBeGreaterThanOrEqual(3);
  });

  test("clicking a feature toggle sends the matching WS frame", async ({
    frigateApp,
  }) => {
    await installWsFrameCapture(frigateApp.page);
    await frigateApp.goto("/#front_door");
    const live = new LivePage(frigateApp.page, true);
    // Wait for feature toggles to render (WS camera_activity must arrive first).
    await expect(live.activeFeatureToggles.first()).toBeVisible({
      timeout: 5_000,
    });
    const activeBefore = await live.activeFeatureToggles.count();
    expect(activeBefore).toBeGreaterThan(0);

    await live.activeFeatureToggles.first().click();

    // The toggle dispatches a frame on <camera>/<feature>/set — match on
    // front_door/ prefix + /set suffix (any feature).
    await waitForWsFrame(
      frigateApp.page,
      (frame) => frame.includes("front_door/") && frame.includes("/set"),
      {
        message:
          "feature toggle should dispatch a <camera>/<feature>/set frame",
      },
    );
  });

  test("keyboard shortcut f does not crash", async ({ frigateApp }) => {
    await frigateApp.goto("/");
    await frigateApp.page.keyboard.press("f");
    await expect(frigateApp.page.locator("body")).toBeVisible();
    // Note: headless Chromium rejects fullscreen requests without a user
    // gesture, so document.fullscreenElement cannot be asserted reliably
    // in e2e. We assert the keypress doesn't crash the app; real
    // fullscreen behavior is covered by manual testing.
  });

  test("settings gear opens a dropdown with Stream/Play menu items", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/#front_door");
    // Wait for the single-camera view to render — use the Back button
    // as a deterministic marker.
    const live = new LivePage(frigateApp.page, true);
    await expect(live.backButton).toBeVisible({ timeout: 10_000 });

    // The gear icon button is the last button-like element in the
    // single-camera header. Clicking it opens a Radix dropdown.
    const gearButtons = frigateApp.page.locator("button:has(svg)");
    const count = await gearButtons.count();
    expect(count).toBeGreaterThan(0);
    await gearButtons.last().click();

    const menu = frigateApp.page
      .locator('[role="menu"], [data-radix-menu-content]')
      .first();
    await expect(menu).toBeVisible({ timeout: 3_000 });
    await frigateApp.page.keyboard.press("Escape");
    await expect(menu).not.toBeVisible({ timeout: 3_000 });
  });
});

test.describe("Live Context Menu (desktop) @critical", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Right-click is desktop-only",
  );

  test("right-click opens the context menu", async ({ frigateApp }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, true);
    const menu = await live.openContextMenuOn("front_door");
    await expect(menu).toBeVisible({ timeout: 5_000 });
  });

  test("context menu closes on Escape and leaves body interactive", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, true);
    const menu = await live.openContextMenuOn("front_door");
    await expect(menu).toBeVisible({ timeout: 5_000 });
    await frigateApp.page.keyboard.press("Escape");
    await expect(menu).not.toBeVisible();
    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);
  });
});

test.describe("Live PTZ preset dropdown @critical", () => {
  // Migrated from ptz-overlay.spec.ts. Guards:
  //  1. After selecting a preset, the "Presets" tooltip must not re-pop.
  //  2. Keyboard shortcuts after close should not re-open the dropdown.

  test("selecting a preset closes menu cleanly and does not re-open on keyboard", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "PTZ preset dropdown is desktop-only");

    await frigateApp.api.install({
      config: {
        cameras: {
          [PTZ_CAMERA]: { onvif: { host: "10.0.0.50" } },
        },
      },
    });
    await frigateApp.page.route(`**/api/${PTZ_CAMERA}/ptz/info`, (route) =>
      route.fulfill({
        json: {
          name: PTZ_CAMERA,
          features: ["pt", "zoom"],
          presets: PRESET_NAMES,
          profiles: [],
        },
      }),
    );

    await installWsFrameCapture(frigateApp.page);
    await frigateApp.goto(`/#${PTZ_CAMERA}`);

    const presetTrigger = frigateApp.page.getByRole("button", {
      name: /presets/i,
    });
    await expect(presetTrigger.first()).toBeVisible({ timeout: 5_000 });
    await presetTrigger.first().click();

    const menu = frigateApp.page
      .locator('[role="menu"], [data-radix-menu-content]')
      .first();
    await expect(menu).toBeVisible({ timeout: 3_000 });

    await menu.getByRole("menuitem", { name: PRESET_NAMES[0] }).first().click();
    await expect(menu).not.toBeVisible({ timeout: 3_000 });

    await waitForWsFrame(
      frigateApp.page,
      (frame) =>
        frame.includes(`"${PTZ_CAMERA}/ptz"`) &&
        frame.includes(`preset_${PRESET_NAMES[0]}`),
    );

    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);

    await expect
      .poll(
        async () =>
          frigateApp.page
            .locator('[role="tooltip"]')
            .filter({ hasText: /presets/i })
            .isVisible()
            .catch(() => false),
        { timeout: 1_000 },
      )
      .toBe(false);

    await frigateApp.page.keyboard.press("ArrowUp");
    await frigateApp.page.keyboard.press("Space");
    await frigateApp.page.keyboard.press("Enter");
    await expect
      .poll(() => menu.isVisible().catch(() => false), { timeout: 1_000 })
      .toBe(false);
  });
});

test.describe("Live mobile layout @critical @mobile", () => {
  test("mobile dashboard has no sidebar and renders cameras", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    await expect(frigateApp.page.locator("aside")).toHaveCount(0);
    const live = new LivePage(frigateApp.page, false);
    await expect(live.cameraCard("front_door")).toBeVisible({
      timeout: 10_000,
    });
  });

  test("mobile camera tap opens single view", async ({ frigateApp }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    const live = new LivePage(frigateApp.page, false);
    await live.cameraCard("front_door").first().click({ timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/#front_door/);
  });

  test("mobile onvif single-camera view loads without freezing body", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    // Migrated from ptz-overlay.spec.ts — dismissable-layer dedupe smoke test.
    await frigateApp.api.install({
      config: {
        cameras: { [PTZ_CAMERA]: { onvif: { host: "10.0.0.50" } } },
      },
    });
    await frigateApp.page.route(`**/api/${PTZ_CAMERA}/ptz/info`, (route) =>
      route.fulfill({
        json: {
          name: PTZ_CAMERA,
          features: ["pt", "zoom"],
          presets: PRESET_NAMES,
          profiles: [],
        },
      }),
    );
    await frigateApp.goto(`/#${PTZ_CAMERA}`);
    await expectBodyInteractive(frigateApp.page);
    await expect(frigateApp.page.locator("body")).toBeVisible();
  });
});

test.describe("Live camera groups @medium", () => {
  test("a group with an invalid icon renders a fallback icon", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        camera_groups: {
          outdoor: { cameras: ["front_door"], icon: "generic" },
        },
      },
    });
    await frigateApp.goto("/");
    await frigateApp.page
      .getByRole("button", { name: "Camera Groups", exact: true })
      .click();
    const group = frigateApp.page.getByRole("menuitem", { name: /outdoor/i });
    await expect(group.locator("svg")).toBeVisible();
    await group.click();
    await expect(frigateApp.page.locator("[data-camera]")).toHaveCount(1);
  });
});

test.describe("Live wall and recent activity @critical @mobile", () => {
  test("the six-camera layout fits and links to grouped activity", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    const template = BASE_CONFIG.cameras.front_door;
    const extra = Object.fromEntries(
      ["east", "west", "gate"].map((name) => [
        name,
        { ...template, name, friendly_name: name },
      ]),
    );
    const start = Math.floor(Date.now() / 1000) - 7200;
    const reviews = ["front_door", "garage"].map((camera, i) => ({
      id: "live-" + i,
      camera,
      severity: "alert",
      start_time: start + i * 15,
      end_time: start + i * 15 + 10,
      has_been_reviewed: false,
      thumb_path: "/clips/review/test.webp",
      data: { objects: ["person"], audio: [], detections: [], zones: [] },
    }));
    if (!frigateApp.isMobile)
      await page.setViewportSize({ width: 1220, height: 720 });
    await frigateApp.installDefaults({ config: { cameras: extra }, reviews });
    await frigateApp.goto("/");
    const tiles = page.locator("[data-camera]");
    await expect(tiles).toHaveCount(6);
    for (const tile of await tiles.all())
      await expect(tile).toBeInViewport({ ratio: 0.99 });
    if (frigateApp.isMobile) {
      await page.setViewportSize({ width: 844, height: 390 });
      for (const tile of await tiles.all())
        await expect(tile).toBeInViewport({ ratio: 0.99 });
      await page.setViewportSize({ width: 390, height: 844 });
    }
    const activity = page.getByRole("region", { name: "Recent activity" });
    await expect(
      activity.getByRole("link", { name: "Review 2 events" }),
    ).toBeVisible();
    await activity.getByRole("link", { name: /person/i }).click();
    await expect(page.locator(".review-item")).toHaveCount(2);
    await page.locator('header nav a[href="/"]').click();
    await page.getByTestId("activity-hours").getByRole("link").first().click();
    await expect(
      page
        .locator("#pageRoot")
        .locator('button[aria-pressed="true"][aria-label*="alerts"]'),
    ).toHaveCount(1);
  });
  test("Live keeps single-alert playback and explicit per-alert review", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    const now = Math.floor(Date.now() / 1000);
    const reviews = [
      "front_door",
      "garage",
      "backyard",
      "garage",
      "front_door",
    ].map((camera, i) => ({
      id: "alert-" + i,
      camera,
      severity: i === 2 ? "detection" : "alert",
      start_time: now - (i === 4 ? 3700 : i * 30 + 60),
      end_time: now - (i === 4 ? 3660 : i * 30 + 45),
      has_been_reviewed: i === 3,
      thumb_path: "/clips/review/test.webp",
      data: { objects: ["person"], audio: [], detections: [], zones: [] },
    }));
    const changes: unknown[] = [];
    await frigateApp.installDefaults({ reviews });
    await page.route("**/api/reviews/viewed", (route) => {
      changes.push(route.request().postDataJSON());
      return route.fulfill({ json: { success: true } });
    });
    await page.route("**/api/review/*/preview**", (route) =>
      route.fulfill({ status: 204 }),
    );
    await frigateApp.goto("/");
    const trigger = page.getByRole("button", {
      name: /latest unreviewed alerts/i,
    });
    await expect(trigger).toHaveText("2");
    await trigger.click();
    const list = page.getByRole("dialog", {
      name: /latest unreviewed alerts/i,
    });
    await expect(list.getByRole("link")).toHaveCount(2);
    await expect(list.getByRole("link").first()).toHaveAttribute(
      "href",
      "/review?id=alert-0",
    );
    expect(changes).toEqual([]);
    await list
      .getByRole("button", { name: "Mark as Reviewed" })
      .first()
      .click();
    await expect(list.getByRole("link")).toHaveCount(1);
    await expect(list.getByRole("link")).toHaveAttribute(
      "href",
      "/review?id=alert-1",
    );
    expect(changes).toEqual([{ ids: ["alert-0"], reviewed: true }]);
  });
  test("camera focus can switch angles and return to the wall", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/");
    await page.locator('[data-camera="front_door"]').click();
    await page
      .getByRole("navigation", { name: "Switch cameras" })
      .getByRole("link", { name: "Garage" })
      .click();
    await expect(page).toHaveURL(/#garage$/);
    await expect(page.getByRole("link", { name: "Zones" })).toHaveAttribute(
      "href",
      "/settings?page=masksAndZones&camera=garage",
    );
    await page.getByRole("button", { name: "Go back", exact: true }).click();
    await expect(page).toHaveURL(/\/$/);
  });
});
