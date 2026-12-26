/** Grouping and bulk review use numeric timestamps, matching the review API. */
import { test, expect } from "../fixtures/frigate-test";
import { grantClipboardPermissions, readClipboard } from "../helpers/clipboard";
import { ReviewPage } from "../pages/review.page";

// The first three overlap or have a gap of exactly 60 seconds. A short
// overlapping event must not reset the latest end. The fourth is right on the
// five-minute cap, and the fifth starts just beyond the idle timeout.
const start = Math.floor(Date.now() / 1000) - 7200;
const reviews = [
  [0, 100],
  [5, 9],
  [160, 265],
  [300, 320],
  [381, 400],
]
  .map(([from, to], i) => ({
    id: `group-${i}`,
    camera: i % 2 ? "front_door" : "garage",
    severity: i === 1 ? "detection" : "alert",
    start_time: start + from,
    end_time: start + to,
    has_been_reviewed: i === 1,
    thumb_path: `/clips/review/group-${i}.webp`,
    data: { audio: [], detections: [], objects: ["person"], zones: [] },
  }))
  .reverse();

test.describe("Grouped review @critical @mobile", () => {
  test.beforeEach(async ({ frigateApp }) => {
    await frigateApp.page.route(/\/api\/review(\?|$)/, (route) =>
      route.fulfill({ json: reviews }),
    );
  });

  test("keeps groups stable when switching severity and changes the grouping gap", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/review?focus=group-0");
    await expect(page.getByText("3 groups", { exact: true })).toBeVisible();
    await expect(page.locator(".review-item")).toHaveCount(3);
    await page.getByRole("radio", { name: "Alerts", exact: true }).click();
    await expect(page.locator(".review-item")).toHaveCount(2);
    await expect(page.getByText("3 groups", { exact: true })).toBeVisible();
    await page.getByRole("radio", { name: "All", exact: true }).click();
    await page.getByRole("combobox", { name: "Group by interval" }).click();
    await page.getByRole("option", { name: "30s gap" }).click();
    await expect(page.getByText("4 groups", { exact: true })).toBeVisible();
    await page.getByRole("combobox", { name: "Group by interval" }).click();
    await page.getByRole("option", { name: "No grouping" }).click();
    await expect(page.getByText("5 events", { exact: true })).toBeVisible();
  });

  test("only updates unfinished review work and can undo exactly that subset", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    const mutations: unknown[] = [];
    await page.route("**/api/reviews/viewed", (route) => {
      mutations.push(route.request().postDataJSON());
      return route.fulfill({ json: { success: true } });
    });
    await frigateApp.goto("/review?focus=group-0");
    await page.getByRole("button", { name: "Mark 2 reviewed" }).click();
    await expect(page.getByText("3 / 5 reviewed")).toBeVisible();
    expect(mutations).toEqual([
      { ids: ["group-0", "group-2"], reviewed: true },
    ]);
    await page.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(page.getByText("1 / 5 reviewed")).toBeVisible();
    await expect(page.locator(".review-item")).toHaveCount(3);
    expect(mutations[1]).toEqual({
      ids: ["group-0", "group-2"],
      reviewed: false,
    });
  });

  test("opens a single event without marking its neighbors", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    const updates: unknown[] = [];
    await page.route("**/api/reviews/viewed", (route) => {
      updates.push(route.request().postDataJSON());
      return route.fulfill({ json: { success: true } });
    });
    await frigateApp.goto("/review?focus=group-0");
    await page.locator(".review-item").first().click();
    await expect(
      page.getByRole("button", { name: "Playback", exact: true }),
    ).toBeVisible();
    expect(updates).toEqual([]);
    await page
      .getByRole("button", { name: "Mark reviewed", exact: true })
      .click();
    await expect(page.getByText("2 / 5 reviewed")).toBeVisible();
    expect(updates).toEqual([{ ids: ["group-0"], reviewed: true }]);
  });

  test("release after a long press keeps review actions available in both layouts", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Touch gesture");
    const { page } = frigateApp;
    await frigateApp.goto("/review?focus=group-0");
    const review = new ReviewPage(page, false);
    for (const mode of ["grouped", "timeline"]) {
      if (mode === "timeline")
        await page
          .getByRole("button", { name: "Timeline", exact: true })
          .click();
      await review.longPressFirstItem();
      await expect(
        page.getByRole("button", { name: "Export", exact: true }),
      ).toBeVisible();
      await page.getByText("Unselect", { exact: true }).click();
      await expect(page.getByText("1 selected", { exact: true })).toHaveCount(
        0,
      );
    }
  });

  test("swiping left reviews just the touched event and supports undo", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Touch gesture");
    const { page } = frigateApp;
    const changes: unknown[] = [];
    await page.route("**/api/reviews/viewed", (route) => {
      changes.push(route.request().postDataJSON());
      return route.fulfill({ json: { success: true } });
    });
    await frigateApp.goto("/review?focus=group-0");
    const thumbnail = page
      .locator(".review-item")
      .first()
      .locator("img")
      .first();
    await expect(thumbnail).toBeVisible();
    await thumbnail.evaluate((target) => {
      const move = (type: string, clientX: number) => {
        const point = new Touch({
          identifier: 1,
          target,
          clientX,
          clientY: 40,
        });
        const points = type === "touchend" ? [] : [point];
        target.dispatchEvent(
          new TouchEvent(type, {
            bubbles: true,
            cancelable: true,
            touches: points,
            targetTouches: points,
            changedTouches: [point],
          }),
        );
      };
      move("touchstart", 130);
      move("touchmove", 40);
      move("touchend", 40);
    });
    await expect(page.getByText("2 / 5 reviewed")).toBeVisible();
    expect(changes).toEqual([{ ids: ["group-0"], reviewed: true }]);
    await page.getByRole("button", { name: "Undo", exact: true }).click();
    await expect(page.getByText("1 / 5 reviewed")).toBeVisible();
    expect(changes[1]).toEqual({ ids: ["group-0"], reviewed: false });
  });

  test("a Live link reveals a reviewed event without changing the queue preference", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/review");
    const pending = page.getByRole("checkbox", { name: "Unreviewed" });
    await pending.click();
    await expect(pending).toBeChecked();
    await frigateApp.goto("/review?focus=group-1&cameras=front_door,garage");
    await expect(page.locator(".review-item")).toHaveCount(3);
    await expect(pending).not.toBeChecked();
    await frigateApp.goto("/review");
    await expect(pending).toBeChecked();
  });

  test("Timeline clears pending alerts when they are explicitly reviewed", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    let marked: string[] = [];
    await page.route(/\/api\/review(\?|$)/, (route) =>
      route.fulfill({
        json: reviews.map((x) => ({
          ...x,
          has_been_reviewed: x.has_been_reviewed || marked.includes(x.id),
        })),
      }),
    );
    await page.route("**/api/review/summary**", (route) =>
      route.fulfill({
        json: {
          last24Hours: {
            total_alert: 4,
            total_detection: 1,
            reviewed_alert: marked.length,
            reviewed_detection: 1,
          },
        },
      }),
    );
    await page.route("**/api/reviews/viewed", (route) => {
      marked = route.request().postDataJSON().ids;
      return route.fulfill({ json: { success: true } });
    });
    await frigateApp.goto("/review");
    await page.getByRole("checkbox", { name: "Unreviewed" }).check();
    await page.getByRole("button", { name: "Timeline", exact: true }).click();
    await expect(page.locator(".review-item")).toHaveCount(4);
    await page
      .getByRole("button", { name: "Mark these items as reviewed" })
      .click();
    await expect
      .poll(() => marked)
      .toEqual(["group-4", "group-3", "group-2", "group-0"]);
    await expect(page.locator(".review-item")).toHaveCount(0);
    await page.getByRole("button", { name: "Grouped review" }).click();
    await expect(page.getByText("5 / 5 reviewed")).toBeVisible();
  });

  test("a single review export links directly to the exported video list", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await page.route("**/api/export/garage/start/**", (route) =>
      route.fulfill({ json: { success: true } }),
    );
    await frigateApp.goto("/review?focus=group-0");
    await page
      .locator(".review-item")
      .first()
      .click({ modifiers: ["Control"] });
    await page.getByRole("button", { name: "Export", exact: true }).click();
    await expect(
      page.getByRole("link", { name: "View", exact: true }),
    ).toHaveAttribute("href", /\/export\?section=exports$/);
  });

  test("recording playback still shares a timestamp URL", async ({
    frigateApp,
  }) => {
    test.skip(frigateApp.isMobile, "Desktop clipboard fallback");
    const { page } = frigateApp;
    await grantClipboardPermissions(page.context());
    await page.route("**/api/*/recordings**", (route) =>
      route.fulfill({ json: [] }),
    );
    await page.route("**/api/recordings/unavailable**", (route) =>
      route.fulfill({ json: [] }),
    );
    await frigateApp.goto("/review?focus=group-0");
    await page.locator(".review-item").first().click();
    await page.getByRole("button", { name: "Playback", exact: true }).click();
    await page.getByRole("button", { name: "Actions" }).click();
    await page.getByRole("menuitem", { name: "Share Timestamp" }).click();
    await page.getByRole("button", { name: "Share Timestamp URL" }).click();
    await expect
      .poll(() => readClipboard(page))
      .toMatch(/\/review\?timestamp=garage_\d+$/);
  });
});
