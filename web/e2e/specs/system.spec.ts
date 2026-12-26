/**
 * System page tests -- MEDIUM tier (promoted to cover migrated
 * RestartDialog test from radix-overlay-regressions.spec.ts).
 *
 * Tab switching, version + last-refreshed display, and the
 * RestartDialog cancel flow.
 */

import { test, expect, FrigateApp } from "../fixtures/frigate-test";
import {
  expectBodyInteractive,
  waitForBodyInteractive,
} from "../helpers/overlay-interaction";
import { systemTab } from "../helpers/system-tabs";

async function selectTab(frigateApp: FrigateApp, name: string) {
  await systemTab(frigateApp, name).click();
}

async function expectTabActive(frigateApp: FrigateApp, name: string) {
  await expect(systemTab(frigateApp, name)).toHaveAttribute(
    "data-state",
    "on",
    {
      timeout: 5_000,
    },
  );
}

test.describe("System — tabs @medium", () => {
  test("general tab is active by default via #general hash", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    if (!frigateApp.isMobile) {
      await expect(systemTab(frigateApp, "storage")).toBeVisible();
      await expect(systemTab(frigateApp, "cameras")).toBeVisible();
    }
  });

  test("Storage tab activates and deactivates General", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "off",
    );
  });

  test("Cameras tab activates", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "cameras");
    await expectTabActive(frigateApp, "cameras");
  });

  test("general tab shows version and last-refreshed", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await expect(frigateApp.page.getByText("0.15.0-test")).toBeVisible();

    if (frigateApp.isMobile) {
      await expect(frigateApp.page.getByText(/Last refreshed/)).toHaveCount(0);
      await expect(frigateApp.page.getByText(/Just now|ago/)).toBeVisible();
    } else {
      await expect(frigateApp.page.getByText(/Last refreshed/)).toBeVisible();
    }
  });

  test("storage tab renders content after switching", async ({
    frigateApp,
  }) => {
    await frigateApp.page.route("**/api/recordings/storage", (route) =>
      route.fulfill({
        json: { garage: { usage: 2048, bandwidth: 55, usage_percent: 1 } },
      }),
    );
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
    await expect(
      frigateApp.page.getByText("Camera Storage", { exact: true }),
    ).toBeVisible();
  });

  test("cameras tab renders each configured camera", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "cameras");
    await expectTabActive(frigateApp, "cameras");
    // Cameras tab lists every camera from config/stats. The default
    // mock has front_door, backyard, garage.
    for (const cam of ["front_door", "backyard", "garage"]) {
      await expect(
        frigateApp.page
          .getByText(new RegExp(cam.replace("_", ".?"), "i"))
          .first(),
      ).toBeVisible({ timeout: 10_000 });
    }
  });

  test("enrichments tab renders when semantic search is enabled", async ({
    frigateApp,
  }) => {
    // Override config to guarantee the enrichments tab is present.
    // System.tsx shows the tab when semantic_search.enabled === true.
    await frigateApp.installDefaults({
      config: { semantic_search: { enabled: true } },
    });
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "enrichments");
    await expectTabActive(frigateApp, "enrichments");
  });
});

test.describe("System — RestartDialog @medium", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Desktop menu interaction",
  );

  test("cancelling restart leaves body interactive", async ({ frigateApp }) => {
    // Migrated from radix-overlay-regressions.spec.ts.
    await frigateApp.goto("/");

    const more = frigateApp.page.getByRole("button", { name: "More options" });
    await more.click();
    await frigateApp.page.getByRole("menuitem", { name: /restart/i }).click();

    const cancel = frigateApp.page.getByRole("button", { name: /cancel/i });
    await expect(cancel).toBeVisible({ timeout: 3_000 });
    await cancel.click();

    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);

    await more.click();
    await expect(
      frigateApp.page
        .locator('[role="menu"], [data-radix-menu-content]')
        .first(),
    ).toBeVisible({ timeout: 3_000 });
  });
});

test.describe("System — mobile @medium @mobile", () => {
  test.skip(({ frigateApp }) => !frigateApp.isMobile, "Mobile-only");

  test("tabs render at mobile viewport", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toBeVisible({
      timeout: 15_000,
    });
  });

  test("switching tabs works at mobile viewport", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
  });

  test("labeled tabs remain reachable on a narrow phone", async ({
    frigateApp,
  }) => {
    await frigateApp.page.setViewportSize({ width: 320, height: 740 });
    await frigateApp.goto("/system#general");
    for (const name of ["Health", "Storage", "Cameras", "Hardware"]) {
      await expect(systemTab(frigateApp, name)).toBeInViewport();
    }
    await selectTab(frigateApp, "cameras");
    await expectTabActive(frigateApp, "cameras");
  });
});
