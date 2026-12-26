import { test, expect } from "../../fixtures/frigate-test";
import { viewerProfile } from "../../fixtures/mock-data/profile";

test.describe("Settings overview @high @mobile", () => {
  test("a settings editor keeps the main navigation reachable after rotation", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile editor layout");
    const { page } = frigateApp;
    await frigateApp.goto("/settings?page=cameraRecording&camera=garage");
    const root = page.locator("#pageRoot");
    const editor = page.getByTestId("mobile-page");
    await expect(
      editor.getByRole("heading", { name: "Recording", exact: true }).first(),
    ).toBeVisible();
    const live = page.locator('header nav a[href="/"]');
    for (const [width, height] of [
      [390, 844],
      [844, 390],
    ]) {
      await page.setViewportSize({ width, height });
      await expect
        .poll(async () => {
          const [area, sheet] = await Promise.all([
            root.boundingBox(),
            editor.boundingBox(),
          ]);
          return (
            !!area &&
            !!sheet &&
            Math.abs(area.y - sheet.y) < 1 &&
            Math.abs(area.height - sheet.height) < 1
          );
        })
        .toBe(true);
      await live.click({ trial: true });
    }
    await live.click();
    await expect(page.locator('[data-camera="garage"]')).toBeVisible();
  });

  test("the camera link selects its zones, live view and history", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        cameras: {
          garage: {
            zones: {
              parking: {
                friendly_name: "Parking bay",
                coordinates: "0.1,0.1,0.7,0.1,0.6,0.9,0.1,0.9",
              },
            },
          },
        },
      },
    });
    await frigateApp.goto("/settings?camera=garage");
    const root = frigateApp.page.locator("#pageRoot");
    await expect(
      root.getByLabel("Select a camera", { exact: true }),
    ).toContainText("Garage");
    await expect(
      root.getByRole("link", { name: "Open live view" }),
    ).toHaveAttribute("href", "/#garage");
    await expect(
      root.getByRole("link", { name: "Camera history" }),
    ).toHaveAttribute("href", "/explore?cameras=garage");
    const zone = root.getByRole("button", { name: "Parking bay" });
    await expect(zone).toHaveAttribute("aria-pressed", "true");
    await root.getByRole("button", { name: "Hide zones" }).click();
    await expect(zone).toHaveAttribute("aria-pressed", "false");
    await zone.click();
    await expect(
      root.locator("polygon[points='0.1,0.1,0.7,0.1,0.6,0.9,0.1,0.9']"),
    ).toHaveCount(1);
    await expect(
      root.getByRole("switch", { name: "Recording", exact: true }),
    ).toBeDisabled();
    const detection = root.getByRole("switch", {
      name: "Object detection",
      exact: true,
    });
    await expect(detection).toBeEnabled();
    await detection.click();
    await expect(detection).toHaveAttribute("aria-checked", "false");
    await detection.click();
    await expect(detection).toHaveAttribute("aria-checked", "true");
  });

  test("review preferences persist and full settings stay reachable", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/settings");
    const root = frigateApp.page.locator("#pageRoot");
    await root.getByLabel("Select Review", { exact: true }).click();
    const onlyNew = root.getByRole("switch", {
      name: "Only show unreviewed events",
    });
    await expect(onlyNew).toBeEnabled();
    await onlyNew.click();
    await expect(onlyNew).toHaveAttribute("aria-checked", "true");
    await root.getByLabel("Select Live view", { exact: true }).click();
    await expect(
      root.getByText("Recent activity", { exact: true }),
    ).toBeVisible();
    await root.getByLabel("Select Review", { exact: true }).click();
    await expect(onlyNew).toHaveAttribute("aria-checked", "true");
    await root.getByRole("button", { name: "All settings" }).click();
    await root.getByRole("button", { name: "Overview", exact: true }).click();
    await expect(onlyNew).toBeVisible();
  });

  test("viewer can change preferences but not camera configuration", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({ profile: viewerProfile() });
    await frigateApp.goto("/settings");
    const root = frigateApp.page.locator("#pageRoot");
    await expect(
      root.getByLabel("Select Live view", { exact: true }),
    ).toHaveAttribute("data-state", "on");
    await expect(
      root.getByLabel("Select Cameras", { exact: true }),
    ).toHaveCount(0);
    await expect(
      root.getByRole("switch", { name: "Recording", exact: true }),
    ).toHaveCount(0);
    await expect(
      root.getByLabel("Select Notifications", { exact: true }),
    ).toBeVisible();
  });
});
