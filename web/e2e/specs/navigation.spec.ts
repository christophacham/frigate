/**
 * Navigation tests -- CRITICAL tier.
 *
 * Covers responsive header link set, conditional
 * nav items (faces, chat, classification), settings menu navigation,
 * unknown-route redirect to /, and mobile-specific nav behaviors.
 */

import { test, expect } from "../fixtures/frigate-test";
import { BasePage } from "../pages/base.page";

const PRIMARY_ROUTES = ["/review", "/explore", "/export"] as const;

test.describe("Navigation — primary links @critical", () => {
  test("every primary link is visible and navigates", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    for (const route of PRIMARY_ROUTES) {
      await expect(
        frigateApp.page.locator(`a[href="${route}"]`).first(),
      ).toBeVisible();
    }
    const base = new BasePage(frigateApp.page, !frigateApp.isMobile);
    for (const route of PRIMARY_ROUTES) {
      await base.navigateTo(route);
      await expect(frigateApp.page).toHaveURL(new RegExp(route));
      await expect(frigateApp.page.locator("#pageRoot")).toBeVisible();
    }
  });

  test("logo links home", async ({ frigateApp }) => {
    await frigateApp.goto("/review");
    await frigateApp.page.locator("header a[href='/']").first().click();
    await expect(frigateApp.page).toHaveURL(/\/$/);
  });

  test("unknown route redirects to /", async ({ frigateApp }) => {
    await frigateApp.page.goto("/nonexistent-route");
    await frigateApp.page.waitForSelector("#pageRoot", { timeout: 10_000 });
    await expect(frigateApp.page).toHaveURL(/\/$/);
    await expect(
      frigateApp.page.locator("[data-camera='front_door']"),
    ).toBeVisible({ timeout: 10_000 });
  });
});

test.describe("Navigation — conditional items @critical", () => {
  test("/faces is hidden when face_recognition.enabled is false", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    await frigateApp.page.getByRole("button", { name: "More options" }).click();
    await expect(
      frigateApp.page.locator('a[href="/faces"]').first(),
    ).toHaveCount(0);
  });

  test("/faces is visible when face_recognition.enabled is true", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: { face_recognition: { enabled: true } },
    });
    await frigateApp.goto("/");
    await frigateApp.page.getByRole("button", { name: "More options" }).click();
    await expect(
      frigateApp.page.locator('a[href="/faces"]').first(),
    ).toBeVisible();
  });

  test("/chat is hidden when no agent has the chat role", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        genai: {
          descriptions_only: {
            provider: "ollama",
            model: "llava",
            roles: ["descriptions"],
          },
        },
      },
    });
    await frigateApp.goto("/");
    await frigateApp.page.getByRole("button", { name: "More options" }).click();
    await expect(
      frigateApp.page.locator('a[href="/chat"]').first(),
    ).toHaveCount(0);
  });

  test("/chat is visible when an agent has the chat role", async ({
    frigateApp,
  }) => {
    await frigateApp.installDefaults({
      config: {
        genai: {
          chat_agent: {
            provider: "ollama",
            model: "llava",
            roles: ["chat"],
          },
        },
      },
    });
    await frigateApp.goto("/");
    await frigateApp.page.getByRole("button", { name: "More options" }).click();
    await expect(
      frigateApp.page.locator('a[href="/chat"]').first(),
    ).toBeVisible();
  });

  test("/classification is visible for admin on desktop", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/");
    await frigateApp.page.getByRole("button", { name: "More options" }).click();
    await expect(
      frigateApp.page.locator('a[href="/classification"]').first(),
    ).toBeVisible();
  });
});

test.describe("Navigation — settings menu (desktop) @critical", () => {
  test.skip(({ frigateApp }) => frigateApp.isMobile, "Desktop dropdown");

  const TARGETS = [
    { label: "Settings", url: /\/settings/ },
    { label: "Health and Metrics", url: /\/system/ },
    { label: "Logs", url: /\/logs/ },
    { label: "Configuration Editor", url: /\/config/ },
  ];

  for (const target of TARGETS) {
    test(`menu → ${target.label} navigates`, async ({ frigateApp }) => {
      await frigateApp.goto("/");
      await frigateApp.page
        .getByRole("button", { name: "More options" })
        .click();
      await frigateApp.page.getByLabel(target.label, { exact: true }).click();
      await expect(frigateApp.page).toHaveURL(target.url);
    });
  }
});

test.describe("Navigation — mobile @critical @mobile", () => {
  test("the object path time picker fits on a narrow screen", async ({
    frigateApp,
  }) => {
    await frigateApp.page.setViewportSize({ width: 390, height: 844 });
    await frigateApp.goto("/playground");
    const picker = frigateApp.page
      .getByRole("combobox")
      .filter({ hasText: "Last 24 hours" });
    await expect(picker).toBeInViewport({ ratio: 0.99 });
    await picker.click();
    await expect(
      frigateApp.page.getByRole("option", { name: "Last 6 hours" }),
    ).toBeVisible();
  });

  test("mobile header shows labeled destinations", async ({ frigateApp }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    await expect(frigateApp.page.locator("header nav a")).toHaveText([
      "Live",
      "Review",
      "Search",
      "Saved",
    ]);
    for (const route of PRIMARY_ROUTES) {
      await expect(
        frigateApp.page.locator(`a[href="${route}"]`).first(),
      ).toBeVisible();
    }
  });

  test("mobile nav survives route change", async ({ frigateApp }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.goto("/");
    const reviewLink = frigateApp.page.locator('header a[href="/review"]');
    await reviewLink.click();
    await expect(frigateApp.page).toHaveURL(/\/review/);
    await expect(
      frigateApp.page.locator('a[href="/review"]').first(),
    ).toBeVisible();
  });

  // iOS 26+ blurs the top of a Home Screen web app unless WebKit finds an
  // opaque, fixed box at least 90% wide, 4px below the top centre
  test("installed app has an opaque fixed strip under the status bar", async ({
    frigateApp,
  }) => {
    test.skip(!frigateApp.isMobile, "Mobile-only");
    await frigateApp.page.addInitScript(() => {
      Object.defineProperty(window.navigator, "standalone", { value: true });
    });
    await frigateApp.goto("/");
    const strip = await frigateApp.page.evaluate(() => {
      // WebKit's hit test ignores pointer-events, elementFromPoint does not
      const x = window.innerWidth / 2;
      const el = Array.from(document.querySelectorAll("body *")).find((e) => {
        const r = e.getBoundingClientRect();
        return (
          getComputedStyle(e).position == "fixed" &&
          r.left <= x &&
          r.right >= x &&
          r.top <= 4 &&
          r.bottom > 6
        );
      });
      if (!el) return null;
      const style = getComputedStyle(el);
      return {
        widthShare: el.getBoundingClientRect().width / window.innerWidth,
        background: style.backgroundColor,
        opacity: style.opacity,
      };
    });
    expect(strip).not.toBeNull();
    expect(strip!.widthShare).toBeGreaterThan(0.9);
    // WebKit blends a colour below 0.75 alpha with the page; require solid
    const alpha = strip!.background.match(/rgba?\(([^)]+)\)/)![1].split(",")[3];
    expect(Number(alpha ?? 1)).toBe(1);
    expect(Number(strip!.opacity)).toBe(1);
  });
});
