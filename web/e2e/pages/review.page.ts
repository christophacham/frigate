/**
 * Review/events page object.
 *
 * Encapsulates severity tab, filter bar, calendar, and mobile filter
 * drawer selectors. Does NOT own assertions.
 */

import type { Locator, Page } from "@playwright/test";
import { BasePage } from "./base.page";

export class ReviewPage extends BasePage {
  constructor(page: Page, isDesktop: boolean) {
    super(page, isDesktop);
  }

  get allTab(): Locator {
    return this.page.getByRole("radio", { name: "All", exact: true });
  }

  get alertsTab(): Locator {
    return this.page.getByRole("radio", { name: "Alerts", exact: true });
  }

  get detectionsTab(): Locator {
    return this.page.getByRole("radio", { name: "Detections", exact: true });
  }

  get motionTab(): Locator {
    return this.page.getByRole("radio", { name: "Motion" });
  }

  get camerasFilterTrigger(): Locator {
    return this.page.getByRole("button", { name: /cameras/i }).first();
  }

  get calendarTrigger(): Locator {
    return this.page.getByRole("button", { name: /24 hours|calendar|date/i });
  }

  get showReviewedToggle(): Locator {
    return this.page.getByRole("checkbox", { name: "Unreviewed", exact: true });
  }

  get reviewItems(): Locator {
    return this.page.locator(".review-item");
  }

  /** Hold through selection and release, including the browser's follow-up click. */
  async longPressFirstItem() {
    const image = this.reviewItems.first().locator("img").first();
    await image.waitFor();
    const rect = await image.boundingBox();
    if (!rect) throw new Error("Review image missing");
    const session = await this.page.context().newCDPSession(this.page);
    try {
      await session.send("Input.dispatchTouchEvent", {
        type: "touchStart",
        touchPoints: [
          { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 },
        ],
      });
      await this.page.getByText("1 selected", { exact: true }).waitFor();
    } finally {
      await session.send("Input.dispatchTouchEvent", {
        type: "touchEnd",
        touchPoints: [],
      });
      await session.detach();
    }
  }

  /** The filter popover content (desktop) or drawer (mobile). */
  get filterOverlay(): Locator {
    return this.page
      .locator(
        '[data-radix-popper-content-wrapper], [role="dialog"], [data-vaul-drawer]',
      )
      .first();
  }
}
