import type { FrigateApp } from "../fixtures/frigate-test";

export function systemTab(frigateApp: FrigateApp, name: string) {
  const label = name === "general" ? "Hardware" : name;
  return frigateApp.page
    .locator(`[aria-label="Select ${label}" i]:not([inert] *)`)
    .first();
}
