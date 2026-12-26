import type { ModelInfo } from "@/bindings";

/**
 * Models that live in the models folder and aren't in the curated catalog:
 * GigaAM ONNX bundles and custom files added by hand. They're always ready.
 */
export const isInstalledLocalModel = (info: ModelInfo): boolean =>
  info.is_custom && info.is_downloaded && info.source === "Local";
