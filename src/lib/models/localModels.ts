import type { ModelInfo } from "@/bindings";
import { isGigaamModel } from "./gigaam";

/**
 * Custom models that live in the models folder and aren't in the curated
 * catalog. GigaAM ONNX bundles have their own list; these are user files.
 */
export const isInstalledLocalModel = (info: ModelInfo): boolean =>
  info.is_custom &&
  info.is_downloaded &&
  info.source === "Local" &&
  !isGigaamModel(info);
