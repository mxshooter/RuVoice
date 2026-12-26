import type { ModelInfo } from "@/bindings";

/** Brand label shown on the GigaAM model rows. */
export const GIGAAM_BRAND = "GigaAM";

/** GigaAM ONNX models bundled by RuVoice (always seeded by the backend). */
export const GIGAAM_MODEL_IDS = [
  "gigaam-v4",
  "gigaam-multilingual-v2",
] as const;

export const isGigaamModel = (info: Pick<ModelInfo, "id">): boolean =>
  (GIGAAM_MODEL_IDS as readonly string[]).includes(info.id);

/** Sort key: v4 first, then Multilingual v2. */
export const gigaamOrder = (id: string): number => {
  const index = (GIGAAM_MODEL_IDS as readonly string[]).indexOf(id);
  return index === -1 ? GIGAAM_MODEL_IDS.length : index;
};
