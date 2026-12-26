import { useModelStore } from "@/stores/modelStore";
import type { useOnboardingModels } from "./useOnboardingModels";

type Models = ReturnType<typeof useOnboardingModels>;

/**
 * Cancel the previous pick's download and start this one unless it's on disk.
 * False when the app doesn't offer the model.
 */
export const downloadPick = (
  models: Models,
  id: string,
  downloadId: string | null,
): boolean => {
  const local = models.localModels.some((m) => m.id === id);
  const gigaam = models.gigaamModels.find((m) => m.id === id);
  const model = models.offered.find((m) => m.id === id);
  const info = model && models.infoFor(model);
  if (!local && !gigaam && (!model || !info)) return false;
  const previous = models.offered.find((m) => m.id === downloadId);
  const previousInfo = previous && models.infoFor(previous);
  if (
    previousInfo &&
    previousInfo.id !== id &&
    models.downloadState(previous).state === "downloading"
  )
    useModelStore.getState().cancelDownload(previousInfo.id);
  const previousGigaam = models.gigaamModels.find((m) => m.id === downloadId);
  if (
    previousGigaam &&
    previousGigaam.id !== id &&
    models.stateFor(previousGigaam).state === "downloading"
  )
    useModelStore.getState().cancelDownload(previousGigaam.id);
  if (gigaam) {
    // A new pick, or a retry after a failed download.
    if (
      !gigaam.is_downloaded &&
      (downloadId !== id || models.stateFor(gigaam).state === "failed")
    )
      models.startFor(gigaam);
    return true;
  }
  // A model already on disk (local/custom) needs no download.
  if (local || !model || !info) return true;
  // A new pick, or a retry after a failed download.
  if (
    !info.is_downloaded &&
    (downloadId !== id || models.downloadState(model).state === "failed")
  )
    models.startDownload(model);
  return true;
};
