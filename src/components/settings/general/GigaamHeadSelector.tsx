import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";
import type { GigaamHead } from "@/bindings";
import { useSettings } from "@/hooks/useSettings";
import { Dropdown, type DropdownOption } from "@/components/ui/Dropdown";
import { SettingContainer } from "@/components/ui/SettingContainer";

interface GigaamHeadSelectorProps {
  descriptionMode?: "tooltip" | "inline";
  grouped?: boolean;
}

export const GigaamHeadSelector: React.FC<GigaamHeadSelectorProps> = ({
  descriptionMode = "tooltip",
  grouped = false,
}) => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const selectedHead = getSetting("gigaam_head") ?? "e2e";

  const options = useMemo<DropdownOption[]>(
    () => [
      {
        value: "e2e",
        label: t("settings.modelSettings.gigaamHead.options.e2e"),
      },
      {
        value: "raw",
        label: t("settings.modelSettings.gigaamHead.options.raw"),
      },
    ],
    [t],
  );

  return (
    <SettingContainer
      title={t("settings.modelSettings.gigaamHead.title")}
      description={t("settings.modelSettings.gigaamHead.description")}
      descriptionMode={descriptionMode}
      grouped={grouped}
      layout="horizontal"
    >
      <Dropdown
        options={options}
        selectedValue={selectedHead}
        onSelect={(value) => updateSetting("gigaam_head", value as GigaamHead)}
        disabled={isUpdating("gigaam_head")}
      />
    </SettingContainer>
  );
};
