import { useId } from "react";

/** The tray icon (V-hand silhouette + state badge), drawn in currentColor like a macOS template image. */
type TrayIconState = "idle" | "recording" | "transcribing";

const Hand = () => (
  <g>
    <rect x="21" y="48.5" width="22" height="12" rx="4.5" />
    <rect
      width="8.8"
      height="27.5"
      rx="4.4"
      transform="translate(26.8 36) rotate(-14) translate(-4.4 -27.5)"
    />
    <rect
      width="8.8"
      height="28.5"
      rx="4.4"
      transform="translate(37.2 36) rotate(14) translate(-4.4 -28.5)"
    />
    <rect
      width="8.8"
      height="14.5"
      rx="4.4"
      transform="translate(21.5 42.5) rotate(-52) translate(-4.4 -14.5)"
    />
    <rect x="17.4" y="31" width="29.2" height="22.4" rx="11" />
  </g>
);

const TrayIcon = ({
  state,
  size,
}: {
  state: TrayIconState;
  size: number | string;
}) => {
  const maskId = useId().replace(/:/g, "");
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      className="fill-current"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      {state !== "idle" && (
        <defs>
          <mask id={maskId}>
            <rect width="64" height="64" fill="#ffffff" />
            {state === "recording" ? (
              <circle cx="52" cy="51.5" r="8.4" fill="#000000" />
            ) : (
              <>
                <circle cx="44.5" cy="51.5" r="4.9" fill="#000000" />
                <circle cx="50.5" cy="51.5" r="4.9" fill="#000000" />
                <circle cx="56.5" cy="51.5" r="4.9" fill="#000000" />
              </>
            )}
          </mask>
        </defs>
      )}
      <g mask={state === "idle" ? undefined : `url(#${maskId})`}>
        <Hand />
      </g>
      {state === "recording" && <circle cx="52" cy="51.5" r="5.2" />}
      {state === "transcribing" && (
        <>
          <circle cx="44.5" cy="51.5" r="2.7" />
          <circle cx="50.5" cy="51.5" r="2.7" />
          <circle cx="56.5" cy="51.5" r="2.7" />
        </>
      )}
    </svg>
  );
};

export default TrayIcon;
