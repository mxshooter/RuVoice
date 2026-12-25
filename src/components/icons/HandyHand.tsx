/** Single-colour V-hand silhouette (our mark) for sidebar and file-drop icons. */
const HandyHand = ({
  width = 32,
  height = 32,
  className = "",
}: {
  width?: number | string;
  height?: number | string;
  className?: string;
}) => (
  <svg
    width={width}
    height={height}
    viewBox="0 0 64 64"
    className={className}
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
  >
    <g fill="currentColor">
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
  </svg>
);

export default HandyHand;
