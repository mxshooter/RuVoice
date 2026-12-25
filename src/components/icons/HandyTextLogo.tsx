// Brand wordmark; not translated.
const WORDMARK_PREFIX = "Ru";
const WORDMARK_SUFFIX = "Voice";

const HandyTextLogo = ({
  width,
  height,
  className,
}: {
  width?: number;
  height?: number;
  className?: string;
}) => {
  return (
    <svg
      width={width}
      height={height}
      className={className}
      viewBox="0 0 380 112"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <text
        x="190"
        y="84"
        textAnchor="middle"
        style={{
          fontFamily:
            "'Avenir Next', Avenir, 'Segoe UI', system-ui, -apple-system, sans-serif",
          fontWeight: 500,
          fontSize: "86px",
          letterSpacing: "-2px",
        }}
      >
        <tspan style={{ fill: "var(--color-text)" }}>{WORDMARK_PREFIX}</tspan>
        <tspan style={{ fontWeight: 800, fill: "var(--color-wordmark)" }}>
          {WORDMARK_SUFFIX}
        </tspan>
      </text>
    </svg>
  );
};

export default HandyTextLogo;
