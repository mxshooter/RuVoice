import { Resvg } from "@resvg/resvg-js";
import fs from "node:fs";

const [, , svgPath, pngPath, width = "1024"] = process.argv;
if (!svgPath || !pngPath) {
  console.error(
    "usage: bun scripts/release/render_svg.mjs <input.svg> <output.png> [width]",
  );
  process.exit(1);
}
const svg = fs.readFileSync(svgPath, "utf8");
const resvg = new Resvg(svg, {
  fitTo: { mode: "width", value: parseInt(width, 10) },
});
fs.writeFileSync(pngPath, resvg.render().asPng());
