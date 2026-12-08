import katex from "katex";
import { useMemo } from "react";

interface MathFormulaProps {
  latex: string;
  display?: boolean;
}

/**
 * Renders static, author-curated LaTeX formulas via self-hosted KaTeX.
 * Never pass untrusted user input into this component.
 */
export function MathFormula({ latex, display = true }: MathFormulaProps) {
  const html = useMemo(
    () =>
      katex.renderToString(latex, {
        displayMode: display,
        throwOnError: false,
        strict: "ignore",
      }),
    [latex, display]
  );

  return (
    <span
      className={display ? "math-display" : "math-inline"}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
