import { useState } from "react";
import { ERAS } from "../data/curriculum";
import type { PaperGuide } from "../data/papers";
import type { ProgressState } from "../lib/progress";
import { MathFormula } from "./MathFormula";
import { QuizCard } from "./QuizCard";
import { EditorialBarChart } from "./SvgCharts";

type ReaderTab = "all" | "sections" | "equations" | "tables" | "notes";

interface PaperReaderViewProps {
  paper: PaperGuide;
  progress: ProgressState;
  onToggleRead: (paperId: string) => void;
  onPassQuiz: (quizId: string) => void;
  onUpdateNote: (paperId: string, text: string) => void;
}

export function PaperReaderView({
  paper,
  progress,
  onToggleRead,
  onPassQuiz,
  onUpdateNote,
}: PaperReaderViewProps) {
  const [tab, setTab] = useState<ReaderTab>("all");
  const era = ERAS.find((e) => e.id === paper.eraId);
  const isRead = progress.readPapers.includes(paper.id);
  const noteText = progress.paperNotes[paper.id] ?? "";

  const showSections = tab === "all" || tab === "sections";
  const showEquations = tab === "all" || tab === "equations";
  const showTables = tab === "all" || tab === "tables";
  const showNotes = tab === "all" || tab === "notes";

  return (
    <article>
      <header className="paper-header">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <p className="eyebrow" style={{ margin: 0 }}>
            Interactive Paper Guide · {era?.roman} · {paper.year}
          </p>
          <div className="btn-row">
            <a href={paper.url} target="_blank" rel="noreferrer" className="btn btn-sm">
              Original Paper ↗
            </a>
            <button
              type="button"
              className={`btn btn-sm ${isRead ? "btn-primary" : ""}`}
              onClick={() => onToggleRead(paper.id)}
            >
              {isRead ? "✓ Marked Read" : "Mark Paper Read"}
            </button>
          </div>
        </div>

        <h1 className="page-title" style={{ marginTop: 10 }}>
          {paper.title}
        </h1>

        <div className="paper-meta-row">
          <span>{paper.authors}</span>
          <span>·</span>
          <span>{paper.venue}</span>
          <span>·</span>
          <span className="tnum">~{paper.readingMinutes} min guided study</span>
        </div>

        <p style={{ margin: 0, fontSize: 15.5, color: "var(--ink)", maxWidth: "74ch" }}>
          <strong>Core thesis:</strong> {paper.oneLineThesis}
        </p>
      </header>

      <div className="section-tabs" role="tablist" aria-label="Paper reading sections">
        {(
          [
            ["all", "Complete Guide"],
            ["sections", `Extracted Passages (${paper.sections.length})`],
            ["equations", `Equations (${paper.equations.length})`],
            ["tables", `Tables & Charts (${paper.tables.length + (paper.chart ? 1 : 0)})`],
            ["notes", "Study Notes & Quiz"],
          ] as [ReaderTab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={tab === key}
            className={`section-tab ${tab === key ? "active" : ""}`}
            onClick={() => setTab(key)}
          >
            {label}
          </button>
        ))}
      </div>

      {showSections && (
        <section>
          <h2 className="section-title" style={{ marginTop: 12, borderTop: 0, paddingTop: 0 }}>
            Key Extracted Sections &amp; Annotated Passages
          </h2>
          {paper.sections.map((sec) => (
            <div key={sec.id} style={{ marginBottom: 28 }}>
              <h3 className="sub-title">{sec.heading}</h3>
              <div className="excerpt-block">
                <div className="excerpt-label">{sec.sectionRef}</div>
                <p className="excerpt-quote">“{sec.excerpt}”</p>
                <p className="excerpt-annotation">
                  <strong style={{ color: "var(--ink)" }}>Editorial commentary:</strong> {sec.annotation}
                </p>
              </div>
              <ul style={{ margin: "10px 0 0", paddingLeft: 20, color: "var(--ink-2)", fontSize: 14 }}>
                {sec.keyTakeaways.map((tk) => (
                  <li key={tk} style={{ marginBottom: 4 }}>
                    {tk}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </section>
      )}

      {showEquations && (
        <section>
          <h2 className="section-title">Equation Anatomy</h2>
          {paper.equations.map((eq) => (
            <div className="equation-panel" key={eq.title}>
              <div className="eyebrow">{eq.title}</div>
              <div className="equation-math">
                <MathFormula latex={eq.latex} display />
              </div>
              <p style={{ margin: "0 0 14px", fontSize: 14, color: "var(--ink-2)" }}>
                <strong style={{ color: "var(--ink)" }}>Intuition:</strong> {eq.intuition}
              </p>
              <div className="term-grid">
                {eq.terms.map((t) => (
                  <div className="term-item" key={t.symbol}>
                    <span className="term-sym">{t.symbol}</span>
                    <span>{t.meaning}</span>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </section>
      )}

      {showTables && (
        <section>
          <h2 className="section-title">Extracted Tables &amp; Figures</h2>
          {paper.chart && <EditorialBarChart data={paper.chart} />}
          {paper.tables.map((tbl) => (
            <div key={tbl.caption} style={{ marginBottom: 24 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 10, flexWrap: "wrap" }}>
                <h3 className="sub-title" style={{ marginBottom: 4 }}>
                  {tbl.caption}
                </h3>
                <span className="chart-source">{tbl.sourceRef}</span>
              </div>
              <div className="table-scroll">
                <table className="editorial-table">
                  <thead>
                    <tr>
                      {tbl.columns.map((c) => (
                        <th key={c}>{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {tbl.rows.map((row, rIdx) => (
                      <tr
                        key={rIdx}
                        className={tbl.highlightRow === rIdx ? "highlight-row" : undefined}
                      >
                        {row.map((cell, cIdx) => (
                          <td key={cIdx} className={cIdx > 0 ? "tnum" : undefined}>
                            {cell}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </section>
      )}

      {showNotes && (
        <section>
          <h2 className="section-title">Comprehension Check &amp; Margin Notes</h2>
          <QuizCard
            key={paper.quiz.id}
            quiz={paper.quiz}
            passed={progress.passedQuizzes.includes(paper.quiz.id)}
            onPass={onPassQuiz}
          />
          <div style={{ marginTop: 22 }}>
            <label htmlFor={`note-${paper.id}`} className="eyebrow" style={{ display: "block", marginBottom: 8 }}>
              Personal Reading Notes (saved locally in browser)
            </label>
            <textarea
              id={`note-${paper.id}`}
              className="code-editor"
              style={{ minHeight: 120, fontFamily: "var(--font-sans)", fontSize: 14 }}
              placeholder="Write your questions, derivations, or RTX 5090 replication notes for this paper..."
              value={noteText}
              onChange={(e) => onUpdateNote(paper.id, e.target.value)}
            />
          </div>
        </section>
      )}
    </article>
  );
}
