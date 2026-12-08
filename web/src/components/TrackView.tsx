import { useState } from "react";
import { ERAS, LESSONS, type Lesson } from "../data/curriculum";
import { PAPERS } from "../data/papers";
import type { ProgressState } from "../lib/progress";
import { runPythonInBrowser } from "../lib/pyodide";
import { MathFormula } from "./MathFormula";
import { QuizCard } from "./QuizCard";

interface TrackViewProps {
  lesson: Lesson;
  progress: ProgressState;
  onToggleComplete: (lessonId: string) => void;
  onPassQuiz: (quizId: string) => void;
  onSelectLesson: (lessonId: string) => void;
  onOpenPaper: (paperId: string) => void;
  onOpenExperiment: (expId: string) => void;
}

export function TrackView({
  lesson,
  progress,
  onToggleComplete,
  onPassQuiz,
  onSelectLesson,
  onOpenPaper,
  onOpenExperiment,
}: TrackViewProps) {
  const [code, setCode] = useState(lesson.tryItPython.code);
  const [output, setOutput] = useState<string>(
    'Click "Run Python (Pyodide)" to execute this snippet right in your browser.'
  );
  const [running, setRunning] = useState(false);

  const era = ERAS.find((e) => e.id === lesson.eraId);
  const paper = PAPERS.find((p) => p.id === lesson.relatedPaperId);
  const idx = LESSONS.findIndex((l) => l.id === lesson.id);
  const prevLesson = idx > 0 ? LESSONS[idx - 1] : null;
  const nextLesson = idx < LESSONS.length - 1 ? LESSONS[idx + 1] : null;
  const isDone = progress.completedLessons.includes(lesson.id);

  const handleRunPython = async () => {
    setRunning(true);
    setOutput("Initializing browser Python runtime...");
    try {
      const res = await runPythonInBrowser(code, (msg) => setOutput(msg));
      const combined = res.stderr ? `${res.stdout}\n[stderr]\n${res.stderr}` : res.stdout;
      setOutput(`${combined.trim()}\n\n— Executed in ${res.durationMs} ms (Pyodide WASM + NumPy)`);
    } catch (err) {
      setOutput(
        `Unable to load browser Pyodide runtime (${err instanceof Error ? err.message : String(err)}).\n` +
          `Tip: Copy this snippet into your local Python 3.12 / RTX 5090 environment or open the Colab notebook.`
      );
    } finally {
      setRunning(false);
    }
  };

  return (
    <article>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <p className="eyebrow" style={{ margin: 0 }}>
          {era?.roman} ({era?.years}) · Lesson {lesson.order} of {LESSONS.length} · ~{lesson.durationMin} min
        </p>
        <button
          type="button"
          className={`btn btn-sm ${isDone ? "btn-primary" : ""}`}
          onClick={() => onToggleComplete(lesson.id)}
        >
          {isDone ? "✓ Completed" : "Mark Lesson Complete"}
        </button>
      </div>

      <h1 className="page-title" style={{ marginTop: 10 }}>
        {lesson.title}
      </h1>
      <p className="page-lead">{lesson.summary}</p>

      <div className="excerpt-block">
        <div className="excerpt-label">Learning Objectives</div>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18, color: "var(--ink)" }}>
          {lesson.objectives.map((obj) => (
            <li key={obj} style={{ marginBottom: 4 }}>
              {obj}
            </li>
          ))}
        </ul>
      </div>

      {lesson.sections.map((sec) => (
        <section key={sec.heading}>
          <h2 className="section-title">{sec.heading}</h2>
          <p style={{ maxWidth: "var(--max-reading)", color: "var(--ink)" }}>{sec.body}</p>
          {sec.bullets && (
            <ul style={{ maxWidth: "var(--max-reading)", color: "var(--ink-2)", paddingLeft: 20 }}>
              {sec.bullets.map((b) => (
                <li key={b} style={{ marginBottom: 6 }}>
                  {b}
                </li>
              ))}
            </ul>
          )}
        </section>
      ))}

      {lesson.formula && (
        <section className="equation-panel">
          <div className="eyebrow" style={{ marginBottom: 6 }}>
            Core Formulation · {lesson.formula.label}
          </div>
          <div className="equation-math">
            <MathFormula latex={lesson.formula.latex} display />
          </div>
        </section>
      )}

      {lesson.comparisonTable && (
        <section>
          <h3 className="sub-title">{lesson.comparisonTable.caption}</h3>
          <div className="table-scroll">
            <table className="editorial-table">
              <thead>
                <tr>
                  {lesson.comparisonTable.columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {lesson.comparisonTable.rows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {row.map((cell, cIdx) => (
                      <td key={cIdx} className={cIdx === 0 ? "mono" : undefined}>
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section>
        <h2 className="section-title">Try It Yourself · {lesson.tryItPython.title}</h2>
        <p style={{ color: "var(--ink-2)", marginTop: 0 }}>{lesson.tryItPython.description}</p>
        <div className="btn-row" style={{ marginBottom: 10 }}>
          <button
            type="button"
            className="btn btn-accent btn-sm"
            disabled={running}
            onClick={handleRunPython}
          >
            {running ? "Running Python..." : "▶ Run Python (Pyodide)"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setCode(lesson.tryItPython.code)}
          >
            Reset Code
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onOpenExperiment(lesson.relatedExperimentId)}
          >
            Open Full RTX 5090 Experiment →
          </button>
        </div>

        <div className="code-split">
          <textarea
            className="code-editor"
            aria-label="Editable Python exercise"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck={false}
          />
          <pre className="code-output">{output}</pre>
        </div>
      </section>

      <QuizCard
        key={lesson.quiz.id}
        quiz={lesson.quiz}
        passed={progress.passedQuizzes.includes(lesson.quiz.id)}
        onPass={onPassQuiz}
      />

      <hr className="rule" />

      <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
        <div className="btn-row">
          {prevLesson && (
            <button
              type="button"
              className="btn"
              onClick={() => onSelectLesson(prevLesson.id)}
            >
              ← L{prevLesson.order}: {prevLesson.title.slice(0, 28)}…
            </button>
          )}
        </div>
        <div className="btn-row">
          {paper && (
            <button type="button" className="btn" onClick={() => onOpenPaper(paper.id)}>
              Read Source Paper: {paper.shortTitle}
            </button>
          )}
          {nextLesson && (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onSelectLesson(nextLesson.id)}
            >
              Next: L{nextLesson.order} →
            </button>
          )}
        </div>
      </div>
    </article>
  );
}
