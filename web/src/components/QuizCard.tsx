import { useState } from "react";
import type { QuizQuestion } from "../data/papers";

interface QuizCardProps {
  quiz: QuizQuestion;
  passed: boolean;
  onPass: (quizId: string) => void;
}

export function QuizCard({ quiz, passed, onPass }: QuizCardProps) {
  const [selected, setSelected] = useState<number | null>(null);
  const [submitted, setSubmitted] = useState(false);

  const handleSubmit = () => {
    if (selected === null) return;
    setSubmitted(true);
    if (selected === quiz.correctIndex) {
      onPass(quiz.id);
    }
  };

  const isCorrect = submitted && selected === quiz.correctIndex;

  return (
    <section className="quiz-box" aria-label="Concept Checkpoint">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
        <span className="eyebrow" style={{ margin: 0 }}>
          Concept Checkpoint
        </span>
        {passed && <span className="tag tag-ok">Verified</span>}
      </div>
      <p style={{ margin: "8px 0 0", fontWeight: 600, color: "var(--ink)" }}>{quiz.question}</p>

      <div className="quiz-options">
        {quiz.options.map((opt, idx) => {
          let cls = "quiz-option";
          if (submitted) {
            if (idx === quiz.correctIndex) cls += " correct";
            else if (idx === selected) cls += " wrong";
          } else if (idx === selected) {
            cls += " selected";
          }
          return (
            <button
              key={idx}
              type="button"
              className={cls}
              onClick={() => {
                setSelected(idx);
                setSubmitted(false);
              }}
            >
              <span className="mono" style={{ marginRight: 8, color: "var(--ink-3)" }}>
                {String.fromCharCode(65 + idx)}.
              </span>
              {opt}
            </button>
          );
        })}
      </div>

      <div className="btn-row">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={selected === null}
          onClick={handleSubmit}
        >
          Check Answer
        </button>
        {submitted && !isCorrect && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setSelected(null);
              setSubmitted(false);
            }}
          >
            Try Again
          </button>
        )}
      </div>

      {submitted && (
        <div className="quiz-feedback">
          <strong style={{ color: isCorrect ? "var(--ok)" : "var(--danger)", marginRight: 6 }}>
            {isCorrect ? "Correct." : "Not quite."}
          </strong>
          {quiz.explanation}
        </div>
      )}
    </section>
  );
}
