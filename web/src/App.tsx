import { useEffect, useState } from "react";
import { ExperimentsView } from "./components/ExperimentsView";
import { OverviewView } from "./components/OverviewView";
import { PaperReaderView } from "./components/PaperReaderView";
import { SimulatorsView } from "./components/SimulatorsView";
import { TrackView } from "./components/TrackView";
import { ERAS, LESSONS } from "./data/curriculum";
import { EXPERIMENTS } from "./data/experiments";
import { PAPERS } from "./data/papers";
import { loadProgress, saveProgress, type ProgressState } from "./lib/progress";

type Section = "overview" | "tracks" | "papers" | "simulators" | "experiments";

export function App() {
  const [section, setSection] = useState<Section>("overview");
  const [lessonId, setLessonId] = useState(LESSONS[0].id);
  const [paperId, setPaperId] = useState(PAPERS[0].id);
  const [experimentId, setExperimentId] = useState(EXPERIMENTS[0].id);
  const [progress, setProgress] = useState<ProgressState>(() => loadProgress());
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light"
  );

  useEffect(() => {
    saveProgress(progress);
  }, [progress]);

  const toggleTheme = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("rl-atlas-theme", next);
    } catch {
      // Ignore restricted storage
    }
  };

  const toggleLessonComplete = (id: string) => {
    setProgress((prev) => ({
      ...prev,
      completedLessons: prev.completedLessons.includes(id)
        ? prev.completedLessons.filter((x) => x !== id)
        : [...prev.completedLessons, id],
    }));
  };

  const togglePaperRead = (id: string) => {
    setProgress((prev) => ({
      ...prev,
      readPapers: prev.readPapers.includes(id)
        ? prev.readPapers.filter((x) => x !== id)
        : [...prev.readPapers, id],
    }));
  };

  const recordQuizPass = (quizId: string) => {
    setProgress((prev) =>
      prev.passedQuizzes.includes(quizId)
        ? prev
        : { ...prev, passedQuizzes: [...prev.passedQuizzes, quizId] }
    );
  };

  const updatePaperNote = (id: string, text: string) => {
    setProgress((prev) => ({
      ...prev,
      paperNotes: { ...prev.paperNotes, [id]: text },
    }));
  };

  const openLesson = (id: string) => {
    setLessonId(id);
    setSection("tracks");
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const openPaper = (id: string) => {
    setPaperId(id);
    setSection("papers");
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const openExperiment = (id: string) => {
    setExperimentId(id);
    setSection("experiments");
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const totalUnits = LESSONS.length + PAPERS.length;
  const doneUnits = progress.completedLessons.length + progress.readPapers.length;
  const pct = Math.round((doneUnits / Math.max(1, totalUnits)) * 100);

  const activeLesson = LESSONS.find((l) => l.id === lessonId) ?? LESSONS[0];
  const activePaper = PAPERS.find((p) => p.id === paperId) ?? PAPERS[0];

  return (
    <div className="shell">
      <header className="topbar">
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <button
            type="button"
            className="icon-btn mobile-menu-btn"
            aria-label="Toggle syllabus navigation"
            onClick={() => setMobileMenuOpen((v) => !v)}
          >
            {mobileMenuOpen ? "Close" : "Index"}
          </button>
          <button
            type="button"
            className="brand"
            onClick={() => {
              setSection("overview");
              setMobileMenuOpen(false);
            }}
          >
            <span className="brand-mark">RL Atlas</span>
            <span className="brand-sub">AlphaGo → Deep Think</span>
          </button>
        </div>

        <nav className="topnav" aria-label="Primary navigation">
          {(
            [
              ["overview", "Atlas"],
              ["tracks", "Tracks"],
              ["papers", "Papers"],
              ["simulators", "Simulators"],
              ["experiments", "Experiments & 5090"],
            ] as [Section, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`topnav-btn ${section === id ? "active" : ""}`}
              onClick={() => {
                setSection(id);
                setMobileMenuOpen(false);
                window.scrollTo({ top: 0, behavior: "instant" });
              }}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="topbar-right">
          <div className="progress-pill tnum" title="Lessons completed + papers read">
            <span>{pct}%</span>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${pct}%` }} />
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={toggleTheme}
            aria-label="Toggle light or dark theme"
          >
            {theme === "light" ? "Dark" : "Light"}
          </button>
        </div>
      </header>

      <div className="shell-body">
        <aside className={`sidebar ${mobileMenuOpen ? "open" : ""}`} aria-label="Course syllabus">
          <div className="sidebar-section">
            <h2 className="sidebar-heading">Learning Tracks</h2>
            {ERAS.map((era) => {
              const lessonsInEra = LESSONS.filter((l) => l.eraId === era.id);
              return (
                <div key={era.id} style={{ marginBottom: 12 }}>
                  <div
                    className="mono"
                    style={{
                      fontSize: 10.5,
                      color: "var(--ink-3)",
                      padding: "4px 8px 2px",
                      fontWeight: 600,
                    }}
                  >
                    {era.roman} · {era.years}
                  </div>
                  <ul className="sidebar-list">
                    {lessonsInEra.map((l) => {
                      const done = progress.completedLessons.includes(l.id);
                      const isActive = section === "tracks" && l.id === activeLesson.id;
                      return (
                        <li key={l.id}>
                          <button
                            type="button"
                            className={`sidebar-item ${isActive ? "active" : ""}`}
                            onClick={() => openLesson(l.id)}
                          >
                            <span>
                              <span className="sidebar-meta" style={{ marginRight: 5 }}>
                                {String(l.order).padStart(2, "0")}
                              </span>
                              {l.title}
                            </span>
                            {done && <span className="check-dot">✓</span>}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              );
            })}
          </div>

          <div className="sidebar-section">
            <h2 className="sidebar-heading">Paper Reading Room</h2>
            <ul className="sidebar-list">
              {PAPERS.map((p) => {
                const read = progress.readPapers.includes(p.id);
                const isActive = section === "papers" && p.id === activePaper.id;
                return (
                  <li key={p.id}>
                    <button
                      type="button"
                      className={`sidebar-item ${isActive ? "active" : ""}`}
                      onClick={() => openPaper(p.id)}
                    >
                      <span>{p.shortTitle}</span>
                      <span className="sidebar-meta tnum">
                        {read ? <span className="check-dot">✓ </span> : null}
                        {p.year}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>

          <div className="sidebar-section">
            <h2 className="sidebar-heading">RTX 5090 Labs</h2>
            <ul className="sidebar-list">
              {EXPERIMENTS.map((ex) => {
                const isActive = section === "experiments" && ex.id === experimentId;
                return (
                  <li key={ex.id}>
                    <button
                      type="button"
                      className={`sidebar-item ${isActive ? "active" : ""}`}
                      onClick={() => openExperiment(ex.id)}
                    >
                      <span>{ex.title.split(":")[0]}</span>
                      <span className="sidebar-meta">{ex.codeName.replace("EXP ", "#")}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        </aside>

        <main className="main-plane">
          <div className="content-wrap">
            {section === "overview" && (
              <OverviewView
                progress={progress}
                onSelectLesson={openLesson}
                onSelectPaper={openPaper}
                onSelectEraSimulators={() => setSection("simulators")}
                onSelectExperiments={() => setSection("experiments")}
              />
            )}

            {section === "tracks" && (
              <TrackView
                key={activeLesson.id}
                lesson={activeLesson}
                progress={progress}
                onToggleComplete={toggleLessonComplete}
                onPassQuiz={recordQuizPass}
                onSelectLesson={openLesson}
                onOpenPaper={openPaper}
                onOpenExperiment={openExperiment}
              />
            )}

            {section === "papers" && (
              <PaperReaderView
                key={activePaper.id}
                paper={activePaper}
                progress={progress}
                onToggleRead={togglePaperRead}
                onPassQuiz={recordQuizPass}
                onUpdateNote={updatePaperNote}
              />
            )}

            {section === "simulators" && <SimulatorsView />}

            {section === "experiments" && (
              <ExperimentsView
                key={experimentId}
                selectedExperimentId={experimentId}
                onSelectExperiment={setExperimentId}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
