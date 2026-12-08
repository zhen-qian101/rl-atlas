export interface ProgressState {
  completedLessons: string[];
  readPapers: string[];
  passedQuizzes: string[];
  paperNotes: Record<string, string>;
}

const STORAGE_KEY = "rl-atlas-progress-v1";

const DEFAULT_STATE: ProgressState = {
  completedLessons: [],
  readPapers: [],
  passedQuizzes: [],
  paperNotes: {},
};

export function loadProgress(): ProgressState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_STATE };
    const parsed = JSON.parse(raw) as Partial<ProgressState>;
    return {
      completedLessons: Array.isArray(parsed.completedLessons) ? parsed.completedLessons : [],
      readPapers: Array.isArray(parsed.readPapers) ? parsed.readPapers : [],
      passedQuizzes: Array.isArray(parsed.passedQuizzes) ? parsed.passedQuizzes : [],
      paperNotes:
        parsed.paperNotes && typeof parsed.paperNotes === "object" ? parsed.paperNotes : {},
    };
  } catch {
    return { ...DEFAULT_STATE };
  }
}

export function saveProgress(state: ProgressState): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota errors in restricted browsing modes
  }
}
