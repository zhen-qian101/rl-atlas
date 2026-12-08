/**
 * On-demand Pyodide WebAssembly Python runtime inside a dedicated Blob Web Worker.
 * Allows running real Python + NumPy experiments inside the Cloudflare static site
 * with zero backend servers. Falls back cleanly with an explanatory error if offline
 * or if the CDN cannot be reached.
 */

export interface PyRunResult {
  stdout: string;
  stderr: string;
  durationMs: number;
  engine: "pyodide-wasm";
}

const WORKER_SCRIPT = `
let pyodideReady = null;

async function ensurePyodide() {
  if (!pyodideReady) {
    importScripts("https://cdn.jsdelivr.net/pyodide/v0.27.5/full/pyodide.js");
    pyodideReady = loadPyodide({
      indexURL: "https://cdn.jsdelivr.net/pyodide/v0.27.5/full/"
    }).then(async (py) => {
      await py.loadPackage("numpy");
      return py;
    });
  }
  return pyodideReady;
}

self.onmessage = async (event) => {
  const { id, code } = event.data;
  const started = performance.now();
  try {
    self.postMessage({ id, type: "status", message: "Loading Pyodide WebAssembly + NumPy..." });
    const py = await ensurePyodide();
    let stdout = "";
    let stderr = "";
    py.setStdout({ batched: (msg) => { stdout += msg + "\\n"; } });
    py.setStderr({ batched: (msg) => { stderr += msg + "\\n"; } });
    await py.runPythonAsync(code);
    self.postMessage({
      id,
      type: "result",
      stdout,
      stderr,
      durationMs: Math.round(performance.now() - started),
    });
  } catch (err) {
    self.postMessage({
      id,
      type: "error",
      error: err instanceof Error ? err.message : String(err),
      durationMs: Math.round(performance.now() - started),
    });
  }
};
`;

let workerInstance: Worker | null = null;
let callCounter = 0;

export function runPythonInBrowser(
  code: string,
  onStatus?: (msg: string) => void
): Promise<PyRunResult> {
  return new Promise((resolve, reject) => {
    try {
      if (!workerInstance) {
        const blob = new Blob([WORKER_SCRIPT], { type: "application/javascript" });
        workerInstance = new Worker(URL.createObjectURL(blob));
      }
      const id = ++callCounter;
      const handleMessage = (event: MessageEvent) => {
        const data = event.data;
        if (!data || data.id !== id) return;
        if (data.type === "status") {
          onStatus?.(data.message);
          return;
        }
        workerInstance?.removeEventListener("message", handleMessage);
        if (data.type === "result") {
          resolve({
            stdout: data.stdout || "(no stdout)",
            stderr: data.stderr || "",
            durationMs: data.durationMs,
            engine: "pyodide-wasm",
          });
        } else {
          reject(new Error(data.error || "Python execution failed"));
        }
      };
      workerInstance.addEventListener("message", handleMessage);
      workerInstance.postMessage({ id, code });
    } catch (err) {
      reject(err instanceof Error ? err : new Error(String(err)));
    }
  });
}
