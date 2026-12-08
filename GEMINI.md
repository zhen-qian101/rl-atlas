# GEMINI.md — rl-atlas

Shared repository architecture, design system rules, RTX 5090 experiment conventions, and required verification checks live in **[AGENTS.md](./AGENTS.md)**. Read it before making changes.

## Default Cloud & Account Configuration

- **GitHub default account:** `zhen-qian101` (account email `qianzhen0203@gmail.com`; git commit email `90771509+zhen-qian101@users.noreply.github.com` to satisfy GitHub's GH007 private-email push guard)
- **Repository:** `https://github.com/zhen-qian101/rl-atlas`
- **Google Drive vault:** `RL/` folder (`1DqJBfDQIdapswu_mzL-FN_TrEB4LOraa`, owner `qianzhen0203@gmail.com`)
  - **GitHub owns** source code (`web/`, `experiments/`, `research/`, `notebooks/`, `tests/`, CI/CD workflows).
  - **Google Drive `RL/` owns** synced research dossiers, paper reading digests, Colab-ready `.ipynb` lab notebooks, and optional user-uploaded PDFs / RTX 5090 checkpoints that must never bloat GitHub.
- **Cloud environment bootstrap:** `/home/antigravity/env-setup.sh` configures git author identity (`zhen <90771509+zhen-qian101@users.noreply.github.com>`), `.gitmessage`, and the project skill across fresh cloud VM sessions.

## GitHub Contributor & Commit Conventions

- Verify `gh auth status` is active on `zhen-qian101` and `git config user.email` is `90771509+zhen-qian101@users.noreply.github.com` (matching GitHub email privacy settings for `qianzhen0203@gmail.com`) before committing or pushing.
- Use scoped commit prefixes: `config:`, `research:`, `web:`, `experiments:`, `notebooks:`, `ci:`, `docs:`.
- Append the Gemini co-author trailer to commits you author or assist with (pre-populated in `.gitmessage`):
  ```text
  Co-Authored-By: Gemini <176961590+gemini-code-assist[bot]@users.noreply.github.com>
  ```
- **Cloudflare live deploy guard:** Pushing changes under `web/**` to `main` triggers `.github/workflows/deploy-web.yml` to publish to Cloudflare Workers Static Assets (when `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` repository secrets are set). For routine feature work after initial bootstrap, prefer feature branches + PRs unless explicitly asked to push to `main`.

## Web App & Experiment Rules

- **Minimalist Swiss-editorial aesthetic:** Preserve warm alabaster paper (light) and obsidian carbon (dark) tokens in `web/src/index.css`, hairline `1px` rules, `.tnum` tabular figures, WCAG AA contrast, and zero decorative clutter.
- **Authentic citations only:** Every paper summary, extracted section, equation, and benchmark table in `research/` and `web/src/data/papers.ts` must trace to verified arXiv / Nature / Science / NeurIPS / official technical report figures — never fabricate metrics.
- **Dual-mode Python labs:** Every script in `experiments/` must support both `--smoke` (CPU-fast, <10s, verified in `pytest`) and full GPU training tuned for desktop **NVIDIA RTX 5090 (Blackwell `sm_120`, 32 GB GDDR7, CUDA 12.8+, PyTorch 2.7+, `bf16`)**, emitting standardized JSON telemetry readable by the web app.
