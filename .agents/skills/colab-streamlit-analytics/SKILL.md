---
name: colab-streamlit-analytics
description: >-
  End-to-end workflow for building and deploying a Data Analytics & Machine
  Learning web app from Google Colab to GitHub and Streamlit Community Cloud.
  Use when the user wants to analyze a dataset (e.g., from Kaggle) in Colab,
  train a predictive model, build an interactive 4-tab Streamlit dashboard with
  Dark/Light mode, Plus Jakarta Sans + Helvetica typography, modern Material/SVG
  icons, publication-grade Plotly charts, and auto-deploy via GitHub.
---

# Colab -> GitHub -> Streamlit Analytics Workflow

Follow this standardized workflow so every Data Analytics & ML project produces
a consistent, beginner-replicable, publication-grade Streamlit application.

## 1. Repository & GitHub Setup (Colab)
- Store GitHub PAT in Colab Secrets as `GITHUB_TOKEN`.
- Clone public repos without embedding the token in the URL (`https://github.com/<user>/<repo>.git`) and enter with `%cd <repo>` (never `!cd`).
- Always include `.gitignore` (`__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`).
- **Never store the token in `.git/config` or remote URLs.** Keep `origin` clean (`https://github.com/<user>/<repo>.git`) and authenticate `git push` transiently using `git -c http.extraheader="AUTHORIZATION: basic <base64(x-access-token:TOKEN)>" push -u origin main` via Python `subprocess` so the token cannot leak into `.git/config` or error logs.
- If `git push` returns `403 Permission denied`, check that Fine-grained PAT has
  **Repository access** set to the target repo (not read-only public repos) and
  **Contents: Read and write** (or use a Classic PAT with `repo` scope).

## 2. Data Acquisition & EDA
- Prefer `kagglehub.dataset_download("<owner>/<dataset>")` for public Kaggle
  datasets and copy the CSV to `data/`.
- Run structured EDA in Colab: check shape, missing values, duplicates, date
  parsing, key business KPIs, category/segment breakdowns, and 4 interactive
  Plotly EDA charts.

## 3. Predictive Modeling & Safe Deployment
- Check for target scale/outlier distortion (e.g., model ratios/margins like
  `Profit / Sales` and reconstruct `Sales * predicted_margin` when appropriate).
- Evaluate with domain-relevant metrics (R², MAE, RMSE, directional accuracy)
  and visualize Feature Importance.
- Save models with `joblib.dump(model, "models/<name>.joblib", compress=3)` and
  bound tree depth/estimators so files stay well under GitHub's 100 MB limit.
- In `app.py`, wrap `joblib.load(...)` inside `@st.cache_resource` with an
  automatic lightweight retrain fallback in case Streamlit Cloud has a different
  `scikit-learn` version.

## 4. Streamlit App Architecture (4-Tab Storytelling)
Structure `app.py` into 4 progressive, beginner-friendly tabs:
1. **Ringkasan & EDA:** Dataset overview, data quality KPIs, Key Insights card,
   clean HTML summary tables, and collapsible `st.expander` with EDA code.
2. **Dashboard Analitik:** Sidebar filters, 4 KPI cards, 4 upgraded Plotly
   charts, and collapsible visualization code.
3. **Modeling & Simulator:** Modeling strategy, evaluation metrics, Feature
   Importance chart, collapsible training code, interactive prediction simulator,
   an aligned KPI-style status card (matching `st.metric` height, padding,
   border-radius, muted top label, bold status + inline SVG icon, and short hint),
   and sensitivity curve with break-even reference line.
4. **Data & Cara Replikasi:** Filtered data preview, CSV download button,
   a responsive **Tech Stack & Architecture** card grid, step-by-step beginner
   replication guide (with secure `http.extraheader` push snippet), and
   side-by-side link buttons to **Open in Colab** (if `.ipynb` is in the repo),
   the Replication PDF, and the GitHub repo.

## 5. Design System & Light-Mode Contrast Rules
- **Base Config (Mandatory):** Always create `.streamlit/config.toml` with
  `base = "light"` so Light Mode text never turns invisible when the user's
  browser/OS uses Dark Mode.
- **Dark / Light Mode Toggle:** Place a toggle in the sidebar that dynamically
  switches `:root` CSS variables, surfaces, borders, text, dropdowns/popovers,
  sliders, code blocks, custom HTML tables, AND all Plotly chart templates.
- **Typography:** Load Google Font `Plus Jakarta Sans` with fallback
  `'Helvetica Neue', Helvetica, Arial, sans-serif` across UI and Plotly charts
  (keep monospace for code blocks).
- **Modern Icons:** Use Google Material Symbols (`:material/...:`) for tabs,
  sidebar, buttons, and expanders, plus a minimalist inline SVG icon badge in
  the Hero Header (avoid legacy emojis).
- **Plotly Chart Standards:** Every chart must use a shared `style_fig()` helper
  with bold title + muted insight subtitle, direct formatted value labels,
  semantic colors (profit vs loss), shaded risk zones / annotations where
  helpful, and informative custom `hovertemplate`.
- **HTML Safety:** When rendering custom HTML tables/cards with untrusted or
  user-supplied text, escape values with `html.escape()`.

## 6. Optional Documentation PDF
- When requested, generate a beginner-friendly step-by-step replication PDF
  (without AI) using `reportlab`, saved at the repo root and pushed to GitHub,
  as a **single complete guide** (do not split into separate beginner/advanced
  PDFs) starting with **Stage 0** (plain-language overview, step-by-step account
  creation for Google Colab, GitHub, and Streamlit, plus a mini glossary).
- Include the **Open in Colab** quick-start option when the `.ipynb` file is
  present in the repo (after scanning it for leaked secrets).
- Place the credit `Julianda Rosyadi - Antigravity CLI on Colab` **once only**
  in the Page 1 intro/credit block — do not repeat it in page footers or the
  closing box.
- Ensure all git clone/push snippets in the PDF use the same secure
  `http.extraheader` pattern (no token in URLs or `.git/config`).
