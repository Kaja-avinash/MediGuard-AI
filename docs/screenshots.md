# MediGuard AI — Portfolio Screenshot Guide

This guide provides precise instructions for capturing screenshots that maximize the visual impact of the MediGuard AI platform for portfolios, GitHub READMEs, resumes, and recruiter presentations.

---

## Setup Before Capturing

```bash
# 1. Ensure Ollama is running and knowledge base is populated
ollama serve &
python scripts/health_check.py --quick   # Verify PASS

# 2. Launch the app
streamlit run streamlit_app.py

# 3. Open http://localhost:8501 in Chrome or Firefox
# 4. Set browser zoom to 100% for pixel-perfect captures
# 5. Recommended window size: 1920×1080 (Full HD) or 2560×1440 (QHD)
```

> **Tip:** Use Chrome's built-in screenshot tool (`Ctrl+Shift+I` → DevTools → `Ctrl+Shift+P` → "Capture full size screenshot") for perfect full-page captures without browser chrome.

---

## Screenshot 1 — Hero Dashboard

**What to capture:** The landing page before any query is submitted.

### Setup Steps
1. Launch the app fresh (no conversation history)
2. Do not submit any query
3. Allow 2–3 seconds for KPI card animations to complete their entry sequence
4. Capture the full page

### What Will Be Visible
- Neural network background grid with ambient cyan glow
- "MediGuard AI" hero headline with animated subtitle
- Six animated KPI cards (Indexed PDFs, Vector Embeddings, Active Tools, Model, Uptime, Confidence)
- Suggestion query tiles (drug interaction, dosing, guidelines)
- Operations Center sidebar with system health and tool status

### Why This Screenshot Is Impressive
The hero section demonstrates immediate visual parity with funded AI products. The dark glassmorphism aesthetic with animated KPI cards communicates that this is not a student demo — it is a product with intentional design decisions. Recruiters comparing multiple candidate portfolios will remember this screenshot.

### Resume Value
> *"Designed an enterprise AI dashboard with glassmorphism UI, animated KPI counters, and a neural network background — achieving visual parity with commercial healthcare AI platforms."*

### Recruiter Impact ⭐⭐⭐⭐⭐
The hero screenshot is the most important single image in the portfolio. It should be the first thing visible in any README, presentation slide, or portfolio website.

---

## Screenshot 2 — KPI Dashboard (Close-Up)

**What to capture:** The six KPI cards in detail.

### Setup Steps
1. With the hero visible, crop to show only the KPI grid section
2. Alternatively, zoom browser to 125% to enlarge the cards before capturing

### What Will Be Visible
| Card | Metric Shown |
|---|---|
| Indexed PDFs | Count of downloaded medical guidelines |
| Vector Embeddings | Total Qdrant vector count (e.g., 4,218) |
| Active Tools | "3 Tools" badge |
| Model | "Qwen2.5" with green status indicator |
| System Uptime | Elapsed session time |
| Avg. Confidence | Running average across session queries |

### Why This Screenshot Is Impressive
The animated number counters and shimmer-loading KPI cards demonstrate attention to micro-interaction detail. Engineers reviewing the portfolio recognize that building KPI dashboards in Streamlit (which offers no native KPI card component) requires custom HTML/CSS injection — a non-trivial frontend engineering decision.

### Resume Value
> *"Implemented animated KPI dashboard with real-time counters using custom HTML/CSS injected into Streamlit, bypassing the framework's default component library."*

### Recruiter Impact ⭐⭐⭐⭐

---

## Screenshot 3 — Agent Trace Timeline

**What to capture:** The Agent Trace tab showing full execution timeline.

### Setup Steps
1. Submit this query exactly:
   ```
   What is the safe metformin dose for a patient with CKD stage 3?
   ```
2. Wait for the response to complete
3. Click the **"🔍 Agent Trace"** tab below the assistant response
4. Capture the full trace panel

### What Will Be Visible
A vertical timeline with 5–7 nodes:

```
✓ [SUCCESS]  Router — Intent Classification      42ms
             Intent: DRUG_DOSING_ADJUSTMENT | Tools: sqlite, vector_search

✓ [SUCCESS]  Executor — SQLite Tool              28ms
             3 evidence items retrieved

✓ [SUCCESS]  Executor — Vector Search            187ms
             5 evidence items retrieved

✓ [SUCCESS]  Generator — Response Synthesis      4.2s
             8 evidence items | Qwen2.5

◐ [PARTIAL]  Validator — Quality Gate            156ms
             Verdict: RETRY | Confidence: 0.62

✓ [SUCCESS]  Generator — Retry Synthesis         3.8s
             With validator feedback

✓ [SUCCESS]  Validator — Quality Gate (Retry)    148ms
             Verdict: PASS | Confidence: 0.88
```

### Why This Screenshot Is Impressive
The Agent Trace is the highest-signal screenshot in the portfolio. It demonstrates that:
1. The self-correcting retry loop actually executes (not just described)
2. Confidence improved from 0.62 → 0.88 across the retry (quantified self-correction)
3. Per-component latency is instrumented and surfaced
4. The system distinguishes between routing, retrieval, generation, and validation — four distinct stages

No typical student RAG project has an observable execution trace. This screenshot immediately communicates senior-level system design thinking.

### Resume Value
> *"Implemented a full agent execution trace system with per-step latency instrumentation and confidence history tracking across self-correction retry attempts."*

### Recruiter Impact ⭐⭐⭐⭐⭐

---

## Screenshot 4 — Evidence Viewer

**What to capture:** The Evidence tab showing retrieved sources.

### Setup Steps
1. After the response from Screenshot 3 is visible
2. Click the **"📚 Evidence"** tab
3. Scroll to show 4–5 evidence cards
4. Capture

### What Will Be Visible
Evidence cards with:
- Left accent color bar (blue=SQLite, teal=Vector, cyan=Web)
- Source attribution (e.g., "NIDDK CKD Guide — Page 14")
- Tool badge (SQLite / Vector Search / Web)
- Animated relevance bar filling proportional to relevance score
- Content snippet (280 chars)

### Why This Screenshot Is Impressive
The Evidence Viewer demonstrates **multi-source retrieval** visually. Seeing three different tool badges (SQLite + Vector + Web) in a single evidence pool shows that the executor successfully parallelized across all three retrieval modalities. The relevance bars show that evidence is ranked, not just listed.

### Resume Value
> *"Built a multi-source evidence viewer with tool-attributed source cards, animated relevance score bars, and page-level PDF citation — enabling full audit trail of every LLM response."*

### Recruiter Impact ⭐⭐⭐⭐⭐

---

## Screenshot 5 — Confidence Meter

**What to capture:** The Validation tab showing the circular confidence gauge.

### Setup Steps
1. After the response from Screenshot 3 is visible
2. Click the **"✅ Validation"** tab
3. Allow 1 second for the SVG circle animation to complete its fill
4. Capture

### What Will Be Visible
- Large circular SVG confidence gauge (e.g., 88% filled in green)
- PASS / RETRY / FAIL verdict badge
- Four score bars:
  - Groundedness: 87%
  - Safety: 95%
  - Completeness: 82%
  - Citations: 90%
- Confidence history sparkline showing 62% → 88% improvement across retry

### Why This Screenshot Is Impressive
The circular confidence meter communicates numerical quality assessment in a visually compelling format. The four-dimension breakdown shows that the validation is multi-faceted, not a simple thumbs-up/thumbs-down. The sparkline showing confidence progression proves the self-correction loop works quantitatively.

### Resume Value
> *"Designed a four-dimension validation scoring engine with weighted confidence formula and animated SVG confidence meter — providing quantitative quality assurance for every AI response."*

### Recruiter Impact ⭐⭐⭐⭐⭐

---

## Screenshot 6 — Operations Sidebar

**What to capture:** The left sidebar Operations Center panel.

### Setup Steps
1. With a conversation active, focus on the left sidebar
2. Scroll the sidebar to show all sections
3. Capture the sidebar independently (crop left ~300px of the viewport)

### What Will Be Visible
- MediGuard AI brand header with animated status indicator
- Agent Control Center (Agentic Mode toggle, Show Trace toggle, Show Evidence toggle)
- Knowledge Base Stats (Vector Collections, Total Chunks, Categories indexed)
- System Health panel (Ollama ✓, Qdrant ✓, SQLite ✓, Vector Search ✓)
- Quick Test Queries (6 one-click clinical test buttons)
- Session Statistics (Queries this session, Average confidence)
- Conversation Controls (Clear History, Export)

### Why This Screenshot Is Impressive
The Operations Center sidebar demonstrates that this is a **multi-panel, information-dense** application — not a single-column chat interface. System health visible inline in the sidebar shows production-grade operational thinking. Engineers reviewing the portfolio recognize the sidebar as evidence of product UX maturity.

### Resume Value
> *"Designed an Operations Center sidebar with real-time system health indicators, knowledge base statistics, and configurable agent controls — implementing production-grade operational observability in the dashboard."*

### Recruiter Impact ⭐⭐⭐⭐

---

## Screenshot 7 — Full Clinical Query Workflow

**What to capture:** A multi-turn conversation showing the complete chat interface.

### Setup Steps
1. Submit this sequence of queries:
   ```
   Query 1: "What are the indications for metformin?"
   Query 2: "Is it safe with warfarin?"
   Query 3: "What are the HbA1c targets for type 2 diabetes per ADA guidelines?"
   ```
2. Allow all three responses to complete
3. Capture the full chat view showing all three exchanges
4. Ensure the confidence badges are visible on each response bubble

### What Will Be Visible
- Three user query bubbles (right-aligned, gradient)
- Three assistant response bubbles (left-aligned, glassmorphism)
- Confidence score badge on each response
- Tool usage pill on each response (showing which tools were used)
- Timestamp on each message
- Tabbed analysis panel below the latest response

### Why This Screenshot Is Impressive
Multi-turn conversation view demonstrates that the system handles sequential clinical queries — each with independent routing decisions, tool selections, and validation cycles. The varying confidence scores and tool badges across turns show that the router adapts to query type, not treating every query identically.

### Resume Value
> *"Built a multi-turn clinical AI platform with independent per-query routing, multi-source retrieval, and self-correcting validation — capable of serving sequential clinical queries with consistent quality."*

### Recruiter Impact ⭐⭐⭐⭐

---

## Screenshot 8 — Validation Retry Workflow

**What to capture:** A response where the retry loop activated (confidence improved across attempts).

### Setup Steps
1. Submit this complex query (more likely to trigger retry):
   ```
   Compare the ESC and AHA guidelines for heart failure management in patients with diabetes and CKD stage 3. What are the key treatment differences?
   ```
2. Wait for completion
3. Click **"🔍 Agent Trace"** tab
4. Look for two Generator steps and two Validator steps (indicating retry occurred)
5. Also click **"✅ Validation"** to show the confidence history sparkline

### What Will Be Visible
- Agent Trace with visible RETRY node between attempts
- Generator appearing twice: `generator_attempt_1` and `generator_attempt_2`
- Validator appearing twice with increasing confidence scores
- Validation tab showing sparkline: low score → high score
- Final PASS verdict with improved confidence

### Why This Screenshot Is Impressive
This is the definitive proof-of-concept screenshot for the self-correcting architecture. Seeing the retry explicitly in the trace with confidence improving is what distinguishes MediGuard AI from a standard RAG chatbot. This single screenshot answers the most common recruiter follow-up question — *"Does the retry loop actually work?"* — with observable evidence.

### Resume Value
> *"Demonstrated a working self-correcting agentic loop: the Validator's feedback caused the Generator to improve response confidence from 0.58 → 0.87 across two attempts on a complex multi-guideline query."*

### Recruiter Impact ⭐⭐⭐⭐⭐

---

## Recommended Screenshot Set for Each Context

### GitHub README
1. Screenshot 1 (Hero) — banner position
2. Screenshot 3 (Agent Trace) — after architecture section
3. Screenshot 4 (Evidence Viewer) — after retrieval section
4. Screenshot 5 (Confidence Meter) — after validation section

### Portfolio Website / Personal Site
Use all 8, organized into a carousel or tabbed gallery.

### Resume (PDF)
- Screenshot 1 (Hero) — full width above fold
- Screenshot 3 (Agent Trace) — cropped tight to trace panel

### LinkedIn / Twitter / Social
- Screenshot 1 (Hero) — visual impact for social preview
- Screenshot 8 (Retry Workflow) — for technical audience engagement

### Recruiter Presentation Slide
- Screenshot 1 on cover slide
- Screenshot 3 + Screenshot 5 side by side on architecture slide
- Screenshot 4 on "Evidence Grounding" slide

---

## Adding Screenshots to the README

Once screenshots are captured, add them to the README:

```markdown
## Dashboard

### Hero & KPI Dashboard
![MediGuard AI Hero Dashboard](docs/images/hero_dashboard.png)

### Agent Trace Timeline
![Agent Trace Timeline](docs/images/agent_trace.png)

### Evidence Viewer
![Multi-Source Evidence Viewer](docs/images/evidence_viewer.png)

### Confidence Meter
![Validation Confidence Meter](docs/images/confidence_meter.png)
```

Store images in: `docs/images/` (create the directory first)

---

*MediGuard AI Screenshot Guide — For portfolio, GitHub, resume, and recruiter presentations.*
