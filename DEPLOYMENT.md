# MediGuard AI — Production Deployment Guide

This guide describes how to deploy MediGuard AI to production, with a focus on deploying to **Streamlit Community Cloud** using the cloud-hosted **Google Gemini API** to eliminate local Ollama dependencies.

---

## 📋 Prerequisites

1. **GitHub Account**: Your application codebase must be pushed to a GitHub repository.
2. **Gemini API Key**: You need a valid API key from Google AI Studio. Get one here: [Google AI Studio](https://aistudio.google.com/).
3. **Database Files**: Ensure that `data/sqlite/mediguard.db` and the pre-indexed Qdrant vector store in `data/qdrant` are committed/present in your deployment repository.

---

## 🚀 Step 1: Prepare Your Codebase

Ensure the following configuration files are present in the root directory:

1. **`requirements.txt`**: Contains all necessary dependencies.
2. **`.streamlit/secrets.toml.template`**: Serves as the template for environment variables and secrets.

---

## ☁️ Step 2: Deploy to Streamlit Community Cloud

1. Go to [Streamlit Share](https://share.streamlit.io/) and log in with your GitHub account.
2. Click **New app** in the top right corner.
3. Select your repository, branch (e.g., `main`), and the main file path:
   * **Main file path**: `streamlit_app.py`
4. Click **Advanced settings...** before deploying.
5. In the **Secrets** text area, paste the following configuration (replacing it with your actual Gemini API key):

```toml
LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "AIzaSy..."
GEMINI_MODEL = "gemini-1.5-flash"
```

6. Click **Save** and then click **Deploy!**.

---

## ⚙️ Configuration Variables

The application reads configuration values from both environment variables and Streamlit Community Cloud secrets transparently.

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | Select LLM service (`gemini` or `ollama`) | `ollama` |
| `GEMINI_API_KEY` | Google Gemini API Key (Required for Gemini mode) | N/A |
| `GEMINI_MODEL` | Gemini Model to target | `gemini-1.5-flash` |
| `GEMINI_TEMPERATURE` | Generation temperature (0.0 = deterministic) | `0.1` |
| `GEMINI_MAX_TOKENS` | Maximum output response tokens | `2048` |

---

## 🔄 Running Locally in Gemini Mode

To test Gemini mode locally without Ollama:

1. Create a `.env` file in the `MediGuard-AI` directory (or edit your existing one).
2. Set the variables:
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_actual_gemini_key_here
   GEMINI_MODEL=gemini-1.5-flash
   ```
3. Run the application:
   ```bash
   streamlit run streamlit_app.py
   ```

---

## 🛠️ Verification & Diagnostics

To verify the pipeline health in Gemini mode locally:

```bash
# Set environment variables (PowerShell example)
$env:LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="your-key-here"

# Run the automated pipeline test suite
python C:\Users\avina\.gemini\antigravity\brain\1349cb94-cfb1-4d4b-9441-99881aee0f1f\scratch\test_pipeline.py
```
