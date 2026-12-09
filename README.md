# DermAI — An Adaptive Explainable Multimodal AI Framework for Personalized and Safety-Aware Skincare Recommendation

> **Medical Disclaimer:** This software is for **educational and informational purposes only** and does **not** constitute medical advice or dermatological diagnosis. Always patch-test new products and consult a board-certified dermatologist for persistent or severe skin conditions.

> **Synthetic Placeholder Data Warning:** When no real facial skin dataset or Kaggle Sephora CSV is supplied, this repository generates a clearly-labelled **synthetic placeholder image dataset** (`backend/data/skin_dataset/`) and a **200-product sample catalog** (`backend/data/products_sample.csv`, `backend/data/reviews_sample.csv`) so the end-to-end training, evaluation, and UI pipeline can be verified. Replace both with curated real datasets before any production or clinical use.

---

## Academic Context
- **Program:** B.Tech CSE-AIML (Batch 04, Section B6), Mohan Babu University
- **Section Incharge:** Dr. C. Sudharshana Reddy | **Supervisor:** Ms. K. Harika
- **Authors:** Yalluru Manvitha Reddy (`23102A010459`), Marakalakuppam Charan Teja (`23102A010466`), Yendluru Vamsi Krishna (`23102A010402`), Panga Charan Teja (`23102A010420`)

---

## Implemented Modules
1. **Skin Analysis (Multi-Backbone CNN + MediaPipe):**
   - MediaPipe FaceMesh detection, eye-angle alignment, and anatomical region crops (`forehead`, `cheeks`, `chin`, `under_eye`) with OpenCV/full-face fallback (`backend/app/ml/preprocessing.py`).
   - Configurable backbones (`efficientnet_b0`, `efficientnet_b2`, `convnext_tiny`, `swin_t`) via `backend/configs/cnn_config.yaml`.
   - Two-stage fine-tuning (frozen head -> full unfreeze at 10x lower LR), `AdamW` + cosine schedule, label smoothing, MixUp/CutMix, multi-label Focal Loss, early stopping, mixed precision, post-hoc temperature scaling (ECE), validation per-class threshold tuning, TTA, and top-K ensemble.
   - Leakage-free `source_id` 70/15/15 splits + 5-fold `StratifiedGroupKFold` CV (`mean ± std`).
2. **Explainable AI (`pytorch-grad-cam`):** Base64 Grad-CAM heatmap overlay + spatial region scores + plain-language explanation.
3. **Environmental Context Engine:** Live Open-Meteo geocoding & forecast API (temperature, humidity, UV index; zero API key) + JSON climate rules (`backend/data/context_rules.json`).
4. **Hybrid Recommendation Engine:** BM25 + dense semantic embeddings (`all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`) + Item-Based CF + ALS Matrix Factorization + grid-searched weights + cold-start fallback. Evaluated with Leave-One-Out and Time-Based splits (`Precision@K`, `Recall@K`, `NDCG@K`, `MAP@K`, `Coverage`).
5. **Review Sentiment Scoring:** Fine-tuned DistilBERT 3-class sentiment model (`negative`, `neutral`, `positive`) quantized for lightweight CPU inference.
6. **Safety-Aware Ingredient Guard:** Allergen exclusion + pairwise conflict rules (`backend/data/ingredient_rules.json`) with `info`/`warning`/`avoid` severities and alternating-night/AM-PM resolutions.
7. **Explainable Recommendations:** Every product includes `why_recommended` and `why_safe` metadata.
8. **Adaptive AM/PM Routine Generator:** Step-ordered AM/PM routines + conflict-free 7-day weekly schedule + lifestyle adjustments (sleep, hydration, stress, screen time, diet, smoking).
9. **Longitudinal Tracking:** SQLAlchemy ORM (SQLite locally, Supabase Postgres via `DATABASE_URL`), JWT auth, opt-in image storage consent, concern trends, adherence check-ins, and adaptive suggestions.
10. **Frontend & Notebooks:** Responsive React + Vite + Tailwind web app (`8` routes) and `4` Jupyter notebooks (`notebooks/01_eda.ipynb` – `04_evaluation.ipynb`).

---

## Repository Layout
```text
/backend
  ├── app/ (main.py, config.py, database.py, db_models.py, schemas.py, routers/, services/, ml/)
  ├── configs/cnn_config.yaml
  ├── data/ (context_rules.json, ingredient_rules.json, products_sample.csv, reviews_sample.csv)
  ├── models/ (compressed checkpoints <100MB & metadata)
  ├── tests/ (pytest unit & API suite)
  ├── Dockerfile
  └── requirements.txt
/frontend (React + Vite + Tailwind CSS + vercel.json)
/notebooks (01_eda.ipynb .. 04_evaluation.ipynb)
/docs (architecture.md, report_notes.md, experiments.md, metrics.json)
```

---

## Local Setup & Running

### 1. Backend
```bash
cd backend
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`

### 2. Training & Evaluation Scripts (Reproducible Metrics)
```bash
cd backend
# Train & compare all 4 CNN backbones + 5-fold Group CV -> writes docs/metrics.json
python -m app.ml.train_cnn

# Fine-tune 3-class DistilBERT sentiment classifier -> updates docs/metrics.json
python -m app.ml.train_sentiment

# Evaluate recommender (MiniLM vs BGE-small, BM25, Item-CF, ALS, Hybrid, LOO & Time splits)
python -m app.ml.train_recommender
```

#### Switching to Real Datasets
- **Skin Images:** Place class-named subfolders (`acne/`, `pigmentation/`, `dryness/`, `oiliness/`, `wrinkles/`, `normal/`) under `backend/data/skin_dataset/` (or provide `manifest.csv` with `image_path`, `source_id`, `skin_type`, and binary concern columns), then re-run `python -m app.ml.train_cnn`.
- **Sephora Catalog:** Place Kaggle `product_info.csv` and `reviews_*.csv` inside `backend/data/`, then re-run `train_sentiment` and `train_recommender`.

### 3. Frontend
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`.

### 4. Run Tests
```bash
cd backend
pytest -v
```

---

## Deployment

### Backend -> Hugging Face Spaces (Docker)
1. Create a new **Space** on Hugging Face selecting **Docker** as the Space SDK.
2. Push the `backend/` contents (ensuring `Dockerfile`, `app/`, `configs/`, `data/`, `models/`, `requirements.txt` are at the Space root).
3. In Space **Settings -> Variables & Secrets**, configure:
   - `SECRET_KEY`: strong random 32+ char JWT secret
   - `DATABASE_URL`: Supabase Postgres connection string (`postgresql://postgres:...@db.<ref>.supabase.co:5432/postgres`)
   - `CORS_ORIGINS`: your Vercel frontend URL (`https://your-app.vercel.app`)
   - `APP_ENV`: `production`
4. Hugging Face Spaces routes traffic to port `7860`, which `backend/Dockerfile` exposes automatically.

### Frontend -> Vercel
1. Import the repository on Vercel and set **Root Directory** to `frontend`.
2. Framework Preset: **Vite** (`npm run build`, output `dist`).
3. Add Environment Variable:
   - `VITE_API_BASE_URL`: `https://<your-hf-username>-<your-space-name>.hf.space`
4. `frontend/vercel.json` handles SPA client-side route rewrites automatically.
