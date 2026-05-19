 
# Movie Recommendation System

A content-based movie recommendation system that uses TF-IDF text embeddings and cosine similarity, enhanced with genre weighting and optional personalization. The project ships a Streamlit web app that loads precomputed model artifacts for fast recommendations.

---

## Highlights

- Content-based recommendations using TF-IDF + Cosine Similarity
- Hybrid scoring that blends genre similarity, text similarity, rating and popularity
- Optional personalization from locally-stored user ratings
- Precomputed model artifacts for instant startup
- Streamlit UI for interactive exploration and rating

---

## Repository Structure

- [analysis/lets_recommend.ipynb](analysis/lets_recommend.ipynb) — Notebook showing data exploration and model-building notes.
- [data/mymoviedb.csv](data/mymoviedb.csv) — Core dataset with movie metadata (title, overview, genre, ratings, language, etc.).
- [model/TF-IDF-Vectorizer.joblib](model/TF-IDF-Vectorizer.joblib) — Serialized TF-IDF vectorizer used to transform text.
- [model/Cosine-Similarity.joblib](model/Cosine-Similarity.joblib) — Precomputed cosine similarity matrix aligned to the first N rows of the dataset.
- [web-app/app.py](web-app/app.py) — Streamlit application. Loads models, serves recommendations, and allows rating.
- [requirements.txt](requirements.txt) — Python dependencies for running the app.
- [.gitignore](.gitignore) — Common ignores.
- [.gitattributes](.gitattributes) — Git attributes.

---

## Quick Start (Run locally)

1. Create a Python virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell
pip install -r requirements.txt
```

2. (Optional) Provide a TMDB API key to enable searching external movies:

- Create a `.env` file in `web-app/` or the repository root and add:

```
TMDB_API_KEY=your_api_key_here
```

3. Start the Streamlit app from the `web-app/` folder:

```powershell
cd web-app
streamlit run app.py
```

The app will load the precomputed model artifacts from `../model/` and the dataset from `../data/mymoviedb.csv`. It expects the serialized TF‑IDF and cosine similarity to be aligned to the first N rows of the CSV (the app truncates the dataset to the model size on load).

---

## How the System Works (implementation notes)

- The app loads `TF-IDF-Vectorizer.joblib` and `Cosine-Similarity.joblib` from the `model/` folder.
- It reads `data/mymoviedb.csv` and converts `Vote_Average` and `Popularity` to numeric types.
- The app truncates the dataset to `model_size = cosine_sim.shape[0]` to ensure vector/matrix shapes match the precomputed artifacts.
- Recommendations are computed by a hybrid function `get_recommendations_hybrid()` in [web-app/app.py](web-app/app.py) that combines:
    - Genre similarity (Jaccard)
    - Text similarity (cosine on TF-IDF)
    - Vote average and popularity (normalized)

- There's also support for:
    - Searching TMDB for new movies when `TMDB_API_KEY` is set
    - Getting recommendations from a freeform overview (`get_recommendations_from_overview`)
    - Personalization: user ratings are saved to `web-app/user_ratings.json` and used to rerank results when present

Refer to the code in [web-app/app.py](web-app/app.py) for details on weighting and personalization logic.

---

## Important Notes & Gotchas

- Model / dataset alignment: The precomputed similarity matrix must match the number and order of rows used from `mymoviedb.csv`. The app truncates the dataset to `model_size` to enforce this — do not deduplicate or reorder the dataset unless you regenerate the model artifacts.
- If you get a "model size mismatch" error in the UI, confirm that `Cosine-Similarity.joblib` was computed from exactly the first N rows of `mymoviedb.csv`.
- Poster images in the app come from `Poster_Url` values in the CSV; missing or invalid urls will show "No poster".
- Ratings saved in the app are local to the machine (JSON file) and are used only for reranking.

---

## Development & Extending

- To rebuild the TF-IDF vectorizer and similarity matrix, replicate the notebook workflow in [analysis/lets_recommend.ipynb](analysis/lets_recommend.ipynb).
- If you want to add collaborative filtering or use embeddings (BERT, Sentence Transformers), consider:
    - Replacing the TF-IDF transform with sentence embeddings
    - Recomputing similarity or adding a hybrid signal that blends collaborative and content-based scores

---

## Files to Inspect First

- Core app: [web-app/app.py](web-app/app.py)
- Dataset: [data/mymoviedb.csv](data/mymoviedb.csv)
- Model artifacts: [model/TF-IDF-Vectorizer.joblib](model/TF-IDF-Vectorizer.joblib), [model/Cosine-Similarity.joblib](model/Cosine-Similarity.joblib)

---

## Troubleshooting

- Missing dependencies: `pip install -r requirements.txt`
- Model load errors: confirm the `.joblib` files exist in `model/` and are readable
- TMDB search not working: ensure `TMDB_API_KEY` is set in the environment or `.env` file

---

## License & Contact

This repository does not include a license file. Add an appropriate license if you plan to publish or share this project publicly.

Questions? Open an issue or contact the repository owner.


**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run the app**
```bash
cd web-app
streamlit run app.py
```

Open `http://localhost:8501` in your browser — type a movie title and hit recommend.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.x |
| NLP / ML | scikit-learn (TF-IDF, Cosine Similarity) |
| Data handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model persistence | joblib |
| Web interface | Streamlit |

---

## Model Details

**TF-IDF (Term Frequency–Inverse Document Frequency)**  
Converts raw movie text into numerical vectors where each dimension represents a word's importance — high if the word is frequent in that movie's description but rare across the whole dataset.

**Cosine Similarity**  
Measures directional similarity between two vectors, making it robust to differences in description length. Two movies with similar vocabulary will have vectors pointing in similar directions regardless of how long their descriptions are.

Both the fitted vectorizer and the full similarity matrix are serialized and loaded at runtime — keeping inference fast and stateless.

---

## Sample Output

```
Input:  Inception
Output: Interstellar, The Matrix, Shutter Island, Tenet, Memento
```

---
