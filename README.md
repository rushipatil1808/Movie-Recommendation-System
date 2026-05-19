# 🎬 Movie Recommendation System

A content-based movie recommendation engine built with a **Hybrid Model** combining TF-IDF text similarity, genre matching, IMDB ratings, and popularity — wrapped in a clean Streamlit web app with **personalization** support.

---

## 📌 What It Does

Type in a movie you like. Get back a list of movies that feel like it — same genre DNA, same themes, same vibe. The system also learns from your ratings to personalize future recommendations.

- **Offline search** — finds movies directly from the local dataset
- **Online search** — if a movie isn't in the dataset, it fetches its description from TMDB and finds similar movies
- **Personalization** — rate movies (1–5 stars) and the system adjusts recommendations based on your taste

---

## ⚙️ How It Works

### Recommendation Pipeline

The hybrid model combines four signals:

| Signal | Default Weight | Description |
|---|---|---|
| Genre Similarity | 40% | Jaccard similarity between genre sets |
| Content (TF-IDF) | 40% | Cosine similarity on movie overviews |
| IMDB Rating | 15% | Normalized vote average |
| Popularity | 5% | Normalized popularity score |

All weights are adjustable in real-time from the sidebar.

### Personalization

When you rate movies (≥ 3.5 stars), the system builds a **preference vector** by averaging the TF-IDF vectors of your liked movies. Recommendations are then re-ranked by blending the hybrid score with your preference similarity.

### Online Fallback (TMDB)

If a movie isn't found in the local dataset, the app queries the **TMDB API** to fetch its overview and finds similar movies from the local database using TF-IDF similarity.

---

## 🗂️ Project Structure

```
netflix-recommendation-system/
├── analysis/
│   └── lets_recommend.ipynb     # EDA, feature engineering, model building & saving
├── data/
│   └── mymoviedb.csv            # Movie dataset (~9,827 movies)
├── model/
│   ├── TF-IDF-Vectorizer.joblib # Serialized TF-IDF vectorizer
│   └── Cosine-Similarity.joblib # Precomputed cosine similarity matrix
├── web-app/
│   ├── app.py                   # Streamlit frontend
│   └── .env                     # API keys (not committed to git)
├── requirements.txt
├── cspell.json
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/netflix-recommendation-system.git
cd netflix-recommendation-system
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> If `pip` is not recognized, use `python -m pip install -r requirements.txt`

### 3. Generate model files

Open `analysis/lets_recommend.ipynb` in VS Code, select a Python kernel, and **Run All cells**.

This will create:
- `model/TF-IDF-Vectorizer.joblib`
- `model/Cosine-Similarity.joblib`

### 4. (Optional) Enable online search via TMDB

Create a `.env` file inside the `web-app/` folder:

```
TMDB_API_KEY=your_api_key_here
```

Get a free API key at [https://www.themoviedb.org/settings/api](https://www.themoviedb.org/settings/api)

### 5. Run the app

```bash
cd web-app
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧪 Dataset

**File:** `data/mymoviedb.csv`  
**Size:** ~9,827 movies  
**Source:** TMDB

| Column | Description |
|---|---|
| `Title` | Movie title |
| `Overview` | Plot description |
| `Genre` | Comma-separated genres |
| `Vote_Average` | IMDB-style rating (0–10) |
| `Vote_Count` | Number of votes |
| `Popularity` | TMDB popularity score |
| `Release_Date` | Release date (YYYY-MM-DD) |
| `Original_Language` | Language code (e.g., `en`, `hi`) |
| `Poster_Url` | URL to movie poster image |

---

## 🖥️ App Features

### Sidebar Controls
- **Language Filter** — filter results by English, Hindi, or Other languages
- **Genre Weight** — how much genre similarity influences results
- **Content Weight** — how much plot/overview similarity influences results
- **Minimum Rating Filter** — exclude low-rated movies
- **Personalization Strength** — how strongly your ratings influence results
- **Your Ratings** — view, manage, and clear your saved ratings
- **Dataset Info** — total movies, average rating, total genres

### Main Interface
- Search by movie title
- View input movie details (title, rating, year, popularity)
- See top 10 recommended movies with poster, rating, year, genre, and language
- Rate any recommended movie (1–5 stars) to improve future recommendations

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.x |
| NLP / ML | scikit-learn (TF-IDF, Cosine Similarity) |
| Data handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model persistence | joblib |
| Web interface | Streamlit |
| Online search | TMDB API (requests) |
| Config | python-dotenv |

---

## 📊 EDA Highlights (from notebook)

- **Top genres:** Drama, Comedy, Action, Thriller, Adventure
- **Peak release year:** 2021 (714 films — post-COVID recovery)
- **Most movies** have ratings between 6–8
- **Popularity** is heavily right-skewed — a few blockbusters dominate

---

## 🔒 Security Notes

- Never commit your `.env` file or API keys to a public repository
- Add `.env` to your `.gitignore`:
  ```
  web-app/.env
  ```
- User ratings are stored locally in `web-app/user_ratings.json`

---

## 📝 Sample Output

```
Input:  Spider-Man: No Way Home
Output: The Batman, Venom: Let There Be Carnage, Black Widow,
        Shang-Chi, Eternals, No Way Out, ...
```

---