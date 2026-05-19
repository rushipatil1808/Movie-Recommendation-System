import streamlit as st
import joblib
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os
from dotenv import load_dotenv
import json
from pathlib import Path
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# TMDB API Configuration
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_BASE_URL = "https://api.themoviedb.org/3"

if not TMDB_API_KEY:
    SEARCH_ENABLED = False
else:
    SEARCH_ENABLED = True

# Load pre-trained models
tfidf = joblib.load(r'../model/TF-IDF-Vectorizer.joblib')
cosine_sim = joblib.load(r'../model/Cosine-Similarity.joblib')

# Get the size of the pre-trained model
model_size = cosine_sim.shape[0]

# Load the movie dataset
df = pd.read_csv(r'../data/mymoviedb.csv', lineterminator='\n')

# Clean data
df['Vote_Average'] = pd.to_numeric(df['Vote_Average'], errors='coerce').fillna(0)
df['Popularity'] = pd.to_numeric(df['Popularity'], errors='coerce').fillna(0)

# IMPORTANT: Use ONLY the first N rows that match the pre-trained model
# DO NOT deduplicate - keep the order and size exactly as the model expects
df = df.iloc[:model_size].reset_index(drop=True)

# Generate indices for quick lookup (case-insensitive)
indices = pd.Series(df.index, index=df['Title'].str.lower()).drop_duplicates()

# ============================================
# USER RATING SYSTEM
# ============================================

RATINGS_FILE = Path("user_ratings.json")

def load_user_ratings():
    """Load user ratings from file"""
    if RATINGS_FILE.exists():
        with open(RATINGS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_user_ratings(ratings):
    """Save user ratings to file"""
    with open(RATINGS_FILE, 'w') as f:
        json.dump(ratings, f, indent=2)

def add_user_rating(movie_title, rating):
    """Add or update user rating for a movie"""
    ratings = load_user_ratings()
    if 'ratings' not in ratings:
        ratings['ratings'] = {}
    
    ratings['ratings'][movie_title] = {
        'rating': rating,
        'timestamp': datetime.now().isoformat()
    }
    save_user_ratings(ratings)

def get_user_rating(movie_title):
    """Get user rating for a specific movie"""
    ratings = load_user_ratings()
    if 'ratings' in ratings and movie_title in ratings['ratings']:
        return ratings['ratings'][movie_title]['rating']
    return None

def get_all_user_ratings():
    """Get all user ratings"""
    ratings = load_user_ratings()
    return ratings.get('ratings', {})

def get_user_preference_vector():
    """Create a preference vector based on user's rated movies"""
    user_ratings = get_all_user_ratings()
    
    if not user_ratings:
        return None
    
    # Get movies user rated highly (>= 3.5 stars)
    liked_movies = []
    for movie_title, data in user_ratings.items():
        if data['rating'] >= 3.5:
            # Find movie in dataset
            title_lower = movie_title.lower()
            if title_lower in indices:
                liked_movies.append(indices[title_lower])
    
    if not liked_movies:
        return None
    
    # Average the TF-IDF vectors of liked movies
    liked_vectors = tfidf.transform(df.iloc[liked_movies]['Overview'])
    preference_vector = liked_vectors.mean(axis=0)
    
    return preference_vector

def rerank_with_personalization(recommendations_df, personalization_weight=0.2):
    """Rerank recommendations based on user preferences"""
    preference_vector = get_user_preference_vector()
    
    if preference_vector is None:
        return recommendations_df
    
    # Calculate similarity with user preference vector
    recs_vectors = tfidf.transform(df.iloc[recommendations_df.index]['Overview'])
    preference_similarity = cosine_similarity(preference_vector, recs_vectors)[0]
    
    scaler = MinMaxScaler()
    preference_sim_norm = scaler.fit_transform(preference_similarity.reshape(-1, 1)).flatten()
    
    # Combine original score with personalization
    original_score = recommendations_df['Score'].values
    scaler_score = MinMaxScaler()
    original_score_norm = scaler_score.fit_transform(original_score.reshape(-1, 1)).flatten()
    
    combined = ((1 - personalization_weight) * original_score_norm + 
                personalization_weight * preference_sim_norm)
    
    recommendations_df = recommendations_df.copy()
    recommendations_df['Score'] = combined
    recommendations_df = recommendations_df.sort_values('Score', ascending=False)
    
    return recommendations_df

# ============================================
# ENHANCED MODEL WITH GENRE WEIGHTING
# ============================================

def extract_genres(genre_string):
    """Parse genre string into list"""
    # Handle Series input
    if isinstance(genre_string, pd.Series):
        genre_string = genre_string.values[0] if len(genre_string) > 0 else None
    
    # Handle None or NaN values
    if genre_string is None or (isinstance(genre_string, float) and pd.isna(genre_string)):
        return []
    
    return [g.strip() for g in str(genre_string).split(',')]

def calculate_genre_similarity(genre1, genre2):
    """Calculate similarity between two genre lists (Jaccard similarity)"""
    set1 = set(genre1)
    set2 = set(genre2)
    
    if not set1 or not set2:
        return 0
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0

def get_recommendations_hybrid(title, min_rating=6.0, genre_weight=0.4, text_weight=0.4, rating_weight=0.15, popularity_weight=0.05, language_filter="All Languages"):
    """
    Enhanced hybrid recommendation system combining:
    - Genre similarity (40%)
    - Text similarity (40%)
    - Vote average quality (15%)
    - Popularity (5%)
    """
    title_lower = title.lower()
    
    if title_lower not in indices:
        return None
    
    idx = indices[title_lower]
    input_movie = df.iloc[idx]
    input_genres = extract_genres(input_movie['Genre'])
    
    # 1. Get TF-IDF text similarity scores - ensure correct size
    text_scores = cosine_sim[idx]
    
    # Validate shape
    if len(text_scores) != len(df):
        st.error(f"⚠️ Model size mismatch: {len(text_scores)} vs {len(df)}")
        return None
    
    # 2. Calculate genre similarity for each movie
    genre_scores = np.array([
        calculate_genre_similarity(input_genres, extract_genres(str(g))) 
        for g in df['Genre']
    ])
    
    # 3. Normalize scores to 0-1 range
    scaler = MinMaxScaler()
    text_scores_norm = scaler.fit_transform(text_scores.reshape(-1, 1)).flatten()
    rating_scores_norm = scaler.fit_transform(df['Vote_Average'].values.reshape(-1, 1)).flatten()
    popularity_scores_norm = scaler.fit_transform(df['Popularity'].values.reshape(-1, 1)).flatten()
    
    # Validate all scores have the same shape
    assert len(genre_scores) == len(text_scores_norm) == len(rating_scores_norm), \
        f"Shape mismatch: genre={len(genre_scores)}, text={len(text_scores_norm)}, rating={len(rating_scores_norm)}"
    
    # 4. Combine scores with weights
    combined_scores = (
        genre_weight * genre_scores +
        text_weight * text_scores_norm +
        rating_weight * rating_scores_norm +
        popularity_weight * popularity_scores_norm
    )
    
    # 5. Filter by minimum rating, language, and exclude input movie
    valid_mask = (df['Vote_Average'] >= min_rating)
    valid_mask.iloc[idx] = False
    
    # Apply language filter
    if language_filter == "English":
        valid_mask = valid_mask & (df['Original_Language'] == 'en')
    elif language_filter == "Hindi":
        valid_mask = valid_mask & (df['Original_Language'] == 'hi')
    elif language_filter == "Other":
        valid_mask = valid_mask & (df['Original_Language'].notna()) & ~(df['Original_Language'].isin(['en', 'hi']))
    # "All Languages" doesn't filter
    
    combined_scores[~valid_mask] = -1
    
    # 6. Get top 10 recommendations
    top_indices = combined_scores.argsort()[-10:][::-1]
    top_indices = top_indices[combined_scores[top_indices] >= 0]
    
    if len(top_indices) == 0:
        return None
    
    result_df = df.iloc[top_indices][['Title', 'Genre', 'Vote_Average', 'Release_Date', 'Poster_Url', 'Original_Language']].copy()
    result_df['Score'] = combined_scores[top_indices]
    
    # Apply personalization if user has ratings
    result_df = rerank_with_personalization(result_df)
    
    return result_df

# Function to search movie on TMDB
def search_tmdb_movie(movie_title):
    """Search for a movie on TMDB and return overview if found"""
    try:
        url = f"{TMDB_BASE_URL}/search/movie"
        params = {
            "api_key": TMDB_API_KEY,
            "query": movie_title
        }
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        
        results = response.json().get('results', [])
        if results:
            movie = results[0]
            return {
                'title': movie.get('title', ''),
                'overview': movie.get('overview', ''),
                'release_date': movie.get('release_date', '')
            }
    except Exception as e:
        st.warning(f"Could not search online: {str(e)}")
    
    return None

# Function to get recommendations from new movie description
def get_recommendations_from_overview(overview, min_rating=6.0, language_filter="All Languages"):
    """Get recommendations based on movie overview using pre-trained model"""
    if not overview or overview.strip() == "":
        return None
    
    try:
        new_movie_vector = tfidf.transform([overview])
        similarities = cosine_similarity(new_movie_vector, tfidf.transform(df['Overview']))[0]
        
        # Filter by minimum rating and language
        valid_mask = df['Vote_Average'] >= min_rating
        
        # Apply language filter
        if language_filter == "English":
            valid_mask = valid_mask & (df['Original_Language'] == 'en')
        elif language_filter == "Hindi":
            valid_mask = valid_mask & (df['Original_Language'] == 'hi')
        elif language_filter == "Other":
            valid_mask = valid_mask & (df['Original_Language'].notna()) & ~(df['Original_Language'].isin(['en', 'hi']))
        
        similarities[~valid_mask] = -1
        
        top_indices = similarities.argsort()[-10:][::-1]
        top_indices = top_indices[similarities[top_indices] >= 0]
        
        if len(top_indices) == 0:
            return None
        
        result_df = df.iloc[top_indices][['Title', 'Genre', 'Vote_Average', 'Release_Date', 'Poster_Url', 'Original_Language']].copy()
        result_df['Score'] = similarities[top_indices]
        
        # Apply personalization if user has ratings
        result_df = rerank_with_personalization(result_df)
        
        return result_df
    except Exception as e:
        st.warning(f"Error computing recommendations: {str(e)}")
        return None

# Display movie card with rating
def display_movie_card(title, genre, rating, release_date, poster_url, index, language=""):
    """Display a movie card with details and rating option"""
    col1, col2, col3 = st.columns([1, 3, 1.2])
    
    with col1:
        try:
            if poster_url and str(poster_url).startswith('http'):
                st.image(poster_url, width=120)
            else:
                st.info("No poster")
        except:
            st.info("No poster")
    
    with col2:
        st.markdown(f"### {index}. {title}")
        
        # Extract year from release_date
        year = ""
        if release_date and str(release_date) != 'nan':
            year = str(release_date)[:4]
        
        col_rating, col_year, col_genre, col_lang = st.columns(4)
        with col_rating:
            if rating > 0:
                st.metric("IMDB Rating", f"⭐ {rating:.1f}")
            else:
                st.metric("IMDB Rating", "N/A")
        
        with col_year:
            if year:
                st.metric("Year", year)
        
        with col_genre:
            st.metric("Genre", genre.split(',')[0].strip() if genre else "N/A")
        
        with col_lang:
            lang_name = "English" if language == "en" else "Hindi" if language == "hi" else language
            st.metric("Language", lang_name if language else "N/A")
    
    with col3:
        st.markdown("**Rate This:**")
        # Get current rating if exists
        user_rating = get_user_rating(title)
        current_value = user_rating if user_rating else 0
        
        new_rating = st.select_slider(
            f"Rate {title}",
            options=[0, 1, 2, 3, 4, 5],
            value=int(current_value) if current_value else 0,
            key=f"rate_{title}_{index}",
            label_visibility="collapsed"
        )
        
        if new_rating > 0:
            if st.button("💾 Save", key=f"save_{title}_{index}"):
                add_user_rating(title, new_rating)
                st.success(f"Rated {title}: {new_rating} ⭐")
                st.rerun()

# ============================================
# STREAMLIT UI - ENHANCED
# ============================================

st.set_page_config(page_title="🎬 Movie Recommendation System", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("# 🎬 Movie Recommendation System")
st.markdown("*AI-powered recommendations using Hybrid Model + Personalization*")
st.divider()

# Sidebar for settings
with st.sidebar:
    st.markdown("### ⚙️ Model Settings")
    
    # Language/Region filter
    st.markdown("**🌍 Language Filter**")
    language_filter = st.selectbox(
        "Filter by language",
        options=["All Languages", "English", "Hindi", "Other"],
        help="Filter recommendations by original language"
    )
    
    genre_weight = st.slider("Genre Weight", 0.0, 1.0, 0.40, 0.05)
    text_weight = st.slider("Content Weight", 0.0, 1.0, 0.40, 0.05)
    min_rating = st.slider("Minimum Rating Filter", 0.0, 10.0, 6.0, 0.5)
    personalization = st.slider("Personalization Strength", 0.0, 1.0, 0.3, 0.1)
    
    st.divider()
    
    st.markdown("### 👤 Your Ratings")
    user_ratings = get_all_user_ratings()
    if user_ratings:
        st.success(f"✅ You've rated {len(user_ratings)} movies")
        with st.expander("📋 View Your Ratings"):
            for movie_title, data in sorted(user_ratings.items()):
                rating = data['rating']
                stars = "⭐" * int(rating)
                st.write(f"{stars} **{movie_title}** - {rating} stars")
        
        if st.button("🗑️ Clear All Ratings"):
            save_user_ratings({})
            st.success("All ratings cleared!")
            st.rerun()
    else:
        st.info("Rate movies to enable personalization!")
    
    st.divider()
    st.markdown("### 📊 Dataset Info")
    st.metric("Total Movies", len(df))
    st.metric("Avg IMDB Rating", f"{df['Vote_Average'].mean():.2f}")
    genres_set = set([g.strip() for genres in df['Genre'] for g in str(genres).split(',')])
    st.metric("Total Genres", len(genres_set))

# Main search section
col1, col2 = st.columns([3, 1])
with col1:
    movie_title = st.text_input(
        "🔍 Enter a movie title",
        placeholder="e.g., Kimi, Spider-Man, Encanto...",
        help="Search for any movie - we'll find similar ones!"
    )

with col2:
    search_button = st.button("🎯 Search", use_container_width=True)

st.divider()

# Search results
if search_button:
    if movie_title:
        with st.spinner("🎬 Finding recommendations..."):
            # Adjust weights based on sidebar
            rating_weight = 1.0 - genre_weight - text_weight - 0.05
            rating_weight = max(0, rating_weight)
            
            # First, try to find in dataset
            recommendations = get_recommendations_hybrid(
                movie_title, 
                min_rating=min_rating,
                genre_weight=genre_weight,
                text_weight=text_weight,
                rating_weight=rating_weight,
                language_filter=language_filter
            )
            
            if recommendations is not None:
                st.success(f"✅ Found '{movie_title}' in our database!")
                
                # Display input movie info
                with st.expander("📍 Input Movie Details", expanded=False):
                    input_idx = indices[movie_title.lower()]
                    input_movie = df.iloc[input_idx]
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Title", input_movie['Title'][:15] + "..." if len(input_movie['Title']) > 15 else input_movie['Title'])
                    with col2:
                        st.metric("IMDB Rating", f"⭐ {input_movie['Vote_Average']:.1f}")
                    with col3:
                        st.metric("Year", str(input_movie['Release_Date'])[:4])
                    with col4:
                        st.metric("Popularity", f"{input_movie['Popularity']:.0f}")
                
                # Show personalization status
                if get_all_user_ratings():
                    st.info("🎯 **Recommendations personalized based on your ratings!**")
                
                st.markdown("### 🎯 Top Recommendations")
                
                for idx, (_, row) in enumerate(recommendations.iterrows(), 1):
                    display_movie_card(
                        row['Title'],
                        row['Genre'],
                        row['Vote_Average'],
                        row['Release_Date'],
                        row['Poster_Url'],
                        idx,
                        row.get('Original_Language', '')
                    )
                    st.markdown("---")
                    
            else:
                # Not in dataset, try TMDB
                if SEARCH_ENABLED:
                    st.info(f"🔍 '{movie_title}' not in our dataset. Searching online...")
                    tmdb_movie = search_tmdb_movie(movie_title)
                    
                    if tmdb_movie and tmdb_movie['overview']:
                        st.success(f"✅ Found '{tmdb_movie['title']}' online!")
                        
                        # Display online movie info
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**Title:** {tmdb_movie['title']}")
                            st.markdown(f"**Release:** {tmdb_movie['release_date']}")
                        with col2:
                            st.info(f"*{tmdb_movie['overview'][:200]}...*")
                        
                        st.divider()
                        
                        # Get recommendations based on online movie's description
                        online_recommendations = get_recommendations_from_overview(tmdb_movie['overview'], min_rating=min_rating, language_filter=language_filter)
                        
                        if online_recommendations is not None:
                            if get_all_user_ratings():
                                st.info("🎯 **Recommendations personalized based on your ratings!**")
                            
                            st.markdown(f"### 🎯 Similar Movies from Our Database")
                            
                            for idx, (_, row) in enumerate(online_recommendations.iterrows(), 1):
                                display_movie_card(
                                    row['Title'],
                                    row['Genre'],
                                    row['Vote_Average'],
                                    row['Release_Date'],
                                    row['Poster_Url'],
                                    idx,
                                    row.get('Original_Language', '')
                                )
                                st.markdown("---")
                        else:
                            st.warning(f"⚠️ Could not find similar movies for '{tmdb_movie['title']}'.")
                    else:
                        st.error(f"❌ Movie '{movie_title}' not found in our database or online.")
                        st.info("💡 Try searching for a different title or check the spelling.")
                else:
                    st.error(f"❌ Movie '{movie_title}' not found in our database.")
                    st.info("💡 **To enable online search:**\n1. Get a free TMDB API key from https://www.themoviedb.org/settings/api\n2. Add it to your `.env` file\n3. Restart the app")
    else:
        st.info("👈 Enter a movie title to get started!")
