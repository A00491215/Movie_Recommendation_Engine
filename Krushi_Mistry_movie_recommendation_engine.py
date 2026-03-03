"""
Movie Recommendation Engine
---------------------------
Description:
    This program is a simple movie recommendation engine built using the MovieLens 100k dataset.
    It uses a content-based filtering approach to recommend movies based on genre similarity.

Algorithm:
    - Content-Based Filtering: Recommends items similar to those the user has liked in the past.
    - Cosine Similarity: Measures the cosine of the angle between two multi-dimensional vectors 
      (genre flags) to determine how similar two movies are.

Assumptions:
    - The dataset `u.item` is present in the same directory as the script.
    - Movie titles in the dataset are unique enough to be used for matching (or include the year).
    - Similarity is based strictly on the 19 genre categories provided in the MovieLens dataset.

What the program does NOT do:
    - It does not use collaborative filtering (user ratings).
    - It does not use deep learning or complex NLP models.
    - It does not handle typos in movie titles (requires exact or near-exact matches).

How to run:
    1. Ensure pandas, numpy, and scikit-learn are installed.
    2. Place `u.item` in the same folder as this script.
    3. Run: `python Krushi_Mistry_movie_recommendation_engine.py`

Output format:
    List of recommended movies with their similarity scores and reasons based on shared genres.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sys

# Constants for file processing
FILE_PATH = 'u.item'
GENRE_COLUMNS = [
    'unknown', 'Action', 'Adventure', 'Animation', 'Children\'s', 'Comedy',
    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
    'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]

def load_movies():
    """
    Loads movie data from u.item file.
    The file is pipe-separated (|) and contains movie id, title, release date, and genre flags.
    """
    try:
        # u.item uses latin-1 encoding
        columns = ['movie_id', 'movie_title', 'release_date', 'video_release_date', 'IMDb_URL'] + GENRE_COLUMNS
        df = pd.read_csv(FILE_PATH, sep='|', names=columns, encoding='latin-1')
        return df
    except FileNotFoundError:
        print(f"Error: {FILE_PATH} not found. Please ensure it is in the same directory.")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred while loading movies: {e}")
        sys.exit(1)

def build_genre_matrix(df):
    """
    Extracts only the genre flag columns to create a binary matrix for similarity calculations.
    """
    return df[GENRE_COLUMNS].values

def compute_similarity(matrix):
    """
    Computes the cosine similarity matrix for all movies.
    """
    return cosine_similarity(matrix)

def explain_recommendation(input_movie_row, recommended_movie_row):
    """
    Generates an explanation for why a movie was recommended based on shared genres.
    """
    input_genres = set([genre for genre in GENRE_COLUMNS if input_movie_row[genre] == 1])
    rec_genres = set([genre for genre in GENRE_COLUMNS if recommended_movie_row[genre] == 1])
    shared = input_genres.intersection(rec_genres)
    
    if shared:
        return f"Shares genres {', '.join(sorted(list(shared)))} with {input_movie_row['movie_title']}"
    return "Recommended based on overall genre profile similarity."

def recommend_movies(df, similarity_matrix, input_titles, top_n=10):
    """
    Finds the most similar movies to a list of input titles.
    """
    # Find indices of input movies
    input_indices = []
    found_titles = []
    for title in input_titles:
        match = df[df['movie_title'].str.contains(title, case=False, regex=False)]
        if not match.empty:
            idx = match.index[0]
            input_indices.append(idx)
            found_titles.append(df.iloc[idx]['movie_title'])
        else:
            print(f"Warning: Movie '{title}' not found in dataset. Skipping.")

    if not input_indices:
        return []

    # Calculate average similarity to all input movies
    # This aggregates the similarity scores to find movies that best fit the overall input set
    avg_sim_scores = np.mean(similarity_matrix[input_indices], axis=0)
    
    # Get top N indices (excluding the input movies themselves)
    # argsort returns indices of sorted scores (ascending), so we take the end and reverse it
    similar_indices = avg_sim_scores.argsort()[::-1]
    
    recommendations = []
    for idx in similar_indices:
        if idx not in input_indices:
            movie_row = df.iloc[idx]
            # Find which input movie this is most similar to for the explanation
            # (Simplification: just compare with the first match for now, or the strongest match)
            best_match_idx = input_indices[np.argmax(similarity_matrix[input_indices, idx])]
            explanation = explain_recommendation(df.iloc[best_match_idx], movie_row)
            
            recommendations.append({
                'title': movie_row['movie_title'],
                'similarity': avg_sim_scores[idx],
                'reason': explanation
            })
            
            if len(recommendations) >= top_n:
                break
                
    return recommendations

def main():
    print("--- Movie Recommendation Engine ---")
    
    # Load data
    df = load_movies()
    genre_matrix = build_genre_matrix(df)
    similarity_matrix = compute_similarity(genre_matrix)
    
    # Get user input
    input_str = input("Enter up to 5 movie titles (comma separated) or press Enter for defaults: ")
    if input_str.strip():
        input_titles = [t.strip() for t in input_str.split(',')][:5]
    else:
        # Default examples from requirements
        input_titles = ["Toy Story (1995)", "Star Wars (1977)"]
    
    print(f"\nSearching recommendations for: {', '.join(input_titles)}")
    
    recommendations = recommend_movies(df, similarity_matrix, input_titles)
    
    if not recommendations:
        print("No recommendations found. Please try different titles.")
        return

    print("\nRecommendations:")
    print("-" * 20)
    for rec in recommendations:
        print(f"Movie: {rec['title']}")
        print(f"Similarity: {rec['similarity']:.2f}")
        print(f"Reason: {rec['reason']}")
        print()

if __name__ == "__main__":
    main()
