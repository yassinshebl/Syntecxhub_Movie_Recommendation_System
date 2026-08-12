import argparse
import pickle
import sys
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def load_artifacts(model_path='recommender_model.pkl'):
    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found. Please run the training notebook first.")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Movie Recommendation System CLI")
    parser.add_argument('--title', '-t', type=str, help='Movie title to search recommendations for')
    parser.add_argument('--num', '-n', type=int, default=5, help='Number of recommendations to return (default: 5)')
    
    args = parser.parse_args()
    artifacts = load_artifacts()
    
    movies_df = artifacts['movies_df']
    tfidf_matrix = artifacts['tfidf_matrix']
    indices = artifacts['indices']
    
    if args.title:
        title_query = args.title
    else:
        print("=== Movie Recommendation System CLI ===")
        title_query = input("Enter movie title (e.g. 'The Matrix' or 'Toy Story'): ").strip()
        if not title_query:
            print("Error: Movie title cannot be empty.")
            sys.exit(1)
            
    top_n = args.num
    title_clean = title_query.strip().lower()
    
    if title_clean in indices:
        idx = indices[title_clean]
        matched_title = movies_df.loc[idx, 'title']
    else:
        matches = movies_df[movies_df['title'].str.lower().str.contains(title_clean, regex=False)]
        if matches.empty:
            print(f"\nError: No movie found matching '{title_query}'. Please try a different title.")
            sys.exit(1)
        idx = matches.index[0]
        matched_title = movies_df.loc[idx, 'title']
        print(f"\nNote: Exact title '{title_query}' not found. Showing recommendations for '{matched_title}':")
        
    sim_scores_row = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_scores = list(enumerate(sim_scores_row))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    
    print(f"\n--- Top {top_n} Recommendations for '{matched_title}' ---")
    for rank, (i, score) in enumerate(sim_scores, start=1):
        m_title = movies_df.loc[i, 'title']
        m_genres = movies_df.loc[i, 'genres']
        m_rating = movies_df.loc[i, 'avg_rating']
        m_count = int(movies_df.loc[i, 'num_ratings'])
        print(f"{rank}. {m_title}")
        print(f"   Genres: {m_genres}")
        print(f"   Similarity: {score*100:.2f}% | Avg Rating: {m_rating:.1f}/5.0 ({m_count} ratings)\n")

if __name__ == "__main__":
    main()
