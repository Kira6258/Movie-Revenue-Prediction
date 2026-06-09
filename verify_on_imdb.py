import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import mean_squared_error, r2_score
from movie_analysis import load_and_clean_tmdb, load_and_clean_imdb, feature_engineering, train_model, perform_eda, plot_3d_regression, evaluate_model

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Dynamic path resolution with fallback
    tmdb_path = os.path.join(script_dir, "tmdb_5000_movies dataset", "tmdb_5000_movies.csv")
    if not os.path.exists(tmdb_path):
        alt_path = os.path.join(script_dir, "tmdb_5000_movies.csv", "tmdb_5000_movies.csv")
        if os.path.exists(alt_path):
            tmdb_path = alt_path
        else:
            tmdb_path = r"d:/college/4 sem/maths 4/tmdb_5000_movies.csv/tmdb_5000_movies.csv"
            
    imdb_path = os.path.join(script_dir, "imdb_dataset", "movie_metadata.csv")
    if not os.path.exists(imdb_path):
        alt_imdb_path = os.path.join(script_dir, "archive", "movie_metadata.csv")
        if os.path.exists(alt_imdb_path):
            imdb_path = alt_imdb_path
        else:
            imdb_path = r"d:/college/4 sem/maths 4/archive/movie_metadata.csv"
            
    base_output_dir = os.path.join(script_dir, "analysis_outputs")
    
    # Create subfolders
    # Consolidate verification outputs into one folder
    verify_output_dir = os.path.join(base_output_dir, "verification_results")
    
    if not os.path.exists(verify_output_dir):
        os.makedirs(verify_output_dir)
            
    # 1. Train on TMDB
    print("Training on full TMDB dataset for verification...")
    df_tmdb = load_and_clean_tmdb(tmdb_path)
    df_tmdb, genre_cols = feature_engineering(df_tmdb, is_training=True)
    
    model, feature_list = train_model(df_tmdb, genre_cols)
    print("Model trained.")
    
    # 2. Test on IMDB
    if os.path.exists(imdb_path):
        print("\nVerifying on IMDB dataset...")
        df_imdb = load_and_clean_imdb(imdb_path)
        df_imdb = feature_engineering(df_imdb, is_training=False, train_genre_cols=genre_cols)
        
        perform_eda(df_imdb, verify_output_dir, prefix="imdb")
        plot_3d_regression(df_imdb, verify_output_dir, prefix="imdb")
        evaluate_model(model, feature_list, df_imdb, verify_output_dir, prefix="imdb_blind_test")
        
        print(f"\nVerification complete. Results saved in {verify_output_dir}")
    else:
        print(f"IMDB dataset not found at {imdb_path}")
