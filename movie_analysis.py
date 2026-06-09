import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os
import json

# Set style for plots
sns.set_theme(style="whitegrid")

def safe_json_count(json_str):
    """Counts the number of items in a JSON string representing a list."""
    try:
        items = json.loads(json_str)
        if isinstance(items, list):
            return len(items)
    except:
        pass
    return 0

def parse_genres_json(genre_str):
    """Extracts the first genre name from the TMDB JSON string."""
    try:
        genres = json.loads(genre_str)
        if genres:
            return genres[0]['name']
    except:
        pass
    return 'Unknown'

def load_and_clean_tmdb(filepath):
    """Loads, cleans, and extracts features from the TMDB dataset."""
    print(f"Loading TMDB data from {filepath}...")
    df = pd.read_csv(filepath)
    df = df[(df['budget'] > 0) & (df['revenue'] > 0)]
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df = df.dropna(subset=['release_date'])
    df['release_year'] = df['release_date'].dt.year
    df['main_genre'] = df['genres'].apply(parse_genres_json)
    df['genre_count'] = df['genres'].apply(safe_json_count)
    df['company_count'] = df['production_companies'].apply(safe_json_count)
    df['keyword_count'] = df['keywords'].apply(safe_json_count)
    cols_to_check = ['budget', 'popularity', 'vote_average', 'vote_count', 'runtime']
    df = df.dropna(subset=cols_to_check)
    return df

def load_and_clean_imdb(filepath):
    """Loads and cleans the IMDB dataset, mapping it to TMDB feature schema."""
    print(f"Loading IMDB data from {filepath}...")
    # Read IMDB dataset (uses different column names)
    df = pd.read_csv(filepath)
    
    # Rename and filter
    df = df.rename(columns={
        'gross': 'revenue',
        'title_year': 'release_year',
        'duration': 'runtime',
        'imdb_score': 'vote_average',
        'num_voted_users': 'vote_count'
    })
    
    # Filter valid budget/revenue
    df = df[(df['budget'] > 0) & (df['revenue'] > 0)].dropna(subset=['release_year', 'revenue', 'budget'])
    
    # Features
    df['main_genre'] = df['genres'].apply(lambda x: x.split('|')[0] if isinstance(x, str) else 'Unknown')
    df['genre_count'] = df['genres'].apply(lambda x: len(x.split('|')) if isinstance(x, str) else 0)
    df['keyword_count'] = df['plot_keywords'].apply(lambda x: len(x.split('|')) if isinstance(x, str) else 0)
    
    # SCALE VOTE COUNT TO MATCH TMDB
    # TMDB Mean log_vote_count ~ 6.0
    # IMDB Mean log_vote_count ~ 10.6
    # Diff is ~4.6 in log space, which is exp(4.6) ~ 100x in raw space.
    # We will divide IMDB vote counts by 100 to align the scales roughly.
    df['vote_count'] = df['vote_count'] / 100.0
    
    # IMPROVED PROXY FOR POPULARITY
    # TMDB popularity is roughly 0-50ish, with outliers up to 800+.
    # IMDB Facebook likes are 0-300k+.
    # Log transform IMDB likes to bring them into a comparable range
    # Adding 1 to avoid log(0)
    df['popularity_raw'] = np.log1p(df['movie_facebook_likes'])
    
    # Scale to match TMDB's approximate range (mean ~33, max ~100+ for normal movies)
    # This is a heuristic alignment based on distribution analysis
    df['popularity'] = df['popularity_raw'] * 6.0 
    
    # Handle missing values in core features
    cols_to_check = ['budget', 'popularity', 'vote_average', 'vote_count', 'runtime']
    df = df.dropna(subset=cols_to_check)
    
    print(f"Cleaned IMDB dataset contains {len(df)} movies.")
    return df

def feature_engineering(df, is_training=True, train_genre_cols=None):
    """Advanced feature engineering with log transforms, interaction terms, and genre encoding."""
    # 1. Log Transformations
    df['log_budget'] = np.log10(df['budget'])
    df['log_revenue'] = np.log10(df['revenue'])
    
    # 2. Weighted Rating (IMDB formula)
    v = df['vote_count']
    R = df['vote_average']
    C = df['vote_average'].mean()
    m = df['vote_count'].quantile(0.70)
    df['weighted_rating'] = (v/(v+m) * R) + (m/(v+m) * C)
    
def feature_engineering(df, is_training=True, train_genre_cols=None):
    """Advanced feature engineering with log transforms, interaction terms, and genre encoding."""
    # 1. Log Transformations
    df['log_budget'] = np.log10(df['budget'])
    df['log_revenue'] = np.log10(df['revenue'])
    
    # New: Log Vote Count as Popularity Proxy
    # Adding 1 to avoid log(0)
    df['log_vote_count'] = np.log1p(df['vote_count'])
    
    # 2. Weighted Rating (IMDB formula)
    v = df['vote_count']
    R = df['vote_average']
    C = df['vote_average'].mean()
    m = df['vote_count'].quantile(0.70)
    df['weighted_rating'] = (v/(v+m) * R) + (m/(v+m) * C)
    
    # 3. Year-Adjusted Popularity (REMOVED - unreliable across datasets)
    # current_year = 2026
    # df['years_since_release'] = current_year - df['release_year']
    # df['adj_popularity'] = ... 
    
    # 4. Interaction Term: Budget x Vote Count
    # Using vote count as it's a more stable "popularity" metric across datasets
    df['budget_vote_interaction'] = df['log_budget'] * df['log_vote_count']
    
    # 5. Genre One-Hot Encoding
    if is_training:
        top_genres = df['main_genre'].value_counts().nlargest(20).index
        df['main_genre_limited'] = df['main_genre'].apply(lambda x: x if x in top_genres else 'Other')
        genre_dummies = pd.get_dummies(df['main_genre_limited'], prefix='genre', drop_first=True)
        df = pd.concat([df, genre_dummies], axis=1)
        return df, genre_dummies.columns.tolist()
    else:
        # For testing, we must match the training genre columns
        df['main_genre_limited'] = df['main_genre'].apply(lambda x: x if f'genre_{x}' in train_genre_cols else 'Other')
        genre_dummies = pd.get_dummies(df['main_genre_limited'], prefix='genre')
        
        # Add missing columns with zeros
        for col in train_genre_cols:
            if col not in genre_dummies.columns:
                genre_dummies[col] = 0
                
        # Keep only the training columns in correct order
        genre_dummies = genre_dummies[train_genre_cols]
        df = pd.concat([df, genre_dummies], axis=1)
        return df

def perform_eda(df, output_dir, prefix="tmdb"):
    """Generates correlation heatmap."""
    features = ['log_budget', 'weighted_rating', 'log_vote_count', 'runtime', 
                'genre_count', 'keyword_count', 
                'budget_vote_interaction', 'log_revenue']
    corr = df[features].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title(f'Correlation Heatmap ({prefix.upper()} Features)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'correlation_heatmap_{prefix}.png'))
    plt.close()

def plot_3d_regression(df, output_dir, prefix="tmdb"):
    """Generates a 3D scatter plot."""
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    x, y, z = df['log_budget'], df['log_vote_count'], df['log_revenue']
    img = ax.scatter(x, y, z, c=z, cmap='viridis', alpha=0.6)
    ax.set_xlabel('Log Budget')
    ax.set_ylabel('Log Vote Count')
    ax.set_zlabel('Log Revenue')
    plt.title(f'3D View ({prefix.upper()}): Budget & Vote Count vs Revenue')
def plot_3d_regression(df, output_dir, prefix="tmdb"):
    """Generates a 3D scatter plot."""
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    x, y, z = df['log_budget'], df['log_vote_count'], df['log_revenue']
    img = ax.scatter(x, y, z, c=z, cmap='viridis', alpha=0.6)
    ax.set_xlabel('Log Budget')
    ax.set_ylabel('Log Vote Count')
    ax.set_zlabel('Log Revenue')
    plt.title(f'3D View ({prefix.upper()}): Budget & Vote Count vs Revenue')
    fig.colorbar(img, ax=ax, label='Log Revenue')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'3d_visualization_{prefix}.png'))
    plt.close()

def train_model(df, genre_features):
    """Trains the multivariate regression model."""
    features = ['log_budget', 'weighted_rating', 'log_vote_count', 'runtime',
                'genre_count', 'keyword_count',
                'budget_vote_interaction'] + genre_features
    X = df[features]
    y = df['log_revenue']
    model = LinearRegression()
    model.fit(X, y)
    return model, features

def plot_residuals(y, y_pred, output_dir, prefix):
    """Generates a residuals vs predicted plot."""
    residuals = y - y_pred
    plt.figure(figsize=(10, 8))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel(f'Predicted Log Revenue ({prefix})')
    plt.ylabel(f'Residuals ({prefix})')
    plt.title(f'{prefix.upper()}: Residuals vs Predicted')
    plt.savefig(os.path.join(output_dir, f'residuals_vs_predicted_{prefix}.png'))
    plt.close()

def plot_residual_distribution(y, y_pred, output_dir, prefix):
    """Generates a histogram of residuals."""
    residuals = y - y_pred
    plt.figure(figsize=(10, 8))
    sns.histplot(residuals, kde=True, bins=30)
    plt.xlabel(f'Residuals ({prefix})')
    plt.title(f'{prefix.upper()}: Residual Distribution')
    plt.savefig(os.path.join(output_dir, f'residual_distribution_{prefix}.png'))
    plt.close()

def plot_feature_importance(model, features, output_dir, prefix):
    """Generates a bar chart of feature importance."""
    coefs = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
    coefs['Abs_Coefficient'] = coefs['Coefficient'].abs()
    coefs = coefs.sort_values(by='Abs_Coefficient', ascending=False)
    
    plt.figure(figsize=(12, 10))
    sns.barplot(x='Coefficient', y='Feature', data=coefs.head(20), palette='viridis')
    plt.title(f'{prefix.upper()}: Top 20 Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'feature_importance_{prefix}.png'))
    plt.close()

def plot_regression_scatter(df, output_dir, prefix):
    """Generates a standard scatter plot of Budget vs Revenue with regression line."""
    plt.figure(figsize=(10, 8))
    sns.regplot(x='log_budget', y='log_revenue', data=df, 
                scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
    plt.xlabel('Log Budget')
    plt.ylabel('Log Revenue')
    plt.title(f'{prefix.upper()}: Log Budget vs Log Revenue (Regression Line)')
    plt.savefig(os.path.join(output_dir, f'regression_scatter_{prefix}.png'))
    plt.close()

def evaluate_model(model, features, df, output_dir, prefix="test"):
    """Evaluates the model on a dataset and saves plots."""
    X = df[features]
    y = df['log_revenue']
    y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print(f"\n--- {prefix.upper()} PERFORMANCE ---")
    print(f"R Score: {r2:.4f}")
    print(f"RMSE:     {rmse:.4f}")
    
    # Plots
    plt.figure(figsize=(10, 8))
    plt.hexbin(y, y_pred, gridsize=30, cmap='YlOrRd', mincnt=1, alpha=0.8)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    plt.xlabel(f'Actual Log Revenue ({prefix})')
    plt.ylabel(f'Predicted Log Revenue ({prefix})')
    plt.title(f'{prefix.upper()}: Actual vs Predicted (R: {r2:.4f})')
    plt.savefig(os.path.join(output_dir, f'actual_vs_predicted_{prefix}.png'))
    plt.close()
    
    # New: Messy Dot Graph (Scatter Plot)
    plt.figure(figsize=(10, 8))
    plt.scatter(y, y_pred, alpha=0.4, edgecolors='w', linewidth=0.5)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    plt.xlabel(f'Actual Log Revenue ({prefix})')
    plt.ylabel(f'Predicted Log Revenue ({prefix})')
    plt.title(f'{prefix.upper()}: Actual vs Predicted Scatter (R: {r2:.4f})')
    plt.savefig(os.path.join(output_dir, f'actual_vs_predicted_scatter_{prefix}.png'))
    plt.close()
    
    # New Diagnostic Plots
    plot_residuals(y, y_pred, output_dir, prefix)
    plot_residual_distribution(y, y_pred, output_dir, prefix)
    plot_regression_scatter(df, output_dir, prefix)
    
    # Feature importance only makes sense if we have the model and valid features
    if hasattr(model, 'coef_'):
        plot_feature_importance(model, features, output_dir, prefix)
    
    return r2, rmse

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Dynamic path resolution with fallback
    tmdb_path = os.path.join(script_dir, "tmdb_5000_movies dataset", "tmdb_5000_movies.csv")
    if not os.path.exists(tmdb_path):
        # Try alternate local folder name
        alt_path = os.path.join(script_dir, "tmdb_5000_movies.csv", "tmdb_5000_movies.csv")
        if os.path.exists(alt_path):
            tmdb_path = alt_path
        else:
            tmdb_path = r"d:/college/4 sem/maths 4/tmdb_5000_movies.csv/tmdb_5000_movies.csv"
            
    base_output_dir = os.path.join(script_dir, "analysis_outputs")
    
    # Create subfolders
    tmdb_output_dir = os.path.join(base_output_dir, "main_results")
    if os.path.exists(tmdb_output_dir):
        # Clear old results
        import shutil
        shutil.rmtree(tmdb_output_dir)
    os.makedirs(tmdb_output_dir)
            
    print("--- SINGLE DATASET WORKFLOW (TMDB) ---")
    
    # 1. Load and Clean
    df = load_and_clean_tmdb(tmdb_path)
    
    # 2. Feature Engineering
\
    df_engineered, genre_cols = feature_engineering(df, is_training=True)
    
    # New: Generate Correlation Heatmap for Training Data
    print("Generating Correlation Heatmap for TMDB...")
    perform_eda(df_engineered, tmdb_output_dir, prefix="tmdb")

    
    # 3. Train/Test Split (80/20)
    print("\nSplitting data into Training (80%) and Testing (20%)...")
    X = df_engineered.drop(['log_revenue'], axis=1) # Note: this drops target from X
    # train_model expects the full dataframe to select features by name, 
    # so we will split the dataframe itself.
    
    df_train, df_test = train_test_split(df_engineered, test_size=0.2, random_state=42)
    
    print(f"Training samples: {len(df_train)}")
    print(f"Testing samples:  {len(df_test)}")
    
    # 4. Train on Train Set
    model, feature_list = train_model(df_train, genre_cols)
    print("\nModel trained on TMDB training set.")
    
    # 5. Evaluate on Test Set
    print("\nEvaluating on TMDB test set...")
    evaluate_model(model, feature_list, df_test, tmdb_output_dir, prefix="tmdb_test")
    
    print(f"\nAnalysis complete. Results saved in {tmdb_output_dir}")
