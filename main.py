import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import warnings
warnings.filterwarnings('ignore')

def load_data(filepath='heart.csv'):
    """Load dataset and print initial shapes."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset {filepath} not found.")
    df = pd.read_csv(filepath)
    print("--- Dataset Loaded ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    return df

def preprocess_data(df):
    """
    Handle missing values, encode categoricals, separate X and y.
    Dynamic column inference.
    """
    # Detect target column (prefer 'target' or last column)
    target_col = 'target' if 'target' in df.columns else df.columns[-1]
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Detect numerical and categorical columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    X_processed = preprocessor.fit_transform(X)
    
    # Feature names resolution depending on sklearn version
    if hasattr(preprocessor, 'get_feature_names_out'):
        feature_names = preprocessor.get_feature_names_out()
    else:
        num_cols = numerical_cols
        cat_cols = []
        if len(categorical_cols) > 0:
            cat_cols = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
        feature_names = list(num_cols) + list(cat_cols)
        
    # Clean feature names replacing prefixes for neat outputs
    clean_feature_names = [name.replace('num__', '').replace('cat__', '') for name in feature_names]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, clean_feature_names

def train_decision_tree(X_train, X_test, y_train, y_test, feature_names):
    """
    Train and evaluate Decision Trees. Compares default overfitting tree vs a tuned tree.
    Concept: Decision Tree logic, Entropy/Gini Impurity, Information Gain.
    """
    print("\n--- Decision Tree Implementation ---")
    
    # Default DT (Prone to Overfitting because it grows until purity)
    dt_default = DecisionTreeClassifier(random_state=42)
    dt_default.fit(X_train, y_train)
    
    default_train_acc = accuracy_score(y_train, dt_default.predict(X_train))
    default_test_acc = accuracy_score(y_test, dt_default.predict(X_test))
    
    print("Default Decision Tree (Overfitting scenario):")
    print(f"  Training Accuracy: {default_train_acc:.4f}")
    print(f"  Testing Accuracy:  {default_test_acc:.4f}")
    print("  -> Gap between train and test accuracy implies overfitting.")
    
    # Tuned DT (Controlled depth and split to prevent deep paths)
    dt_tuned = DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42)
    dt_tuned.fit(X_train, y_train)
    
    tuned_train_acc = accuracy_score(y_train, dt_tuned.predict(X_train))
    tuned_test_acc = accuracy_score(y_test, dt_tuned.predict(X_test))
    
    print("\nTuned Decision Tree (max_depth=5, min_samples_split=5):")
    print(f"  Training Accuracy: {tuned_train_acc:.4f}")
    print(f"  Testing Accuracy:  {tuned_test_acc:.4f}")
    
    # Visualization Export
    plot_tree_diagram(dt_tuned, feature_names)
    
    return dt_tuned

def plot_tree_diagram(model, feature_names):
    """Save visualization of the decision tree to outputs/tree.png. Fallback included."""
    os.makedirs("outputs", exist_ok=True)
    out_file = os.path.join("outputs", "tree.png")
    plt.figure(figsize=(24, 12))
    
    try:
        # First attempt Graphviz
        import graphviz
        dot_data = export_graphviz(model, out_file=None, 
                                   feature_names=feature_names,
                                   class_names=[str(c) for c in model.classes_],
                                   filled=True, rounded=True, special_characters=True)
        graph = graphviz.Source(dot_data)
        # graphviz module relies on external 'dot' command. 
        # Render will fail if not installed in system PATH
        graph.render(filename=out_file.replace('.png', ''), format='png', cleanup=True)
        print("Tree visualization successfully exported using Graphviz.")
    except Exception as e:
        print(f"Graphviz runtime unavailable ({e}). Falling back to sklearn plot_tree.")
        plot_tree(model, feature_names=feature_names, class_names=[str(c) for c in model.classes_],
                  filled=True, rounded=True, max_depth=3, fontsize=10)
        plt.title("Decision Tree Visualization (Depth Truncated to 3)")
        plt.savefig(out_file, bbox_inches='tight', dpi=300)
    finally:
        plt.close()

def train_random_forest(X_train, X_test, y_train, y_test, feature_names):
    """
    Train and evaluate a Random Forest model.
    Concept: Random Forest uses Bagging (Bootstrap Aggregation) combining multiple decision trees 
    trained on random subsets to improve stability and prevent overfitting.
    """
    print("\n--- Random Forest Implementation ---")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    train_acc = accuracy_score(y_train, rf.predict(X_train))
    test_acc = accuracy_score(y_test, rf.predict(X_test))
    
    print("Random Forest (100 estimators):")
    print(f"  Training Accuracy: {train_acc:.4f}")
    print(f"  Testing Accuracy:  {test_acc:.4f}")
    print("  -> Superior stability compared to Decision Trees.")
    
    plot_feature_importance(rf, feature_names)
    
    return rf

def plot_feature_importance(model, feature_names):
    """Extract and plot feature importances in Random Forest."""
    os.makedirs("outputs", exist_ok=True)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances - Random Forest")
    sns.barplot(x=importances[indices], y=sorted_features, palette='viridis')
    plt.xlabel('Relative Importance Weight')
    out_file = os.path.join("outputs", "feature_importance.png")
    plt.savefig(out_file, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Feature importance chart exported to {out_file}.")

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate performance of the model showing classification metrics."""
    print(f"\n--- Evaluation Metrics for {model_name} ---")
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc:.4f}\n")
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

def validate_cross_val(X, y, model, model_name="Model"):
    """Cross-validation metric check (cv=5)."""
    print(f"\n--- Cross-Validation for {model_name} (cv=5) ---")
    scores = cross_val_score(model, X, y, cv=5)
    print(f"Scores: {scores}")
    print(f"Mean Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

def main():
    try:
        # Load Data
        df = load_data('heart.csv')
        
        # Check target class distribution (imbalance)
        target_col = 'target' if 'target' in df.columns else df.columns[-1]
        balance = df[target_col].value_counts(normalize=True)
        print(f"\nTarget Class Balances:\n{balance}")
        if balance.min() < 0.35:
            print("Note: Dataset has significant class imbalance.")
        else:
            print("Note: Dataset is reasonably balanced.")
        
        # Preprocess
        X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)
        
        # Decision Tree
        dt_model = train_decision_tree(X_train, X_test, y_train, y_test, feature_names)
        
        # Random Forest
        rf_model = train_random_forest(X_train, X_test, y_train, y_test, feature_names)
        
        # Final Evaluation
        evaluate_model(dt_model, X_test, y_test, "Tuned Decision Tree")
        evaluate_model(rf_model, X_test, y_test, "Random Forest")
        
        # We need the full preprocessed dataset X and target y for Cross Validation
        # The easiest approach is using the stacked training and test arrays
        X_processed = np.vstack((X_train, X_test))
        y_stacked = np.concatenate((y_train, y_test))
        
        validate_cross_val(X_processed, y_stacked, dt_model, "Tuned Decision Tree")
        validate_cross_val(X_processed, y_stacked, rf_model, "Random Forest")
        
        print("\n--- Pipeline Completed Successfully ---")
        
    except Exception as e:
        print(f"Pipeline execution failed: {e}")

if __name__ == '__main__':
    main()
