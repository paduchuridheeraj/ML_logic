from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd
import os

from .data_preparation import prepare_training_data
from .feature_engineering import create_feature_vector

def train_clustering_model(n_clusters: int = 5):
    print("Preparing training data...")
    training_data = pd.read_csv("data/career_counselling_sample_dataset.csv")
    print(f"Loaded {len(training_data)} samples")

    # Step 1: Create feature matrix
    feature_matrix = []
    for _, user in training_data.iterrows():
        features = create_feature_vector(
            {
                "cgpa": user["cgpa"],
                "mbti_E_I": user["mbti_E_I"],
                "mbti_S_N": user["mbti_S_N"],
                "mbti_T_F": user["mbti_T_F"],
                "mbti_J_P": user["mbti_J_P"],
                "technical_skill": user["technical_skill"],
                "research_interest": user["research_interest"],
            }
        )
        feature_matrix.append(features)

    # Step 2: Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix)

    # Step 3: Train K-Means
    print(f"Training K-Means with {n_clusters} clusters...")
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        max_iter=300,
        n_init=10,
    )
    kmeans.fit(X_scaled)

    # Step 4: Assign clusters and basic analysis
    training_data["cluster"] = kmeans.predict(X_scaled)
    print("Cluster summary:")
    print(training_data.groupby("cluster")[["cgpa", "technical_skill"]].mean())
    print(training_data.groupby("cluster")["chosen_career"].value_counts().groupby(level=0).head(3))

    # Step 5: Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(kmeans, "models/kmeans_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(training_data, "models/training_data.pkl")

    print("✅ Model training complete. Files saved in /models")

if __name__ == "__main__":
    train_clustering_model()
