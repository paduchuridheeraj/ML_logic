import joblib
from typing import Dict, Tuple

from .feature_engineering import create_feature_vector

def predict_career_using_clustering(user_data: Dict) -> Tuple[Dict[str, float], int]:
    """
    Predict suitable careers for a new user using trained clustering model.

    Returns:
        career_scores: dict like {"Data Scientist": 45.3, "Software Engineer": 32.1, ...}
        cluster_id: int
    """
    try:
        # Load saved artifacts
        kmeans = joblib.load("models/kmeans_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        training_data = joblib.load("models/training_data.pkl")

        # Features for this new user
        features = create_feature_vector(user_data)
        features_scaled = scaler.transform([features])

        # Predict cluster
        cluster_id = int(kmeans.predict(features_scaled)[0])

        # Get all users in this cluster
        cluster_users = training_data[training_data["cluster"] == cluster_id]
        career_counts = cluster_users["chosen_career"].value_counts()

        total = len(cluster_users)
        career_scores = {
            career: (count / total) * 100.0 for career, count in career_counts.items()
        }

        return career_scores, cluster_id

    except Exception as e:
        print("Error in prediction:", e)
        return {}, -1

if __name__ == "__main__":
    # Example test user
    example_user = {
        "cgpa": 8.2,
        "mbti_E_I": -3,
        "mbti_S_N": 5,
        "mbti_T_F": 7,
        "mbti_J_P": 4,
        "technical_skill": 7.0,
        "research_interest": 8.0,
    }

    scores, cluster = predict_career_using_clustering(example_user)
    print("Cluster:", cluster)
    print("Career probabilities:")
    for career, score in scores.items():
        print(f"{career}: {score:.2f}%")
