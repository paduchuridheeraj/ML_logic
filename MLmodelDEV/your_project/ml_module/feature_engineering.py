from typing import Dict, List

def create_feature_vector(user_data: Dict) -> List[float]:
    """
    Convert user data into numerical features for ML model.
    Input: user_data with keys:
        cgpa, mbti_E_I, mbti_S_N, mbti_T_F, mbti_J_P,
        technical_skill, research_interest
    """
    features = [
        user_data["cgpa"] / 10.0,               # 0–1
        user_data["mbti_E_I"] / 15.0,          # approx -1 to 1
        user_data["mbti_S_N"] / 15.0,
        user_data["mbti_T_F"] / 15.0,
        user_data["mbti_J_P"] / 15.0,
        user_data["technical_skill"] / 10.0,   # 0–1
        user_data["research_interest"] / 10.0, # 0–1
    ]
    return features
