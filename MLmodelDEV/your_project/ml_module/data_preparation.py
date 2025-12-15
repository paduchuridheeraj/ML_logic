import pandas as pd
import numpy as np

def create_synthetic_training_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create synthetic training data for initial model training.
    Later you can replace this with real MongoDB data.
    """
    np.random.seed(42)

    data = {
        "user_id": range(1, n_samples + 1),
        "cgpa": np.random.uniform(6.0, 9.5, n_samples),
        "mbti_E_I": np.random.randint(-15, 15, n_samples),
        "mbti_S_N": np.random.randint(-15, 15, n_samples),
        "mbti_T_F": np.random.randint(-15, 15, n_samples),
        "mbti_J_P": np.random.randint(-15, 15, n_samples),
        "technical_skill": np.random.uniform(0, 10, n_samples),
        "research_interest": np.random.uniform(0, 10, n_samples),
        "chosen_career": np.random.choice(
            [
                "Data Scientist",
                "Software Engineer",
                "Product Manager",
                "UI/UX Designer",
                "Backend Developer",
                "Frontend Developer",
                "DevOps Engineer",
                "Business Analyst",
            ],
            n_samples,
        ),
    }

    df = pd.DataFrame(data)
    return df

def prepare_training_data() -> pd.DataFrame:
    """
    Wrapper function – for now returns synthetic data.
    Later you can switch to MongoDB data.
    """
    return create_synthetic_training_data()
