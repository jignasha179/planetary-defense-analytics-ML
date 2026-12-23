
from huggingface_hub import HfApi

api = HfApi()

# Replace with your actual Hugging Face username
username = "jignasha179"

# Dataset repository
dataset_repo = f"{username}/asteroid-datasets"

# Upload raw dataset
api.upload_file(
    path_or_fileobj="data/raw/pha_dataset.csv",
    path_in_repo="pha_dataset.csv",
    repo_id=dataset_repo,
    repo_type="dataset"
)

print("Raw dataset uploaded successfully!")

# Upload cleaned dataset
api.upload_file(
    path_or_fileobj="data/processed/pha_asteroid_clean_dataset.csv",
    path_in_repo="pha_asteroid_clean_dataset.csv",
    repo_id=dataset_repo,
    repo_type="dataset"
)

print("Cleaned dataset uploaded successfully!")
