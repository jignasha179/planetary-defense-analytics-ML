
from huggingface_hub import HfApi

api = HfApi()

username = "jignasha179"

model_repo = f"{username}/asteroid-models"

api.upload_file(
    path_or_fileobj="models/diameter_regression_model.pkl",
    path_in_repo="diameter_regression_model.pkl",
    repo_id=model_repo,
    repo_type="model"
)

print("Diameter regression model uploaded successfully!")
