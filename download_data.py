import kagglehub

# Download latest version
path = kagglehub.dataset_download("crainbramp/steam-dataset-2025-multi-modal-gaming-analytics")

print("Path to dataset files:", path)