import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import login
import os
import time

# Configuration
DATA_PATH = "./CRISP-DM-Project/data/"
OUTPUT_PATH = "./CRISP-DM-Project/data/"
MODEL_NAME = "google/embeddinggemma-300m"
BATCH_SIZE = 32  # Smaller batch for larger model
HF_TOKEN = os.environ.get("HF_TOKEN", "")

def main():
    print("=" * 60)
    print("STEAM GAME EMBEDDING GENERATION")
    print("=" * 60)

    # Step 0: Login to HuggingFace
    print("\n🔐 Logging into HuggingFace...")
    login(token=HF_TOKEN)
    print("✓ Authenticated successfully")

    # Step 1: Load prepared data
    print("\n📂 Loading prepared game data...")

    # Check if prepared data exists
    data_file = DATA_PATH + "games_prepared.csv"
    if not os.path.exists(data_file):
        # Try loading from raw data if prepared doesn't exist
        print("Prepared data not found. Loading from raw data...")
        data_file = "./steam-dataset-2025-multi-modal-gaming-analytics/versions/1/steam_dataset_2025_csv_package_v1/steam_dataset_2025_csv/applications.csv"
        df = pd.read_csv(data_file, low_memory=False)
        # Filter to games with descriptions
        df = df[df['type'] == 'game'].copy()
        df = df[df['short_description'].notna()].copy()
        df = df[df['short_description'].str.len() > 10].copy()
        df['text_for_embedding'] = df['name'].fillna('') + " - " + df['short_description'].fillna('')
    else:
        df = pd.read_csv(data_file, low_memory=False)

    print(f"✓ Loaded {len(df):,} games")

    # Step 2: Prepare texts
    print("\n📝 Preparing texts for embedding...")

    if 'text_for_embedding' in df.columns:
        texts = df['text_for_embedding'].fillna('').tolist()
    else:
        # Fallback: create text from name + description
        texts = (df['name'].fillna('') + " - " + df['short_description'].fillna('')).tolist()

    print(f"✓ {len(texts):,} texts ready")
    print(f"   Sample: {texts[0][:100]}...")

    # Step 3: Load model
    print(f"\n🤖 Loading model: {MODEL_NAME}")
    print("   This may take a few minutes to download (~1.2GB)...")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)
    print(f"✓ Model loaded (embedding dim: {model.get_sentence_embedding_dimension()})")

    # Step 4: Generate embeddings
    print(f"\n⚡ Generating embeddings (batch size: {BATCH_SIZE})...")
    print("   This may take 30-60 minutes for ~140K games on CPU...")

    start_time = time.time()

    # Generate embeddings with progress bar
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    elapsed = time.time() - start_time
    print(f"✓ Embeddings generated in {elapsed/60:.1f} minutes")
    print(f"   Shape: {embeddings.shape}")

    # Step 5: Save embeddings
    print("\n💾 Saving embeddings...")
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Save as numpy array (efficient)
    np.save(OUTPUT_PATH + "game_embeddings.npy", embeddings)
    print(f"✓ Saved: {OUTPUT_PATH}game_embeddings.npy")

    # Save appids for mapping (if available)
    if 'appid' in df.columns:
        appids = df['appid'].values
        np.save(OUTPUT_PATH + "game_appids.npy", appids)
        print(f"✓ Saved: {OUTPUT_PATH}game_appids.npy")

    # Summary
    print("\n" + "=" * 60)
    print("EMBEDDING GENERATION COMPLETE")
    print("=" * 60)
    print(f"   Games processed: {len(df):,}")
    print(f"   Embedding dimensions: {embeddings.shape[1]}")
    print(f"   File size: {os.path.getsize(OUTPUT_PATH + 'game_embeddings.npy') / 1024**2:.1f} MB")
    print(f"   Time elapsed: {elapsed/60:.1f} minutes")
    print(f"\nOutput files:")
    print(f"   - {OUTPUT_PATH}game_embeddings.npy")
    print(f"   - {OUTPUT_PATH}game_appids.npy")
    print("\nReady for Phase 4: Modeling (UMAP + HDBSCAN)")

if __name__ == "__main__":
    main()
