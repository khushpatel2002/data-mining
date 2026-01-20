# Steam Game Market Gap Analysis Using Clustering

A data mining project that identifies underrepresented game niches (market gaps) in the Steam gaming platform using NLP embeddings and clustering techniques.

**Author:** Khush Pradipbhai Patel
**Course:** Data Mining, Innopolis University
**Date:** January 2025

---

## Project Overview

The video game industry has experienced explosive growth, with Steam hosting over 239,664 applications including 150,279 games. This project uses data mining and NLP technologies to automatically identify market gaps in the Steam platform, helping indie game developers find underrepresented niches with less competition.

### Key Results

- **142,554 games** analyzed from Steam Dataset 2025
- **162 distinct game clusters** identified
- **Silhouette Score: 0.5391** (good cluster separation)
- Identified **26+ market gaps** (underrepresented niches with growth potential)
- Identified **32+ oversaturated markets** (high competition areas to avoid)

### Top Market Opportunities Discovered

| Niche | Size | Growth Rate |
|-------|------|-------------|
| Survivors / Survivor Games | 199 games | +2433% |
| Backrooms / Liminal Horror | 197 games | +1317% |
| Night Shift Horror | 210 games | +882% |
| Store / Shop Simulators | 257 games | +433% |
| Monster Tamer Games | 85 games | +142% |

### Oversaturated Markets (Avoid)

| Niche | Size | Competition |
|-------|------|-------------|
| Survival / Zombie Games | 3,314 games | Extreme |
| Racing Games | 2,227 games | High |
| 2D Platformers | 2,031 games | High |
| Card Games | 2,103 games | High |

---

## Project Structure

```
data-mining/
├── CRISP-DM-Project/           # Main project notebooks
│   ├── 1_business_understanding.ipynb
│   ├── 2_data_understanding.ipynb
│   ├── 3_data_preparation.ipynb
│   ├── 4_modeling.ipynb
│   ├── 5_evaluation.ipynb
│   ├── 6_deployment.ipynb
│   └── data/                   # Generated data and visualizations
│       ├── games_clustered.csv
│       ├── cluster_final_analysis.csv
│       ├── game_embeddings.npy
│       ├── cluster_visualization_2d.png
│       ├── hyperparameter_tuning.png
│       └── ...
├── REPORT.tex                  # LaTeX report
├── Report.pdf                  # Compiled PDF report
├── download_data.py            # Script to download dataset from Kaggle
├── generate_embeddings.py      # Script for embedding generation
├── requirements.txt            # Python dependencies
└── steam-dataset-2025-.../     # Raw dataset from Kaggle
```

---

## Methodology (CRISP-DM)

This project follows the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) methodology:

### 1. Business Understanding
- Identified the problem: developers need data-driven market insights
- Defined success criteria: 50+ clusters, <40% noise, silhouette >0

### 2. Data Understanding
- Explored Steam Dataset 2025 (239,664 applications)
- Analyzed genres, prices, release dates, reviews
- Found 94.9% of games have valid descriptions

### 3. Data Preparation
- Filtered to 142,554 games with descriptions
- Cleaned text (HTML removal, normalization)
- Created combined text: `name + short_description`

### 4. Modeling
- **Embeddings:** google/embeddinggemma-300m (768 dimensions)
- **Dimensionality Reduction:** UMAP (768 → 30 dimensions)
- **Clustering:** HDBSCAN with hyperparameter tuning
- Best parameters: `min_cluster_size=75`, `min_samples=15`

### 5. Evaluation
- Silhouette Score: 0.5391
- 162 clusters identified
- TF-IDF keyword extraction for cluster labeling
- Temporal trend analysis (2018-2024)

### 6. Deployment
- CSV exports for market analysis
- Visualization of clusters and trends
- Actionable recommendations for developers

---

## Installation

### Prerequisites

- Python 3.9+
- HuggingFace account (for embedding model access)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd data-mining
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
pip install umap-learn hdbscan sentence-transformers torch
```

4. Download the dataset (requires Kaggle API credentials):
```bash
# First, set up Kaggle credentials:
# - Go to kaggle.com -> Account -> Create New API Token
# - Place kaggle.json in ~/.kaggle/

pip install kagglehub
python download_data.py
```

Alternatively, download manually from [Kaggle](https://www.kaggle.com/datasets/crainbramp/steam-dataset-2025-multi-modal-gaming-analytics) and extract to `steam-dataset-2025-multi-modal-gaming-analytics/`.

5. Set HuggingFace token (for embedding model):
```bash
export HF_TOKEN="your_huggingface_token"
```

---

## Usage

### Running the Notebooks

Execute the notebooks in order:

1. `1_business_understanding.ipynb` - Project objectives and plan
2. `2_data_understanding.ipynb` - Exploratory data analysis
3. `3_data_preparation.ipynb` - Data cleaning and preparation
4. `4_modeling.ipynb` - UMAP + HDBSCAN clustering
5. `5_evaluation.ipynb` - Cluster analysis and market gaps
6. `6_deployment.ipynb` - Final report and deployment

### Generating Embeddings

To regenerate embeddings (requires GPU recommended):

```bash
cd CRISP-DM-Project
python ../generate_embeddings.py
```

### Using the Results

**Finding Market Opportunities:**
1. Open `data/cluster_final_analysis.csv`
2. Sort by `gap_score` (descending)
3. High gap_score = underrepresented niche = opportunity

**Finding Similar Games:**
1. Open `data/games_clustered.csv`
2. Filter by cluster number
3. View all games in the same niche

---

## Technical Details

### Embedding Model

- **Model:** google/embeddinggemma-300m
- **Dimensions:** 768
- **Input:** Concatenated game name + description

### UMAP Configuration

| Parameter | Value |
|-----------|-------|
| n_components | 30 |
| n_neighbors | 15 |
| min_dist | 0.0 |
| metric | cosine |

### HDBSCAN Configuration

| Parameter | Value |
|-----------|-------|
| min_cluster_size | 75 |
| min_samples | 15 |
| cluster_selection_method | eom |

### Evaluation Metrics

| Metric | Value | Target |
|--------|-------|--------|
| Silhouette Score | 0.5391 | > 0.1 |
| Noise Ratio | 60.7% | < 50% |
| Number of Clusters | 162 | 50-200 |

---

## Output Files

| File | Description |
|------|-------------|
| `games_clustered.csv` | All games with cluster assignments |
| `cluster_final_analysis.csv` | Market analysis per cluster |
| `cluster_labels.csv` | Human-readable cluster names |
| `game_embeddings.npy` | Pre-computed embeddings (768-dim) |
| `umap_embeddings.npy` | Reduced embeddings (30-dim) |
| `clustering_results.json` | Model parameters and metrics |

---

## Visualizations

The project generates several visualizations:

- **UMAP 2D Projection** - Overview of all games in embedding space
- **Cluster Visualization** - 162 clusters color-coded
- **Hyperparameter Tuning** - Silhouette scores across configurations
- **Cluster Size Distribution** - Histogram of cluster sizes
- **Temporal Trends** - Growth rates of clusters over time
- **Project Summary** - Key metrics dashboard

---

## Dataset

**Source:** [Steam Dataset 2025 - Multi-modal Gaming Analytics](https://www.kaggle.com/datasets/crainbramp/steam-dataset-2025-multi-modal-gaming-analytics)

| File | Description | Size |
|------|-------------|------|
| applications.csv | Game metadata | 180 MB |
| reviews.csv | User reviews | 670 MB |
| genres.csv | Genre lookup | 2 KB |
| application_genres.csv | Game-genre mapping | 6.5 MB |
| developers.csv | Developer info | 2 MB |
| publishers.csv | Publisher info | 1.8 MB |

---

## License

This project is for academic purposes (Data Mining course at Innopolis University).

Dataset license: CC BY 4.0

---

## Acknowledgments

- **Dataset:** Steam Dataset 2025 from Kaggle
- **Embedding Model:** Google's EmbeddingGemma via HuggingFace
- **Libraries:** scikit-learn, UMAP, HDBSCAN, sentence-transformers
- **Course:** Data Mining, Innopolis University
