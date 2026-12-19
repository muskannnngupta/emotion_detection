# EmotionAI – Emotion Detection System

A lightweight NLP web app that classifies the emotion behind a sentence or short paragraph into one of six emotions using a trained Logistic Regression model and Streamlit.

## Live Demo

> Add your Streamlit Community Cloud URL here after deployment:
> `https://your-app-name.streamlit.app`

## Features

- Predicts one of **6 emotions**: sadness, anger, love, surprise, fear, and joy
- Displays the decoded emotion label with a muted color theme and emoji
- Shows prediction confidence (%) with a visual progress bar and full 6-class probability breakdown
- Applies the same NLTK text preprocessing pipeline used during model training
- Includes quick-try sample sentences, Clear/Reset, and graceful handling for empty or stopwords-only input
- Automatically downloads required NLTK resources (`stopwords`, `punkt`, `punkt_tab`) on first run

## Tech Stack

- **Python** (3.12+ recommended; developed on 3.14.6)
- **NLP & ML:** scikit-learn (`1.9.0`), NLTK (`3.10.0`), joblib (`1.5.3`)
- **Web App:** Streamlit (`1.58.0`)

## Emotion Label Mapping

Labels are encoded in order of first appearance in `realtrain.txt` (verified against `model_training.ipynb` and the classification report support counts):

| ID | Emotion | Total Rows (`realtrain.txt`) | Test Support (33% split) |
| :-: | :--- | :-: | :-: |
| 0 | Sadness | 4,666 | 1,559 |
| 1 | Anger | 2,159 | 665 |
| 2 | Love | 1,304 | 477 |
| 3 | Surprise | 572 | 193 |
| 4 | Fear | 1,937 | 635 |
| 5 | Joy | 5,362 | 1,751 |

## Text Preprocessing Pipeline

User input goes through the same steps implemented in `model_training.ipynb`:

1. Convert text to lowercase
2. Remove punctuation (`string.punctuation`)
3. Remove digits
4. Strip remaining non-alphanumeric characters (`re.sub(r'[^a-zA-Z0-9\s]', '', text)`)
5. Tokenize with NLTK `word_tokenize` and remove English stopwords

## Model Performance

Results recorded in `model_training.ipynb` on the held-out test set (5,280 samples, `test_size=0.33`, `random_state=42`):

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :-: | :-: | :-: |
| MultinomialNB (CountVectorizer) | 76.50% | — | — |
| MultinomialNB (TfidfVectorizer) | 66.10% | — | — |
| **LogisticRegression (`class_weight='balanced'`, `max_iter=1000`)** | **88.26%** | **0.85** | **0.88** |

Per-class metrics for `emotion_model.pkl` (from `model_training.ipynb`):

| Emotion | Precision | Recall | F1-score | Support |
| :--- | :-: | :-: | :-: | :-: |
| Sadness (0) | 0.95 | 0.89 | 0.92 | 1,559 |
| Anger (1) | 0.85 | 0.90 | 0.87 | 665 |
| Love (2) | 0.74 | 0.91 | 0.82 | 477 |
| Surprise (3) | 0.68 | 0.89 | 0.77 | 193 |
| Fear (4) | 0.86 | 0.82 | 0.84 | 635 |
| Joy (5) | 0.93 | 0.89 | 0.91 | 1,751 |

> **Note on vectorizer serialization:** In `model_training.ipynb`, `model_lr` was fit on `x_train_tf` (`TfidfVectorizer`, 88.26% accuracy), while `count_vectorizer.pkl` saved `cv` (`CountVectorizer`, 84.32% accuracy when paired with `emotion_model.pkl`). Both share the exact same 12,145-word vocabulary. `app.py` uses `count_vectorizer.pkl` by default to keep existing model files unchanged, and automatically switches to `tfidf_vectorizer.pkl` if you later export it from the notebook with `joblib.dump(tf, "tfidf_vectorizer.pkl")`.

## Project Structure

```text
.
├── app.py                  # Streamlit web application
├── emotion_model.pkl       # Trained Logistic Regression model (scikit-learn 1.9.0)
├── count_vectorizer.pkl    # Saved CountVectorizer (12,145 vocabulary terms)
├── model_training.ipynb    # Training and evaluation notebook
├── realtrain.txt           # Labeled emotion dataset (16,000 rows, semicolon-separated)
├── requirements.txt        # Deployment dependencies with pinned versions
├── .gitignore              # Excluded cache, venv, and temporary files
└── README.md               # Project documentation
```

## Run Locally

1. Clone the repository and open the folder:
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

   *(If you use Anaconda on Windows without activating the environment, run `C:\Users\gupta\anaconda3\python.exe -m streamlit run app.py`.)*

## Deploy on Streamlit Community Cloud

1. Push this project to a public GitHub repository (ensure `app.py`, `requirements.txt`, `emotion_model.pkl`, and `count_vectorizer.pkl` are committed).
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **Create app** → select your repository, branch (`main`), and main file path (`app.py`).
4. Under **Advanced settings**, choose **Python 3.12 or 3.13** (compatible with `scikit-learn==1.9.0` and `scipy>=1.14`).
5. Click **Deploy** and wait for dependencies and NLTK data to install.

## Compatibility Notes

- Both `emotion_model.pkl` and `count_vectorizer.pkl` were saved with **`scikit-learn 1.9.0`**, so `requirements.txt` pins `scikit-learn==1.9.0` to avoid unpickling warnings or version mismatches on Linux.
- All file paths in `app.py` use `pathlib.Path(__file__).resolve().parent`, so there are no hardcoded Windows paths.
