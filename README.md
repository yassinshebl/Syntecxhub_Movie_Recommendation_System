# Syntecxhub - Movie Recommendation System

This repository contains **Project 1: Movie Recommendation System**, developed as part of the Syntecxhub Machine Learning Internship Program (Week 4 - Final Week).

The project implements a **Content-Based Recommendation Engine** using **TF-IDF Vectorization** and **Cosine Similarity** on enriched metadata (genres and user tags) from the official **MovieLens dataset** (9,742 movies, 100,836 ratings).

---

## 📌 Project Overview
The recommendation system processes movie metadata, extracts feature vectors using TF-IDF, builds a pairwise Cosine Similarity matrix, and predicts top-N similar movie recommendations for any user input title.

### Key Highlights:
1. **Metadata Processing & Cleaning**: Aggregates movie genres and user tags to form weighted feature strings.
2. **Exploratory Data Analysis (EDA)**: Analyzes rating count distributions and top-rated movies.
3. **Content-Based Recommender**: Computes TF-IDF feature matrices and pairwise Cosine Similarity scores.
4. **Qualitative Evaluation**: Evaluates sample queries (*Toy Story*, *The Matrix*, *The Godfather*, *Jurassic Park*) to demonstrate top recommendations.
5. **Model Export & CLI Predictor**: Exports similarity artifacts (`recommender_model.pkl`) and provides a command-line recommendation script (`recommend.py`).

---

## 📊 Dataset Overview
The **MovieLens Latest Small Dataset** consists of:
* `movies.csv`: 9,742 movies (`movieId`, `title`, `genres`)
* `ratings.csv`: 100,836 ratings across 610 users
* `tags.csv`: 3,683 user-assigned metadata tags

---

## 📈 Recommendation Examples

### Query: *Toy Story (1995)*
| Rank | Recommended Movie | Genres | Similarity Score | Avg Rating |
| :---: | :--- | :--- | :---: | :---: |
| 1 | **Antz (1998)** | Adventure \| Animation \| Children \| Comedy \| Fantasy | **100.00%** | 3.23 / 5.0 |
| 2 | **Toy Story 2 (1999)** | Adventure \| Animation \| Children \| Comedy \| Fantasy | **100.00%** | 3.86 / 5.0 |
| 3 | **Monsters, Inc. (2001)** | Adventure \| Animation \| Children \| Comedy \| Fantasy | **100.00%** | 3.87 / 5.0 |
| 4 | **A Bug's Life (1998)** | Adventure \| Animation \| Children \| Comedy \| Fantasy | **100.00%** | 3.51 / 5.0 |
| 5 | **Shrek the Third (2007)** | Adventure \| Animation \| Children \| Comedy \| Fantasy | **100.00%** | 3.02 / 5.0 |

---

## 🚀 How to Run the Project

### 1. Prerequisites
Install required Python packages:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 2. Run the Notebook
Open and run all cells in the Jupyter notebook:
[Movie_Recommendation_System.ipynb](Movie_Recommendation_System.ipynb)

### 3. Run the CLI Recommendation Tool
Find recommendations for any movie title using `recommend.py`:

```bash
python recommend.py -t "Matrix" -n 5
```

**Example Output**:
```text
Note: Exact title 'Matrix' not found. Showing recommendations for 'Matrix, The (1999)':

--- Top 5 Recommendations for 'Matrix, The (1999)' ---
1. Lawnmower Man 2: Beyond Cyberspace (1996)
   Genres: Action|Sci-Fi|Thriller
   Similarity: 70.15% | Avg Rating: 2.5/5.0 (9 ratings)

2. Screamers (1995)
   Genres: Action|Sci-Fi|Thriller
   Similarity: 70.15% | Avg Rating: 3.4/5.0 (15 ratings)

3. Johnny Mnemonic (1995)
   Genres: Action|Sci-Fi|Thriller
   Similarity: 70.15% | Avg Rating: 2.7/5.0 (53 ratings)
```

Or run interactively:
```bash
python recommend.py
```
