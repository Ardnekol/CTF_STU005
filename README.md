# CTF Challenge Solution - STU005

## Overview
This repository contains the solution to the Capture the Flag (CTF) challenge for identifying a manipulated book review in a dataset.

## Approach Summary

### FLAG1: Finding the Manipulated Book
1. **Hash Computation**: Computed SHA256("STU005") → `9A878DC8` (first 8 characters, uppercase)
2. **Candidate Filtering**: Searched for books with `rating_number = 1234` and `average_rating = 5.0`, finding 150 candidates
3. **Review Scanning**: Scanned all reviews to find one containing the hash `9A878DC8`
4. **Book Identification**: Found the book "A Storm of Swords: Part 1 Steel and Snow" (ASIN: 0006479901)
5. **FLAG1 Extraction**: Extracted first 8 non-space characters ("AStormof") and computed SHA256 hash

**FLAG1**: `f22d7451ef3495bbade52075a80f7d4948f63d382cb0e229576c20f08051f284`

### FLAG2: Identifying the Fake Review
Located the fake review containing the hash: "Best book ever 9A878DC8"

**FLAG2**: `FLAG2{9A878DC8}`

### FLAG3: Authenticity Analysis with SHAP
1. **Model Training**:
   - Collected 5,000 5-star reviews as training data
   - Labeled reviews as "suspicious" if they were short (<20 words) AND contained superlatives
   - Trained a Random Forest classifier to distinguish suspicious from genuine reviews

2. **SHAP Analysis**:
   - Applied SHAP (SHapley Additive exPlanations) to 7 genuine reviews from the target book
   - Identified words that reduce suspicion scores (indicate authenticity)
   - Used TreeExplainer for interpretability

3. **Feature Extraction**:
   - Filtered out generic superlatives ("best", "amazing", "perfect", etc.)
   - Identified domain-specific words that indicate genuine reviews
   - Top 3 words: `"excellent book"`, `"story"`, `"long"`

4. **FLAG3 Computation**:
   - Concatenated: "excellent bookstorylong" + "005"
   - Computed SHA256 and took first 10 hex characters

**FLAG3**: `FLAG3{d2be26b0c8}`

## Technical Details

### Dependencies
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- nltk >= 3.8.0
- shap

### Key Techniques
- **Text Vectorization**: TF-IDF with unigrams and bigrams (max_features=500)
- **Classification**: Random Forest with 100 estimators, max_depth=5
- **Interpretability**: SHAP TreeExplainer for feature importance analysis
- **Heuristic Labeling**: Domain-specific rules to identify suspicious patterns

### Model Performance
The classifier successfully distinguished between:
- **Suspicious reviews**: Short, generic, superlative-heavy
- **Genuine reviews**: Detailed, domain-specific language, contextual information

SHAP analysis revealed that domain-specific terms like "story", "characters", and detailed phrases like "excellent book" strongly indicate authentic reviews, while generic superlatives alone suggest manipulation.

## Files
- `solver.py`: Complete solution code with all three steps
- `flags.txt`: All three flags in the required format
- `reflection.md`: Detailed explanation of methodology and findings
- `README.md`: This file

## How to Run
```bash
python solver.py
```

The script will:
1. Load the books.csv and reviews.csv datasets
2. Execute all three challenge steps
3. Output the flags to console and save them to `flags.txt`

## Author
Student ID: STU005
