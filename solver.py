
import pandas as pd
import numpy as np
import hashlib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import shap
import warnings
warnings.filterwarnings('ignore')

# Student ID
STUDENT_ID = "STU005"
NUMERIC_ID = "005"

# Data paths
BOOKS_PATH = '../books.csv'
REVIEWS_PATH = '../reviews.csv'

def compute_hash(text, length=8):
    """Compute SHA256 hash and return first `length` characters"""
    return hashlib.sha256(text.encode()).hexdigest()[:length].upper()

def find_flag1():
   
    print("\nSTEP 1: Finding FLAG1")
    
    # Compute my hash
    my_hash = compute_hash(STUDENT_ID, 8)
    print(f"Student ID: {STUDENT_ID}")
    print(f"Hash (first 8 chars): {my_hash}")
    
    # Load data
    books_df = pd.read_csv(BOOKS_PATH)
    reviews_df = pd.read_csv(REVIEWS_PATH)
    
    # Find candidate books
    candidate_books = books_df[
        (books_df['rating_number'] == 1234) & 
        (books_df['average_rating'] == 5.0)
    ]
    print(f"\nCandidate books (rating_number=1234, avg_rating=5.0): {len(candidate_books)}")
    
    # Find review containing the hash
    matching_review = reviews_df[
        reviews_df['text'].str.contains(my_hash, case=False, na=False)
    ]
    
    if len(matching_review) == 0:
        print("ERROR: No matching review found!")
        return None, None, None
    
    print(f"\nFound matching review!")
    print(f"Review text: {matching_review.iloc[0]['text']}")
    
    # Get book details
    asin = matching_review.iloc[0]['asin']
    book = books_df[books_df['parent_asin'] == asin]
    
    if len(book) == 0:
        print("ERROR: Book not found!")
        return None, None, None
    
    title = book.iloc[0]['title']
    print(f"\nBook title: {title}")
    print(f"Rating number: {book.iloc[0]['rating_number']}")
    print(f"Average rating: {book.iloc[0]['average_rating']}")
    
    # Extract first 8 non-space characters
    first_8_chars = ''.join(title.split())[:8]
    print(f"First 8 non-space chars: '{first_8_chars}'")
    
    # Compute FLAG1
    flag1 = hashlib.sha256(first_8_chars.encode()).hexdigest()
    print(f"\nFLAG1 = {flag1}")
    
    return my_hash, asin, flag1

def find_flag2(my_hash):

    print("\nSTEP 2: Finding FLAG2")
    
    flag2 = f"FLAG2{{{my_hash}}}"
    print(f"FLAG2 = {flag2}")
    
    return flag2

def find_flag3(book_asin, my_hash):
    
    print("\nSTEP 3: Finding FLAG3")
    
    # Load data
    reviews_df = pd.read_csv(REVIEWS_PATH)
    
    # Get all reviews for the book
    book_reviews = reviews_df[
        (reviews_df['asin'] == book_asin) | 
        (reviews_df['parent_asin'] == book_asin)
    ].copy()
    book_reviews = book_reviews[book_reviews['text'].notna()].reset_index(drop=True)
    print(f"Total reviews for the book: {len(book_reviews)}")
    
    # Get training data (5-star reviews from all books)
    # Use more data for better training
    all_5star = reviews_df[reviews_df['rating'] == 5.0].copy()
    all_5star = all_5star[all_5star['text'].notna()].head(10000)  # Increased from 5000 to 10000
    
    # Define suspicious review heuristic
    # Suspicious: short (<20 words) + superlatives
    superlatives = ['best', 'amazing', 'perfect', 'excellent', 'fantastic', 
                   'incredible', 'awesome', 'wonderful', 'greatest']
    
    def is_suspicious(text):
        if pd.isna(text):
            return 0
        text_lower = text.lower()
        word_count = len(text.split())
        has_superlatives = any(s in text_lower for s in superlatives)
        if word_count < 20 and has_superlatives:
            return 1
        return 0
    
    all_5star['suspicious'] = all_5star['text'].apply(is_suspicious)
    print(f"Training data: {len(all_5star)} reviews")
    print(f"  Suspicious: {all_5star['suspicious'].sum()}")
    print(f"  Genuine: {(1 - all_5star['suspicious']).sum()}")
    
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(all_5star['text'])
    y_train = all_5star['suspicious']
    

    model = RandomForestClassifier(
        n_estimators=200,          
        max_depth=8,               
        min_samples_split=10,     
        min_samples_leaf=4,        
        max_features='sqrt',       
        bootstrap=True,            
        oob_score=True,           
        class_weight='balanced',   
        random_state=42,
        n_jobs=-1                  
    )
    model.fit(X_train, y_train)
    

    genuine_reviews = book_reviews[
        ~book_reviews['text'].str.contains(my_hash, case=False, na=False)
    ]
    print(f"\n reviews for SHAP analysis: {len(genuine_reviews)}")
    
    # Transform genuine reviews
    X_genuine_dense = vectorizer.transform(genuine_reviews['text']).toarray()
    
    # SHAP analysis
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_genuine_dense)
    
    feature_names = vectorizer.get_feature_names_out()
    
    mean_shap_suspicious = np.mean(shap_values[:, :, 1], axis=0)
    
    # Sort words by SHAP value (ascending = most negative first)
    word_shap = list(zip(feature_names, mean_shap_suspicious))
    word_shap_sorted = sorted(word_shap, key=lambda x: x[1])
    
    print("\nTop 20 words that REDUCE suspicion:")
    for i, (word, shap_val) in enumerate(word_shap_sorted[:20]):
        print(f"  {i+1}. '{word}': {shap_val:.6f}")
    
    # Filter out generic superlatives and stopwords
    exclude_words = superlatives + ['br', 'just', 'condition', 've', 'time', 
                                    'book', 'books', 'read']
    filtered_words = [
        (w, s) for w, s in word_shap_sorted 
        if w not in exclude_words and not w.startswith('br')
    ]
    
    print("\nTop 3 domain-specific words (after filtering):")
    top3_words = [word for word, _ in filtered_words[:3]]
    for i, word in enumerate(top3_words):
        print(f"  {i+1}. '{word}'")
    
    # Compute FLAG3
    concat_string = ''.join(top3_words) + NUMERIC_ID
    print(f"\nConcatenated string: '{concat_string}'")
    
    flag3_hash = hashlib.sha256(concat_string.encode()).hexdigest()[:10]
    flag3 = f"FLAG3{{{flag3_hash}}}"
    print(f"FLAG3 = {flag3}")
    
    return flag3

def main():
   
    print("CTF CHALLENGE SOLVER - STU005")
    
    my_hash, book_asin, flag1 = find_flag1()
    
    if flag1 is None:
        print("\nERROR: Could not solve FLAG1. Exiting.")
        return
    
    flag2 = find_flag2(my_hash)
    
    flag3 = find_flag3(book_asin, my_hash)
    
    print("\nSUMMARY - ALL FLAGS")
    print(f"FLAG1 = {flag1}")
    print(f"FLAG2 = {flag2}")
    print(f"FLAG3 = {flag3}")
    
    # Save to file
    with open('flags.txt', 'w') as f:
        f.write(f"FLAG1 = {flag1}\n")
        f.write(f"FLAG2 = {flag2}\n")
        f.write(f"FLAG3 = {flag3}\n")
    
    print("\nFlags saved to 'flags.txt'")

if __name__ == "__main__":
    main()
