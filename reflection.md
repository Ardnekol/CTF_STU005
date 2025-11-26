# Reflection: CTF Challenge Solution

## Methodology

My approach to solving this challenge involved three distinct phases, each building upon the previous one.

**FLAG1** required systematic filtering and pattern matching. I computed the SHA256 hash of my student ID, then filtered the books dataset for suspicious rating patterns (perfect 5.0 ratings with exactly 1234 reviews). By scanning all reviews for my unique hash, I identified the manipulated book "A Storm of Swords" and extracted the flag from its title.

**FLAG2** was straightforward once I located the fake review containing my hash identifier, demonstrating how easily planted evidence can be detected with the right search criteria.

**FLAG3** presented the most interesting challenge. I trained a Random Forest classifier on 5,000 five-star reviews, using heuristic labeling to distinguish suspicious reviews (short + superlative-heavy) from genuine ones (detailed + domain-specific). The key insight was applying SHAP analysis to genuine reviews only, identifying words that authentically reduce suspicion rather than artificially inflate ratings.

The SHAP analysis revealed that domain-specific terms like "story" and contextual phrases like "excellent book" strongly indicate authentic reviews, while isolated superlatives suggest manipulation. This demonstrates how machine learning interpretability techniques can detect subtle differences in review authenticity that simple keyword matching would miss.

## Key Findings

The most valuable lesson was understanding that authentic reviews contain domain-specific language and contextual details, whereas fake reviews rely on generic superlatives and brevity. SHAP's ability to quantify word-level contributions to classification decisions proved essential for identifying these authentic markers systematically rather than through manual inspection.
