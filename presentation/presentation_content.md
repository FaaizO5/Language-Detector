# Presentation outline and speaking notes

## 1. Title Page

**English and Urdu Language Detection Using Natural Language Processing**  
Course · Natural Language Processing  
Instructor · Ma’am Mahnoor  
Student 1 · [Name and roll number]  
Student 2 · [Name and roll number]  
25 December 2026

## 2. Introduction to NLP

NLP uses computational methods to work with human language. This project covers a small supervised task that can help route text into language-specific search, translation or spelling tools. Distinguish the input text, feature vector and predicted label.

## 3. Introduction to Language Detection

Language detection assigns a language label to a text sample. Show “Where is the library?” and “لائبریری کہاں ہے؟” to introduce Latin and standard Urdu writing. Mention that shared scripts make detection across many languages more challenging.

## 4. Problem Statement

Given one text sample, predict English or Urdu when the detector finds enough evidence. Blank input, a short fragment or a mixed-script sentence may need a warning. Roman Urdu and unsupported languages are outside the model’s scope.

## 5. Project Objectives

- Prepare a balanced corpus and a reproducible split.
- Show how cleaning and normalization prepare text for numerical representation.
- Fit a small classifier and evaluate it on held-out data.
- Display both class scores, confidence and clear handling of ambiguous input.

## 6. Dataset Description

The project-generated UTF-8 CSV contains 1,000 English and 1,000 standard Urdu sentences. The generator combines 100 bilingual topic pairs and 50 template pairs grouped into five themes. It includes questions, requests and statements. Explain normalized deduplication, the stratified 80/20 split with seed 42, and the recurring templates across splits. Show the actual [dataset distribution chart](../results/dataset_distribution.png).

## 7. System Architecture

Show the diagram from dataset validation to the stratified split. Training data fits the character TF-IDF vectorizer and Naïve Bayes classifier, which are saved as one Joblib pipeline. Test data goes through the fitted pipeline. The app loads the saved pipeline to score new validated text.

## 8. NLP Preprocessing Techniques

Explain link and tag removal, whitespace handling, lowercasing and Urdu Unicode normalization. Tokenize the normalized text. Demonstrate removal of English or Urdu stopwords, then show English stemming with “running” and noun lemmatization with “dogs.” Explain why the final classifier preserves character patterns and function words. Urdu needs dedicated morphology tools.

## 9. TF-IDF Feature Extraction

For “cat,” show the unigrams c, a, t, the bigrams ca and at, and the trigram cat. The model uses lengths 1 through 4. Explain that TF-IDF increases weight for a pattern that appears often in a text and decreases weight for patterns common across training sentences. A sparse vector stores the weights and can represent words absent from the training corpus through known subword sequences.

## 10. Naïve Bayes Classification Algorithm

For each language, start with its prior and add weighted evidence from its learned character patterns. Explain the conditional-independence assumption and additive smoothing. The model assigns the class with the larger score. A high score may still accompany a wrong prediction.

## 11. System Implementation

Show the training-only call `pipeline.fit(train["text"], train["language"])` and the held-out call `pipeline.predict(test["text"])`. Explain where each of the five Python modules fits. Mention that Joblib saves the vectorizer and classifier together.

## 12. Application Interface and Screenshots

Show the [running detector](screenshots/detector.png) on an Urdu sentence. Point out the right-to-left input, example buttons, predicted language, two score bars and text counts. The [visualizer](screenshots/visualizer.png) shows the optional NLP demonstrations and the [performance page](screenshots/performance.png) shows measured results. For the live demo, clear the input and submit a mixed-script sentence to show the warning.

## 13. Results and Model Evaluation

The held-out set contains 400 synthetic sentences. Accuracy, macro precision, macro recall and macro F1 were all 100%. Show the [actual confusion matrix](../results/confusion_matrix.png), which has 200 correct predictions for each class. The separate application check matched 11 of 13 expectations. “Le concert commence at huit heures.” was accepted as English, and “Bright stars shimmer above silent mountains.” was rejected. Use these cases to explain what the in-corpus results measure. [Evaluation JSON](../results/metrics.json)

## 14. Limitations, Future Improvements, and Conclusion

The project demonstrates an end-to-end NLP pipeline for two distinct scripts with a small synthetic corpus. Related scripts, mixed languages and romanization can evade the input rules. Test next on independently written samples, hold out template families, include same-script distractors and validate abstention thresholds.

## 15. References

- [Scikit-learn feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [Scikit-learn Multinomial Naïve Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes)
- [NLTK PorterStemmer](https://www.nltk.org/api/nltk.stem.porter.html) and [NLTK WordNet](https://www.nltk.org/howto/wordnet.html)
- [Unicode Standard Annex #15](https://unicode.org/reports/tr15/)
- [Stanford Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html)
- [Streamlit documentation](https://docs.streamlit.io/)
