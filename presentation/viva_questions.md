# Viva preparation

## NLP and language detection

1. **What is NLP?** Natural Language Processing is the field concerned with computational methods for working with human language.
2. **What is language detection?** It predicts which language a text is written in. Here the two labels are English and Urdu.
3. **Is this supervised learning?** Yes. Before fitting the model, each training sentence already has a language label.
4. **Why does script help?** English uses Latin letters and standard Urdu uses a Perso-Arabic alphabet. The model can learn patterns specific to each script.
5. **Why are scripts insufficient for general language detection?** Languages can share a script. Latin letters appear in English and French, for example, while several languages use Arabic-script letters.

## Preprocessing

6. **What does cleaning remove?** The cleaner drops URLs and HTML tags. Digits, emoji and most punctuation turn into boundaries between word tokens.
7. **What is normalization?** It gives equivalent or common variant forms a consistent representation. We use Unicode NFKC, lowercase English and unify two frequent Urdu keyboard variants.
8. **What is tokenization?** It splits text into units. The visualizer splits normalized text on whitespace to show word tokens.
9. **What are stopwords?** They are high-frequency function words such as “the” in English and “اور” in Urdu. The visualizer uses an NLTK list for English and an authored list for Urdu.
10. **What is stemming?** It reduces words to a stem using rules. PorterStemmer turns “running” into “run” and can also produce stems that are not dictionary words.
11. **What is lemmatization?** It finds a base form through lexical and grammatical information. The noun demonstration changes “dogs” to “dog.”
12. **Why does the demo use noun lemmatization?** The demo supplies WordNet’s noun part of speech to keep the code short. Verb inflections usually require a verb tag.
13. **Why does Urdu need different morphology tools?** English stems and lemmas depend on English suffix patterns and an English lexicon. Urdu has different inflections and needs its own rules and lexical resources.
14. **Why keep stopwords and inflections for detection?** Function words and endings provide useful spelling and script evidence. Removing them can reduce the n-grams the model learns.

## Features and classification

15. **What is a character n-gram?** It is a consecutive sequence of n characters. The string “text” has bigrams “te,” “ex” and “xt.”
16. **What does TF-IDF stand for?** Term frequency–inverse document frequency. It combines how often a feature appears in a sentence with how common it is across training sentences.
17. **What is a sparse feature vector?** It stores values for features that occur and avoids storing every zero explicitly. Most of the vocabulary is absent from any one sentence.
18. **Why use n-grams of lengths one through four?** Single characters capture script. Longer patterns capture letter sequences, endings and some word-boundary evidence.
19. **Why fit TF-IDF only on training text?** A vectorizer learns its vocabulary and inverse document frequencies. Fitting it on the test set leaks information into training.
20. **How does Multinomial Naïve Bayes pick a class?** It combines a class prior with the weight of each feature and its learned association with that class. It selects the class with the higher score.
21. **What does “naïve” mean?** The method treats features as conditionally independent given the class. Overlapping n-grams clearly share characters, so this is a useful simplification.
22. **What does smoothing do?** It adds a small pseudo-count during learning, avoiding zero estimated probability for a feature unseen in one class.
23. **What is classification confidence?** It is the highest predicted class score. It can be high on the wrong language because the model has two classes and its scores are uncalibrated.

## Experiment and implementation

24. **What is the distinction between training and testing?** The training set teaches the model. The test set estimates performance after all model components have been fitted.
25. **Why use a stratified split and fixed seed?** Stratification preserves class proportions. The seed makes the random split repeatable from the same data and environment.
26. **How do we avoid duplicate rows in both splits?** The loader creates a normalized copy of each sentence, removes duplicate normalized strings, then splits the dataset.
27. **What is accuracy?** It is the number of correct predictions divided by the total number evaluated.
28. **What are precision and recall?** Precision asks how many predictions of a class were correct. Recall asks how many actual examples of that class the model found.
29. **What is F1-score?** It is the harmonic mean of precision and recall. It is high only when both are high.
30. **What is macro averaging?** It computes each class’s metric independently and gives the classes equal weight.
31. **How do you read the confusion matrix?** Each row is an actual language and each column is a predicted language. Diagonal cells are correct and other cells are errors.
32. **How is the fitted model saved?** Joblib serializes the fitted scikit-learn Pipeline, including the TF-IDF vocabulary, weights and classifier parameters.
33. **Which file handles warnings and which file calculates scores?** `predict.py` handles scope warnings and calls the fitted vectorizer and classifier. `evaluate.py` calculates metrics and writes the result files.
34. **Why did hold-out metrics and manual checks differ?** The hold-out contains only English and Urdu from shared synthetic templates. Manual cases challenge the full detector, including same-script distractors and valid sentences missing the heuristic clues.
35. **Can the model detect Roman Urdu or Hindi?** Those languages or representations are outside its training scope. The app warns when cues suggest Roman Urdu or an unsupported script, but same-script inputs can evade its heuristics.
36. **How could you improve the project?** Collect independently written English and Urdu, hold out template families, collect distractors that share scripts, and validate rejection rules and score calibration separately.

## Rehearsal

One student can explain how a typed sentence becomes n-gram weights and then a class score. The other can explain how the split and confusion matrix were built, then demonstrate a correct prediction and an ambiguous input. Swap roles and explain both parts without reading the definitions.
