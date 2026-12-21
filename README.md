# English and Urdu Language Detection Using Natural Language Processing

| Course information | Details |
| --- | --- |
| Course | Natural Language Processing |
| Instructor | Ma’am Mahnoor |
| Student 1 | [Name] · [Roll number] |
| Student 2 | [Name] · [Roll number] |
| Submission | 25 December 2026 |

## Overview

This project classifies user-entered sentences as English or standard written Urdu. Language detection is useful when choosing a dictionary, search index or translation system. The project also shows how raw text becomes a numerical feature vector and how to evaluate a classifier on data excluded from fitting.

The Streamlit dashboard provides a detector with example inputs, score bars and text counts. It also shows seven preprocessing stages, the held-out classification report, a confusion matrix and the corpus distribution. Urdu examples and text previews support right-to-left display.

## Dataset

[dataset.csv](data/dataset.csv) contains 2,000 **synthetic** sentences encoded as UTF-8. The two columns are `text` and `language`, with English and Urdu as the labels. The corpus contains 1,000 sentences per class and uses standard Urdu script.

The corpus was created for this assignment using the included generator. [build_dataset.py](data/build_dataset.py) combines 100 pairs of topic phrases and 50 pairs of sentence templates within five themes. Topics cover education, transport, the environment, home life and community events. Each topic is used with ten templates, including questions, everyday requests, statements, short instructions and longer clauses. No external corpus was used. Pairs share topics and sentence structures, and the Urdu population reflects the vocabulary and phrasing of the authored templates.

During loading, the trainer drops blank or invalid records, rejects unsupported label/script combinations and deduplicates using normalized text. The stratified 80/20 split uses random seed 42 and keeps normalized duplicates out of both splits. The held-out set still shares templates and topics with the training set.

| Language | Corpus | Training | Test |
| --- | ---: | ---: | ---: |
| English | 1,000 | 800 | 200 |
| Urdu | 1,000 | 800 | 200 |
| **Total** | **2,000** | **1,600** | **400** |

Regenerate the shipped CSV with `python data/build_dataset.py`. The small Urdu stopword list in [urdu_stopwords.txt](data/urdu_stopwords.txt) was authored for this project from common Urdu function words. It is intended for demonstrations rather than as a comprehensive Urdu vocabulary.

## How it works

```mermaid
flowchart LR
    A[UTF-8 labelled sentences] --> B[Validate and deduplicate]
    B --> C[Stratified 80/20 split]
    C --> D[Train TF-IDF and Naïve Bayes]
    C --> E[Hold out test sentences]
    D --> F[Save both stages with Joblib]
    F --> G[Score held-out sentences]
    E --> G
    F --> H[Predict new text in Streamlit]
```

1. **Clean.** Decode HTML entities, remove links and HTML tags, and replace punctuation, emoji and digits with boundaries. Preserve alphabetic characters and attached marks.
2. **Normalize.** Apply Unicode NFKC, lowercase English and unify common keyboard variants of Urdu yeh and kaf. Preserve meaningful Urdu characters such as bari yeh.
3. **Tokenize.** Split the cleaned and normalized text into whitespace-delimited words. The displayed word count uses these tokens. The character count uses the original Python string length, including spaces and punctuation.
4. **Demonstrate stopword removal and morphology.** The visualizer applies the NLTK English stopword list or the project’s Urdu list. It shows English Porter stems such as `running → run` and WordNet noun lemmas such as `dogs → dog`. Porter suffix rules and the English WordNet lexicon do not model Urdu morphology. Each demonstration starts from the same normalized tokens.

The classifier uses only cleaning and normalization so the full character patterns and function words remain available to the model.

### TF-IDF and Multinomial Naïve Bayes

Character n-grams are consecutive sequences. For `cat` the bigrams are `ca` and `at`. The vectorizer considers lengths 1 through 4, including sequences across spaces. TF-IDF gives frequent patterns within a sentence weight while reducing the influence of patterns common across the training corpus. The resulting sparse vector stores weights for the patterns present. Short sequences capture script and spelling clues in both languages, including clues within unfamiliar words. The vocabulary and inverse document frequencies are learned only during `pipeline.fit` on the training set. [Scikit-learn feature extraction guide](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting).

Multinomial Naïve Bayes learns which n-gram patterns carry more weight in each class. For a new text, it adds the log prior for each language to the weighted log evidence from those patterns. The class with the highest score wins. The model assumes features are conditionally independent within a class and uses additive smoothing (`alpha=0.1`) to avoid zero estimated probabilities. Overlapping n-grams can reinforce the same evidence, so the reported model confidence can be overconfident. [Scikit-learn Naïve Bayes guide](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes).

### Files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit pages and user interaction |
| `preprocessing.py` | Unicode-aware cleaning and optional NLTK demonstrations |
| `train_model.py` | Dataset validation, splitting and pipeline fitting |
| `predict.py` | Input validation, prediction and confidence |
| `evaluate.py` | Held-out metrics, charts and independent manual checks |
| `data/` | Synthetic CSV, reproducible generator and Urdu stopwords |
| `models/language_pipeline.pkl` | Fitted TF-IDF vectorizer and classifier in one pipeline |
| `results/` | Evaluation JSON and PNG charts |
| `tests/` | Unit checks and a Streamlit workflow test |
| `presentation/` | PowerPoint, slide outline, app screenshots and viva questions |

The stack uses Python, regex, NLTK, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Streamlit and Joblib.

## Run locally

Use Python 3.11 or 3.12. Run commands from the project folder. On Windows, use `py -3.12` in place of `python` when the Python launcher is available and `python` is missing.

```bash
python -m venv .venv
```

In Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. If execution policy prevents activation, run `.\.venv\Scripts\python.exe` in place of `python` in the commands below. On Linux or macOS activate with `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python train_model.py
python evaluate.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

If the environment is activated, `streamlit run app.py` is equivalent. Open `http://localhost:8501`. The project includes a prebuilt model and evaluation artifacts. Retrain and reevaluate after changing the CSV or classifier. Download the NLTK data to enable all visualizer stages and the detector’s English vocabulary check. Without WordNet, the detector uses its built-in clues. Only load Joblib files from trusted sources.

### Google Colab training

Upload the project folder as an archive or clone your repository, then use Colab’s `%cd` to enter the directory containing `train_model.py`.

```python
%pip install -r requirements.txt
!python train_model.py
!python evaluate.py
```

Download `models/language_pipeline.pkl` and the `results/` files before the runtime resets. The app itself is intended to run locally.

## Measured results

The saved classifier correctly classified **400 of 400** held-out synthetic examples. Accuracy, macro precision, macro recall and macro F1 were **100%**. Each class had 200 correctly classified examples and zero off-diagonal errors. Macro averaging gives English and Urdu equal weight. These results describe this split of the synthetic corpus. The scripts are visually distinct, and the generator’s templates recur across both partitions.

- [Computed metrics and individual manual checks](results/metrics.json)
- [Confusion matrix](results/confusion_matrix.png)
- [Dataset distribution](results/dataset_distribution.png)

With WordNet installed, the current detector matched **13 of 13** hand-written checks. These include two cases that failed before the scope rules were revised. Each example was checked against normalized text in the full dataset before scoring. The expected warning for ambiguous text is recorded as “Abstain.”

| Input | Expected | Observed |
| --- | --- | --- |
| The children were building a cardboard spaceship in the garage. | English | English |
| <span dir="rtl" lang="ur">بچے بارش رکنے کے بعد میدان میں کھیلنے گئے۔</span> | Urdu | Urdu |
| Aap kal kahaan ja rahe hain? | Abstain | Roman Urdu warning |
| We stayed home کیونکہ بارش ہو رہی تھی۔ | Abstain | Mixed-script warning |
| Le concert commence at huit heures. | Abstain | Possible mixed or unsupported Latin-script language warning |
| Bright stars shimmer above silent mountains. | English | English |

The first four held-out metrics evaluate the binary classifier on valid labelled samples. The independent checks exercise the full app prediction path, including rejection rules. See [evaluate.py](evaluate.py) for the authored inputs and procedure.

## Limitations and future work

- The model supports English and standard Urdu script. Roman Urdu, code-switching and other languages are outside its training scope. WordNet and small lists of lexical clues help screen Latin-script inputs. Shared vocabulary in other languages can still fool the checks, and valid sentences with unusual vocabulary can receive a warning.
- The detector warns about blank, symbolic and very short input. The app accepts up to 20,000 characters. Confidence measures the model’s preference within its two classes and is uncalibrated.
- A stronger evaluation would hold out whole template groups and use independent, appropriately licensed natural sentences. Add matched-script distractors, report rejection coverage and error rates on ambiguous inputs, and validate confidence thresholds on a separate validation set.
- Broader Urdu vocabulary, regional phrasing and a native Urdu morphology module would make the language demonstrations more representative.

## GitHub setup

Create an empty GitHub repository, then run these commands from the project directory. Replace the example destination with your GitHub repository URL.

```bash
git init
git add .
git commit -m "Add English and Urdu language detection project"
git branch -M main
git remote add origin https://github.com/YOUR-USER/language-detection.git
git push -u origin main
```

Fill in both students’ names and roll numbers in this README and the presentation before submitting. Rehearse with the [viva questions](presentation/viva_questions.md) and use the [slide outline](presentation/presentation_content.md) for speaking notes.

## References

- Manning, C. D., Raghavan, P., and Schütze, H. `Introduction to Information Retrieval`, TF-IDF weighting. [Stanford online edition](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html)
- Scikit-learn. [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting) and [Multinomial Naïve Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes)
- NLTK. [PorterStemmer](https://www.nltk.org/api/nltk.stem.porter.html) and [WordNet](https://www.nltk.org/howto/wordnet.html)
- Unicode Consortium. [Unicode Normalization Forms](https://unicode.org/reports/tr15/)
- Streamlit. [Developer documentation](https://docs.streamlit.io/) and [app testing](https://docs.streamlit.io/develop/api-reference/app-testing)
#   L a n g u a g e - D e t e c t o r  
 #   L a n g u a g e - D e t e c t o r  
 #   L a n g u a g e - D e t e c t o r  
 