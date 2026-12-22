# English & Urdu Language Detector

English & Urdu Language Lab is an interactive Streamlit app that identifies whether a sentence is written in English or standard Urdu script. It also shows how the text is processed and how the classifier performed on its test data.

[Open the live app](https://faaizo5-language-detector-app-5s55rq.streamlit.app/)

## Features

### Overview

The overview introduces natural language processing, explains where language detection is useful, and links directly to the detector.

### Language Detector

- **Type or paste text.** Enter a sentence or paragraph up to 20,000 characters, or load a built-in English or Urdu example. Urdu text is displayed right to left.
- **Read the prediction.** Select **Detect Language** to see the predicted language, model scores for English and Urdu, the cleaned word count, and the original character count. **Clear Text** resets the input and prediction.
- **Get feedback on unsupported input.** The detector warns about blank, very short, or symbol-only inputs and flags mixed scripts, likely Roman Urdu, and text with insufficient evidence for either supported language.

### NLP Visualizer

Choose a built-in example, reuse text from the detector, or enter custom text. The visualizer shows seven views of the same input.

| View | What it shows |
| --- | --- |
| Original | The text as entered. |
| Cleaned | Text after links and HTML tags are removed and digits, punctuation, and symbols are treated as word boundaries. |
| Normalized | Unicode-normalized text with lowercase English and common Urdu keyboard variants unified. |
| Tokenized | Individual words split on whitespace. |
| Stopwords removed | The words left after filtering common English or Urdu words. |
| Stemmed | English word stems, such as **running** becoming **run**, using the Porter stemmer. |
| Lemmatized | English noun base forms, such as **dogs** becoming **dog**, using WordNet. |

The final two views are available for English. The classifier uses the cleaned and normalized text, while the other views demonstrate additional preprocessing techniques.

### Model Performance

- **Test metrics.** View accuracy, macro precision, macro recall, and macro F1.
- **Charts.** The confusion matrix shows correct and incorrect predictions by language. The dataset distribution chart compares training and test counts for English and Urdu.
- **Classification report.** Compare precision, recall, F1, and sample counts by language.
- **Manual checks.** Compare expected and observed results for handwritten examples, including ambiguous or unsupported inputs that should trigger a warning.

## How the model works

The app represents each cleaned sentence using TF-IDF weights for character sequences one to four characters long. A Multinomial Naïve Bayes classifier uses those patterns to score English and Urdu. The confidence shown in the app reflects the model’s preference between the two languages and can be overconfident.

The [dataset](data/dataset.csv) contains 2,000 synthetic sentences, evenly divided between English and Urdu. The model was trained on 1,600 sentences and correctly classified all 400 held-out sentences. The train and test sets share sentence templates, so those results describe the synthetic test split. [View the evaluation results](results/metrics.json)
