# SmartBank AI — Project Documentation

## 1. Introduction

SmartBank AI is an NLP-based educational prototype for understanding customer-support messages related to banking. A customer writes a message in English, and the system predicts the banking intent represented by that message. The application also demonstrates a rule-based, frame-oriented conversation that collects missing details for selected types of requests.

The project has two main deliverables:
1. An NLP experimentation and model-training notebook (`NLLP.ipynb`).
2. A Streamlit application (`streamlit.py`) that loads saved assets and exposes the classifier through a user interface.

## 2. Problem Statement

Banking customers may describe the same issue using different words and sentence structures. A customer-support system must identify the underlying request rather than rely only on exact keyword matching. After identifying the request, a support workflow may need additional details before a human agent can investigate it.

This project addresses the problem by:
- Mapping customer messages to one of 77 predefined banking intents.
- Comparing lexical and semantic text representations.
- Presenting the prediction and confidence to the user.
- Collecting required information for a limited set of intents through a conversational frame.

## 3. Objectives

- Explore and prepare the BANKING77 text dataset.
- Normalize text while preserving useful language information.
- Compare TF-IDF-based classifiers with a Sentence-BERT representation.
- Select a model based on validation Macro-F1.
- Evaluate the selected model on the official test set.
- Save model artifacts and metadata for application use.
- Build an interactive Streamlit demonstration.

## 4. Dataset Description

The notebook uses BANKING77 from PolyAI. It loads the official `train.csv` and `test.csv` files and renames the `category` column to `intent`.

The notebook audits:
- Missing text values.
- Missing intent labels.
- Empty text rows.
- Duplicate text values.
- Number of distinct intents.

Rows with missing text or labels and rows containing empty text are removed. The notebook also examines duplicate texts, conflicting labels, train/test text overlap, and changes introduced by normalization.

The official test set is held out from validation-based model selection and used for the final reported evaluation.

Dataset source: https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data

## 5. Text Preprocessing

The project's `normalize_text` function performs the following operations:
1. Converts text to Unicode NFKC form.
2. Decodes HTML entities.
3. Removes HTML tags.
4. Replaces email addresses with `EMAIL`.
5. Replaces web addresses with `URL`.
6. Replaces phone numbers with `PHONE`.
7. Collapses repeated whitespace and trims the result.

The notebook additionally compares original text, minimal normalization, full stop-word removal, stop-word removal that preserves negation and question words, and Porter stemming. These are experimental alternatives; the project does not assume that aggressive preprocessing is always beneficial.

## 6. Experimental Design

### 6.1 Data splitting
A `StratifiedGroupKFold` splitter is used to create a training and validation partition from the official training data. Grouping by raw query text helps prevent identical text examples from appearing on both sides of the validation split. The official test data remains untouched during model selection.

### 6.2 TF-IDF models
The notebook compares:
- TF-IDF + Logistic Regression.
- TF-IDF + Complement Naive Bayes.
- TF-IDF + Calibrated LinearSVC.

The vectorizer uses unigrams and bigrams, minimum and maximum document-frequency limits, sublinear term frequency, Unicode accent stripping, and a maximum feature count.

### 6.3 Sentence-BERT model
The notebook uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` encoder to transform each query into a dense sentence embedding. A Logistic Regression classifier is trained on the embeddings.

### 6.4 Model selection
Candidate models are compared using validation Accuracy, Macro-F1, Weighted-F1, and execution time. The selected model in the supplied notebook is Sentence-BERT + Logistic Regression, selected according to validation Macro-F1.

## 7. Evaluation

The saved model card records these official test results:

| Metric | Value |
|---|---:|
| Accuracy | 0.9321 |
| Macro Precision | 0.9344 |
| Macro Recall | 0.9321 |
| Macro-F1 | 0.9318 |
| Weighted-F1 | 0.9318 |

The notebook also generates a classification report, examines frequent validation confusions, reviews misclassified examples, and inspects per-intent test performance.

Macro-F1 gives each intent equal weight, while Weighted-F1 accounts for the number of examples in each intent. Reporting both is useful when classes have different sample counts.

## 8. System Architecture

```text
Customer message
      |
      v
Text normalization
      |
      v
Selected text representation
(Sentence-BERT embeddings in the saved selected run)
      |
      v
Logistic Regression classifier
      |
      v
Predicted intent + confidence
      |
      +------------------------------+
      |                              |
      v                              v
Chatbot workflow                Query analysis
      |                              |
Configured frame?             Top alternative intents
      |                       Similar training examples
      v                       Confidence threshold
Collect missing slots
      |
      v
Request summary / handoff message
```

## 9. Streamlit Application Details

### 9.1 Asset loading
The application reads `model_card.json`, loads the sentence encoder, loads the classifier selected by the model card, reads `training_examples.csv`, loads `train_embeddings.npy`, and builds a cosine-distance nearest-neighbor index.

The selected classifier is chosen from the model-card metadata:
- If the selected model name begins with `Sentence-BERT`, load `intent_classifier.joblib`.
- Otherwise, load `intent_pipeline.joblib`.

### 9.2 Chatbot workflow
The chatbot maintains a state containing the current intent and collected slots. It:
1. Predicts an intent when a new request arrives.
2. Rejects low-confidence predictions below 0.45 with a request to rephrase.
3. Transfers intents without a configured frame to a human-agent message.
4. Asks for the next missing slot for supported frames.
5. Validates slot answers using regular expressions.
6. Supports cancellation using the word `cancel`.
7. Returns a summary when all required slots are collected.

The supplied app defines frames for:
- Lost or stolen card: last four digits, date, and last-use location.
- Transfer not received by recipient: amount, date, and recipient.
- Declined card payment: amount, merchant, and country.
- Unrecognized card payment: amount, date, and merchant.

### 9.3 Analyze query workflow
The user enters a query and selects a human-review confidence threshold. The app displays:
- Predicted intent.
- Confidence percentage.
- A warning when confidence is below the selected threshold.
- Up to five alternative intents and their probabilities.
- Five similar training examples ranked using cosine similarity.

## 10. Main Technologies

| Technology | Role |
|---|---|
| Python | Main programming language |
| Pandas / NumPy | Data handling and numerical operations |
| NLTK | Stop-word and stemming experiments |
| scikit-learn | Vectorization, classifiers, splitting, and evaluation |
| Sentence-Transformers | Sentence embeddings |
| Matplotlib | Experimental plots |
| Joblib | Model serialization |
| Streamlit | Interactive application |

## 11. Reproducibility and Required Assets

The notebook sets `PROJECT_DIR = Path("smartbank_ai")` and writes the application assets into that folder. Place `streamlit.py` inside `smartbank_ai/` beside those generated assets. The application expects the following files relative to `streamlit.py`:
- `text_preprocessing.py`
- `model_card.json`
- `training_examples.csv`
- `models/sentence_encoder/`
- `models/train_embeddings.npy`
- `models/intent_classifier.joblib` or `models/intent_pipeline.joblib`, depending on the selected model.

The notebook creates the model card and supporting artifacts during its save/export stage. Do not upload only the notebook and Streamlit script if you expect the application to run: the saved assets are required too.

## 12. Limitations and Responsible Use

- The system supports English queries and the fixed BANKING77 intent set.
- The classifier does not by itself prove that an issue occurred or determine the correct banking action.
- The chatbot has dedicated collection frames for only four intents in the supplied application.
- Low confidence should lead to human review; high confidence should still be verified.
- Similar examples are not authoritative instructions.
- No real bank connection, account lookup, transfer, card blocking, or transaction execution is implemented.
- The demo should not collect real credentials, PINs, OTPs, full card numbers, or other sensitive data.

## 13. Future Work

- Expand and test dialogue frames across more intents.
- Add a robust out-of-scope classifier or rejection mechanism.
- Calibrate prediction probabilities and validate the review threshold.
- Add unit and integration tests.
- Add multilingual data and evaluate language-specific performance.
- Add secure deployment, logging, monitoring, and privacy controls.

## 14. Conclusion

SmartBank AI demonstrates an end-to-end NLP workflow, from dataset auditing and text normalization to model comparison, held-out evaluation, artifact export, and an interactive application. The selected Sentence-BERT + Logistic Regression model achieved 93.21% accuracy and 0.9318 Macro-F1 on the official test set in the supplied notebook. The application illustrates how intent predictions can support a structured customer-service conversation, while retaining the need for human verification.
