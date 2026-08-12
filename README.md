# 🛡️ SpamShield AI

### Intelligent Spam Email Classification System

SpamShield AI is a machine learning-based email classification system that detects whether an email is **Spam** or **Ham (Legitimate)**.

The project uses **TF-IDF text vectorization** and compares multiple machine learning algorithms, including **Multinomial Naive Bayes, Logistic Regression, and K-Nearest Neighbors (KNN)**.

The best-performing model, **Multinomial Naive Bayes**, achieved **97.97% test accuracy** on the held-out test dataset.

---

## 🚀 Features

* 📧 Classifies emails as **Spam** or **Ham**
* 🤖 Machine learning-based prediction
* 🔤 TF-IDF text feature extraction
* 🧠 Compares multiple ML models
* 📊 Model performance evaluation
* 🎯 Displays prediction probability
* 📏 Shows email statistics such as word and character count
* 🔎 Identifies potentially suspicious keywords
* 🖥️ Interactive Streamlit web interface
* ⚡ Real-time email classification

---

## 🧠 Machine Learning Pipeline

The project follows this pipeline:

```text
Email Dataset
     ↓
Data Cleaning
     ↓
Remove Duplicates
     ↓
Feature Engineering
     ↓
Train/Test Split
     ↓
TF-IDF Vectorization
     ↓
Model Training
     ↓
Hyperparameter Tuning
     ↓
Model Evaluation
     ↓
Best Model Selection
     ↓
Streamlit Web Application
```

---

## 📊 Model Performance

Three machine learning algorithms were evaluated:

| Model                   | Purpose                         |
| ----------------------- | ------------------------------- |
| Multinomial Naive Bayes | Text classification             |
| Logistic Regression     | Binary classification           |
| KNN                     | Similarity-based classification |

### Best Model

**Multinomial Naive Bayes**

**Test Accuracy: 97.97%**

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

> Note: 97.97% is the model's accuracy on the held-out test dataset. It is not the prediction probability for an individual email.

---

## 🔤 TF-IDF Feature Extraction

Raw email text cannot be directly given to most machine learning models.

Therefore, the project converts email text into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

The vectorizer uses:

```python
TfidfVectorizer(
    stop_words="english",
    max_features=500,
    ngram_range=(1, 2)
)
```

### Configuration

| Parameter        | Value              |
| ---------------- | ------------------ |
| Stop Words       | English            |
| Maximum Features | 500                |
| N-gram Range     | 1–2                |
| Features         | Unigrams + Bigrams |

For example:

```text
"Congratulations you won a prize"
```

is converted into numerical TF-IDF features that the machine learning model can understand.

---

## 🤖 Models Used

### 1. Multinomial Naive Bayes

Naive Bayes is particularly suitable for text classification problems because it works effectively with word-frequency-based features.

It was the **best-performing model** in this project.

### 2. Logistic Regression

Logistic Regression was used as another binary classification model and evaluated against Naive Bayes.

### 3. K-Nearest Neighbors

KNN was included as a similarity-based baseline model.

---

## ⚙️ Hyperparameter Tuning

The models were optimized using cross-validation.

Example:

```python
RandomizedSearchCV(
    estimator=model,
    param_distributions=params,
    cv=5,
    scoring="f1",
    n_jobs=-1
)
```

The optimization focused on **F1-score**, which is useful for spam classification because the dataset may have an imbalance between Spam and Ham emails.

---

## 🖥️ Streamlit Application

The trained model is integrated into an interactive Streamlit application.

Users can:

1. Enter an email.
2. Click **Analyze Email**.
3. Get a Spam/Ham prediction.
4. View spam and ham probabilities.
5. Check email statistics.
6. View potentially suspicious keywords.
7. See the model's test accuracy.

Example:

```text
📧 Email
      ↓
🔤 TF-IDF
      ↓
🧠 Multinomial Naive Bayes
      ↓
🚨 SPAM / ✅ HAM
```

---

## 📁 Project Structure

```text
SpamShield-AI/
│
├── app.py
│
├── spam_model.pkl
│
├── tfidf.pkl
│
├── email.csv
│
└── README.md
```

### Files

| File             | Description                    |
| ---------------- | ------------------------------ |
| `app.py`         | Streamlit application          |
| `spam_model.pkl` | Trained machine learning model |
| `tfidf.pkl`      | Trained TF-IDF vectorizer      |
| `email.csv`      | Email dataset                  |
| `README.md`      | Project documentation          |

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Machine Learning

* Scikit-Learn
* Multinomial Naive Bayes
* Logistic Regression
* KNN

### Data Processing

* Pandas
* NumPy

### Natural Language Processing

* TF-IDF Vectorization

### Visualization

* Matplotlib
* Seaborn

### Web Application

* Streamlit

---

## 📦 Installation

Clone the repository:

```bash
git clone <your-repository-url>
```

Move into the project directory:

```bash
cd SpamShield-AI
```

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```

---

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🧪 Example Predictions

### Spam Email

```text
Congratulations! You have won a $1000 cash prize.
Click here to claim your reward.
```

Prediction:

```text
🚨 SPAM
```

### Legitimate Email

```text
Hey, are we still meeting for lunch today?
```

Prediction:

```text
✅ HAM
```

---

## 📈 Evaluation Metrics

### Accuracy

Measures the percentage of correctly classified emails.

### Precision

Measures how many emails predicted as Spam were actually Spam.

### Recall

Measures how many actual Spam emails were successfully detected.

### F1 Score

Balances Precision and Recall and is particularly useful when classes are imbalanced.

### ROC-AUC

Measures how well the model separates Spam and Ham emails across different classification thresholds.

---

## 💡 Why Multinomial Naive Bayes?

Multinomial Naive Bayes is a strong baseline for text classification because:

* It works well with sparse TF-IDF features.
* It is computationally efficient.
* It performs well on high-dimensional text data.
* It is simple and interpretable.
* It provides probability estimates for predictions.

In this project, it achieved the highest test accuracy among the evaluated models.

---

## 🔮 Future Improvements

Possible future improvements include:

* 📚 Train on a larger and more diverse email dataset
* 🧹 Advanced text preprocessing
* 🔗 URL and phishing-link detection
* 📧 Email header analysis
* 🧠 Experiment with transformer-based NLP models
* 📊 Add confusion matrix visualization
* 📈 Add ROC curve visualization
* ☁️ Deploy the Streamlit application
* 🔐 Add privacy-focused email processing

---

## 👨‍💻 Project Highlights

* **97.97% test accuracy**
* **Multinomial Naive Bayes** as the best-performing model
* **TF-IDF with unigrams and bigrams**
* Multiple ML models compared
* 5-fold cross-validation
* Interactive Streamlit interface
* Real-time Spam/Ham prediction

---

## 📌 Resume Description

> **SpamShield AI | Python, Scikit-Learn, TF-IDF, Streamlit**
> Developed an ML-based spam email classification system using TF-IDF text features and evaluated Multinomial Naive Bayes, Logistic Regression, and KNN models. Achieved **97.97% test accuracy** with Multinomial Naive Bayes and built an interactive Streamlit application for real-time email classification.

---

## ⭐ Conclusion

SpamShield AI demonstrates how **Natural Language Processing and Machine Learning** can be combined to automatically detect unwanted emails.

The project achieves **97.97% test accuracy** using Multinomial Naive Bayes with TF-IDF features and provides a user-friendly interface for real-time classification.
