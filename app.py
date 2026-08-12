import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


plt.style.use("ggplot")

df = pd.read_csv("email.csv")

# df.value_counts() => one type of column is dff

df = df.iloc[:-1]

df.drop_duplicates(inplace=True)

# spam and ham are un balanced ,,,

df["Message_length"] = df["Message"].apply(len)

print(df.head())

df["Word_Count"] = df["Message"].apply(lambda x : len(x.split()))

print(df.head()[["Message" , "Word_Count"]])


df["Category"] = df["Category"].map({
    "ham" : 0,
    "spam" : 1
})

import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split

X = df["Message"]
y = df["Category"]

X_train, X_test , y_train , y_test = train_test_split(
    X,y,test_size=0.2 , stratify=y
)


from sklearn.feature_extraction.text import TfidfVectorizer

tfidf  = TfidfVectorizer(
    stop_words="english",
    max_features=500,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV

# Models

models = {
    "Naive Bayes": (
        MultinomialNB(),
        {
            "alpha": [0.1, 0.5, 1, 2, 5]
        }
    ),

    "LogisticRegression": (
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ),
        {
            "C": [0.01, 0.1, 1, 10, 100]
        }
    ),

    "KNN": (
        KNeighborsClassifier(),
        {
            "n_neighbors": [3, 5, 7, 9]
        }
    )
}

results = []

best_models = {}

for name, (model, params) in models.items():

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=10,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )

    search.fit(X_train_tfidf, y_train)

    best_model = search.best_estimator_
    best_models[name] = best_model

    predictions = best_model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    try:
        auc = roc_auc_score((y_test, best_model.predic_proba(X_test_tfidf)[:,1]))

    except:
        auc = np.nan

    results.append({
        "Model" : name,
        "Accuracy" : accuracy,
        "Precision" : precision,
        "Recall" : recall,
        "F1 Score" : f1,
        "ROC AUC" : auc,
        "Best Params" : search.best_params_
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["F1 Score" , "ROC AUC"],
    ascending= False
)

results_df.reset_index(inplace=True)

results_df.drop(columns="index" , inplace=True)

best_model_name = results_df.iloc[0]["Model"]

print(best_model_name)
best_model = best_models[best_model_name]


test_emails = [
    "Congratulations! You have won a $1000 cash prize. Click here to claim your reward.",
    "Hey, are we still meeting for lunch today?",
    "URGENT! You have been selected for a free iPhone. Call now to claim your prize.",
    "Can you send me the project report before 5 PM?",
    "You have won a lottery of 50,000 dollars. Send your bank details to receive the money.",
    "Hi, I will be late for class today. Please inform the teacher.",
    "FREE entry in our weekly competition! Text WIN to 80000 now.",
    "Please find the meeting notes attached. Let me know if you have any questions.",
    "Your account has won a special reward. Click the link immediately to claim it.",
    "Are you coming to the college tomorrow?"
]

emails_vectorized = tfidf.transform(test_emails)

predictions = best_model.predict(emails_vectorized)

for email, prediction in zip(test_emails, predictions):
    label = "SPAM" if prediction == 1 else "HAM"

    print(f"Email: {email}")
    print(f"Prediction: {label}")
    print("-" * 70)

import pickle

with open("spam_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

with open("tfidf.pkl", "wb") as file:
    pickle.dump(tfidf, file)