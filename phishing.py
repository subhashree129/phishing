import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


URGENCY_KEYWORDS = [
    "urgent", "verify", "suspended", "immediately", "account",
    "password", "security", "alert", "click", "update",
    "login", "confirm", "unauthorized", "limited", "expire",
    "invoice", "wire", "bank", "free", "claim"
]


def extract_email_features(texts):
    """Extracts URL, keyword, and structural features from email text."""
    rows = []
    for email in texts:
        content = str(email)
        lower = content.lower()

        urls = re.findall(r'https?://[^\s<>"]+|www\.[^\s<>"]+', lower)
        url_count = len(urls)
        has_ip_url = int(any(re.search(r'https?://\d{1,3}(?:\.\d{1,3}){3}', u) for u in urls))
        has_http_link = int(any(u.startswith("http://") for u in urls))
        has_at_symbol = int(any("@" in u for u in urls))
        keyword_hits = sum(1 for kw in URGENCY_KEYWORDS if kw in lower)
        exclamation_count = content.count("!")
        digit_count = sum(1 for ch in content if ch.isdigit())

        rows.append([
            url_count,
            has_ip_url,
            has_http_link,
            has_at_symbol,
            keyword_hits,
            exclamation_count,
            digit_count,
        ])

    return np.array(rows, dtype=float)


def build_feature_matrix(texts, vectorizer, fit=False):
    """Combines CountVectorizer word counts with non-negative engineered features."""
    if fit:
        word_counts = vectorizer.fit_transform(texts)
    else:
        word_counts = vectorizer.transform(texts)

    extra_features = extract_email_features(texts)
    return hstack([word_counts, extra_features])


def main():
    # Base dataset structure from the tutorial: 'text' and 'label' (1 = Phishing, 0 = Safe)
    data = {
        "text": [
            "URGENT: Your account has been suspended. Verify immediately at http://192.168.0.10/login",
            "Security alert: Unauthorized login attempt! Confirm password at http://account-check.example.com",
            "Claim your free reward now by entering your details at www.free-prize-claim.net!!",
            "Your billing account is limited. Update payment info at http://billing@verify-portal.org",
            "Final notice: Unpaid invoice #8831. Wire funds immediately to avoid suspension.",
            "Action required: Your mailbox password will expire today. Click here to update.",
            "Hi team, attached are the meeting notes and action items from today's standup.",
            "Hey Maya, are we still meeting for coffee at 3 PM near the library?",
            "Your monthly statement is ready inside the official member portal. No link needed.",
            "Reminder: The weekly engineering sync starts in 10 minutes in Room 204.",
            "Your order #3091 has shipped and is scheduled to arrive on Thursday.",
            "Thanks for sharing the updated report—I reviewed the charts and everything looks clear.",
        ],
        "label": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    }

    df = pd.DataFrame(data)
    X = df["text"]
    y = df["label"]

    # Split dataset into training and testing sets (20% test split, as in the tutorial)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Base CountVectorizer + MultinomialNB expanded with URL/keyword features
    vectorizer = CountVectorizer()
    X_train_features = build_feature_matrix(X_train, vectorizer, fit=True)
    X_test_features = build_feature_matrix(X_test, vectorizer, fit=False)

    model = MultinomialNB()
    model.fit(X_train_features, y_train)

    # Evaluate on the test set
    y_pred = model.predict(X_test_features)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["Safe", "Phishing"], zero_division=0
    )

    print(f"Accuracy: {accuracy * 100:.2f}%\n")
    print("Confusion Matrix [Rows: Actual (Safe, Phishing) | Cols: Predicted (Safe, Phishing)]:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    # Classify new emails explicitly as "Phishing" or "Safe"
    sample_emails = [
        "URGENT: Verify your bank account at http://10.0.0.5/auth or it will be suspended!",
        "Hi Sam, please send over the slides for tomorrow morning's client review.",
        "Security alert: Click http://login-verify.co to confirm your password immediately.",
    ]

    sample_features = build_feature_matrix(sample_emails, vectorizer, fit=False)
    sample_preds = model.predict(sample_features)

    print("Sample Email Classifications:")
    for email, pred in zip(sample_emails, sample_preds):
        status = "Phishing" if pred == 1 else "Safe"
        print(f"- [{status}] {email}")


if __name__ == "__main__":
    main()