import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

# 1. Load the Dataset
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_table(url, header=None, names=['label', 'message'])

# 2. Data Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

print("Cleaning data... please wait.")
df['message'] = df['message'].apply(preprocess_text)

# 3. Feature Extraction
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
X = df['message']
y = df['label_num']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer()
X_train_transformed = vectorizer.fit_transform(X_train)
X_test_transformed = vectorizer.transform(X_test)

# 4. Train the Model
print("Training the Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train_transformed, y_train)

# 5. Evaluate the Model
print("\nEvaluating the model...")
y_pred = model.predict(X_test_transformed)
accuracy = accuracy_score(y_test, y_pred)

print("\n=== Model Evaluation Results ===")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 6. Demo: Testing with 3 Sample Inputs
print("\n" + "="*40)
print("DEMO: Testing with 3 Sample Inputs")
print("="*40)

sample_messages = [
    "Hey, are we still studying together for the AI exam tomorrow?", 
    "CONGRATULATIONS! You won a $1000 gift card. Click here to claim your prize now!", 
    "Please find attached the final report for the system analysis project."
]

# Transform and Predict
samples_transformed = vectorizer.transform(sample_messages)
predictions = model.predict(samples_transformed)

# Print results
for i, message in enumerate(sample_messages):
    result = "SPAM" if predictions[i] == 1 else "HAM"
    print(f"\nMessage {i+1}: '{message}'")
    print(f"Prediction: {result}")
    