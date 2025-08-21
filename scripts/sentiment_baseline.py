# sentiment_baseline.py

# Step 1: Import ML tools
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Step 2: Our tiny dataset (training examples)
texts = [
    "I love this app",  # Positive
    "This is amazing",  # Positive
    "I hate this",  # Negative
    "This is awful",  # Negative
]
labels = [1, 1, 0, 0]  # 1 = Positive, 0 = Negative

# Step 3: Convert words -> numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)  # turns sentences into number arrays

# Step 4: Train the model
model = LogisticRegression()
model.fit(X, labels)  # learn patterns from training data


# Step 5: Function to make predictions
def predict_sentiment(text):
    vec = vectorizer.transform([text])  # convert input into numbers
    prediction = model.predict(vec)[0]  # model makes prediction
    label = "Positive" if prediction == 1 else "Negative"
    return f"{text:<20} : {label}"


# Step 6: Try it out
# print(predict_sentiment("I love it"))  # Expected: Positive
# print(predict_sentiment("This is terrible"))  # Expected: Negative
