# Importing core libraries
import numpy as np                      
import matplotlib.pyplot as plt        
import pandas as pd                    

# Step 1: Importing the dataset
# The dataset is in TSV (Tab Separated Values) format because reviews may contain commas.
# quoting=3 means we are ignoring double quotes.
dataset = pd.read_csv('your_dataset.tsv', delimiter='\t', quoting=3)

# Step 2: Cleaning the texts
import re                               # For cleaning text (regex)
import nltk                             # Natural Language Toolkit
nltk.download('stopwords')              # Download stopwords if not already present
from nltk.corpus import stopwords       # Import stopwords list
from nltk.stem.porter import PorterStemmer   # Import PorterStemmer for stemming words

corpus = []  # This will store the cleaned reviews

for i in range(0, 1000):
    # Keep only letters, replace everything else with space
    review = re.sub('[^a-zA-Z]', ' ', dataset['Review'][i])
    
    # Convert text to lowercase to maintain uniformity
    review = review.lower()
    
    # Split review into list of words (tokens)
    review = review.split()
    
    # Initialize Porter Stemmer
    ps = PorterStemmer()
    
    # Load stopwords (common words like "the", "is", etc.)
    # 'not' is removed from stopwords list to retain its importance in sentiment
    all_stopwords = stopwords.words('english')
    all_stopwords.remove('not')#more words like not can be added here if they are deemed important for sentiment

    # Apply stemming and remove stopwords
    review = [ps.stem(word) for word in review if word not in set(all_stopwords)]
    
    # Join back words into a single string
    review = ' '.join(review)
    
    # Append the cleaned review into corpus
    corpus.append(review)

print("Sample cleaned reviews:\n", corpus[:5])  # Display first 5 cleaned reviews

# Step 3: Creating the Bag of Words model
# Bag of Words = convert text data into numerical data (feature vectors)
# max_features=1500 → take the top 1500 most frequent words to limit dimensionality
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=1500)#max_features can be adjusted based on dataset size and complexity

# X contains feature vectors, y contains labels (Liked/Not Liked)
X = cv.fit_transform(corpus).toarray()
y = dataset.iloc[:, -1].values   # Last column has labels (0 or 1)

print("Feature vector shape (X):", X.shape)
print("Labels shape (y):", y.shape)

# Step 4: Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split

# Train-test split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0
)

print("Training data size:", X_train.shape)
print("Test data size:", X_test.shape)

# Step 5: Training the Naive Bayes model
#any other classification can be used here if it gets better results
from sklearn.naive_bayes import GaussianNB
# Initialize classifier
classifier = GaussianNB()
# Train classifier with training data
classifier.fit(X_train, y_train)

# Step 6: Predicting the Test set results

y_pred = classifier.predict(X_test)

# Compare predictions with actual labels
print("\nPredicted vs Actual:\n")
print(np.concatenate(
    (y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), 1
))

# Step 7: Evaluating the model
from sklearn.metrics import confusion_matrix, accuracy_score

# Confusion matrix shows TP, TN, FP, FN
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Accuracy = (TP + TN) / (Total samples)
acc = accuracy_score(y_test, y_pred)
print("\nAccuracy of the model:", acc)
