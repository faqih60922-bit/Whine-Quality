import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle

# 1. Memuat Dataset
df = pd.read_csv('winequality-red.csv')

# 2. Pra-pemrosesan Data (Mengubah target menjadi klasifikasi biner)
# Kualitas >= 6 dianggap Baik (1), < 6 dianggap Buruk (0)
df['quality_label'] = df['quality'].apply(lambda x: 1 if x >= 6 else 0)
X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

# 3. Split Data (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Membuat dan Melatih Model Decision Tree
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Evaluasi
y_pred = model.predict(X_test)
print(f"Akurasi Model: {accuracy_score(y_test, y_pred):.2f}")

# 6. Menyimpan Model
with open('wine_quality_model.pkl', 'wb') as file:
    pickle.dump(model, file)