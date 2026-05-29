import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Membaca file dataset baru yang menggunakan kolom flex
print("Membaca dataset...")
try:
    df = pd.read_csv('dataset_postur.csv')
except FileNotFoundError:
    # Antisipasi jika file Anda masih bernama 'dataset_postur_flex.csv'
    df = pd.read_csv('dataset_postur_flex.csv')

# 2. Memisahkan Fitur (8 Sensor: fsr & flex) dan Target (Label)
X = df.drop(columns=['label'])
y = df['label']

# 3. Membagi data menjadi Training (80%) dan Testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Melatih model Random Forest Classifier
print("Melatih model Random Forest...")
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)

# 5. Evaluasi Akurasi
y_pred = model_rf.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
print(f"\n--- TRAINING SELESAI ---")
print(f"Akurasi Model: {akurasi * 100:.2f}%")

print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred))

# 6. Menyimpan hasil training menjadi file .pkl
joblib.dump(model_rf, 'model_random_forest.pkl')
print("\n[SUKSES] File 'model_random_forest.pkl' berhasil dibuat!")