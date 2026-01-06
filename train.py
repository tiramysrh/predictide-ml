import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# 1. Load the dataset
try:
    df = pd.read_csv('DataOB2.csv')
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: DataOB2.csv not found. Make sure it is in the same folder.")
    exit()

# 2. Clean and Encode Location data
df['Origin'] = df['Origin'].str.strip().str.lower()
le = LabelEncoder()
df['Origin_Encoded'] = le.fit_transform(df['Origin'])

# 3. Features: Month, Location (Origin), and Water Depth (Deep)
X = df[['Month', 'Origin_Encoded', 'Deep']]
y = df['Result']

# 4. Train the Random Forest Model
print("🤖 Training the Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 5. Save the output files
joblib.dump(model, 'hab_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
print("🚀 Success! 'hab_model.pkl' created. Your AI brain is ready.")