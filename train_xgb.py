import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from feature_utils import load_data, preprocess_image, extract_features

df = load_data()

X, y = [], []

for _, row in df.iterrows():
    img, gray = preprocess_image(row['image_path'])
    X.append(extract_features(img, gray))
    y.append(row['label'])

X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,stratify=y,random_state=42
)

xgb = XGBClassifier(n_estimators=200,eval_metric='logloss')
xgb.fit(X_train,y_train)

acc = accuracy_score(y_test,xgb.predict(X_test))
print("XGBoost Accuracy:", acc)

joblib.dump(xgb,"models/xgb_model.pkl")
print("XGB model saved.")
