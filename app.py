import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from scipy.io import arff
import warnings, os
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Прогноз банкротства", page_icon="🏦", layout="wide")
st.title("🏦 Прогнозирование банкротства польских компаний")
st.markdown("Модель машинного обучения на основе **Polish Companies Bankruptcy Data**")

# ── Загрузка и подготовка данных ─────────────────────────────────────────
@st.cache_data
def load_and_prepare():
    data_arff, meta = arff.loadarff("data/3year.arff")
    df = pd.DataFrame(data_arff)
    df.columns = [f"X{i+1}" for i in range(len(df.columns)-1)] + ["class"]
    df["class"] = df["class"].apply(lambda x: int(x.decode()))

    X = df.drop(columns=["class"])
    y = df["class"]

    # Удаляем признаки с >50% пропусков
    X = X.loc[:, X.isnull().mean() <= 0.5]

    # Импутация и масштабирование
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

    # Клипование выбросов
    for col in X_imp.columns:
        X_imp[col] = X_imp[col].clip(X_imp[col].quantile(0.01), X_imp[col].quantile(0.99))

    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=X_imp.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y.values, test_size=0.2, random_state=42, stratify=y.values
    )
    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

    return X_train_sm, X_test, y_train_sm, y_test, X_imp.columns.tolist(), scaler, imp

X_train_sm, X_test, y_train_sm, y_test, feature_names, scaler, imputer = load_and_prepare()

# ── Боковая панель: гиперпараметр ─────────────────────────────────────────
st.sidebar.header("⚙️ Гиперпараметры модели")
n_estimators = st.sidebar.slider("n_estimators (деревьев)", 10, 400, 100, step=10)
max_depth = st.sidebar.selectbox("max_depth", [None, 5, 10, 20], index=0)

# ── Обучение модели ───────────────────────────────────────────────────────
@st.cache_data
def train_model(n_est, depth):
    model = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    return model, f1, auc

model, f1, auc_val = train_model(n_estimators, max_depth)

# ── Метрики ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric("F1-score (тест)", f"{f1:.4f}")
col2.metric("ROC-AUC (тест)", f"{auc_val:.4f}")
col3.metric("Деревьев в лесу", n_estimators)

st.markdown("---")

# ── Ввод данных компании ──────────────────────────────────────────────────
st.subheader("📊 Введите финансовые показатели компании")
cols = st.columns(5)
inputs = {}
display_names = {
    "X1": "ROA (рент-ть активов)",
    "X3": "Ликвидность",
    "X5": "Долговая нагрузка",
    "X8": "Оборачиваемость",
    "X18": "Рент-ть продаж",
}

for i, (feat, label) in enumerate(display_names.items()):
    if feat in feature_names:
        inputs[feat] = cols[i].number_input(label, value=0.0, format="%.4f")

# Формируем вектор признаков
user_row = pd.DataFrame([{f: 0.0 for f in feature_names}])
for feat, val in inputs.items():
    if feat in user_row.columns:
        user_row[feat] = val

if st.button("🔮 Предсказать вероятность банкротства", type="primary"):
    proba = model.predict_proba(user_row)[0][1]
    label = "🔴 Высокий риск банкротства" if proba > 0.5 else "🟢 Компания стабильна"
    st.markdown(f"### Вероятность банкротства: **{proba:.1%}**")
    st.markdown(f"### Вывод: {label}")
    st.progress(float(proba))

# ── Feature Importance ────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📈 Важность признаков (текущая модель)")
importances = model.feature_importances_
top_idx = np.argsort(importances)[-12:]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(np.array(feature_names)[top_idx], importances[top_idx], color="#1565C0")
ax.set_xlabel("Feature Importance")
ax.set_title(f"Топ-12 признаков (RF, n_estimators={n_estimators})")
st.pyplot(fig)
