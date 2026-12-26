from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="CKD | سامانه پژوهشی",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "data" / "chronic_kidney_disease.csv"

NUMERIC_COLS = [
    "age", "bp", "bgr", "bu", "sc", "sod", "pot",
    "hemo", "pcv", "wbcc", "rbcc"
]
CATEGORICAL_COLS = [
    "sg", "al", "su", "rbc", "pc", "pcc", "ba",
    "htn", "dm", "cad", "appet", "pe", "ane"
]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

PERSIAN_NAMES = {
    "age": "سن (سال)",
    "bp": "فشار خون (mmHg)",
    "sg": "وزن مخصوص ادرار",
    "al": "آلبومین ادرار",
    "su": "قند ادرار",
    "rbc": "گلبول قرمز در ادرار",
    "pc": "سلول چرکی در ادرار",
    "pcc": "کست سلولی",
    "ba": "باکتری در ادرار",
    "bgr": "قند خون تصادفی (mg/dL)",
    "bu": "اوره خون (mg/dL)",
    "sc": "کراتینین سرم (mg/dL)",
    "sod": "سدیم (mEq/L)",
    "pot": "پتاسیم (mEq/L)",
    "hemo": "هموگلوبین (g/dL)",
    "pcv": "حجم فشرده گلبول قرمز (%)",
    "wbcc": "تعداد گلبول سفید",
    "rbcc": "تعداد گلبول قرمز",
    "htn": "فشار خون بالا",
    "dm": "دیابت",
    "cad": "بیماری عروق کرونر",
    "appet": "اشتها",
    "pe": "ادم (ورم)",
    "ane": "کم‌خونی",
}
PERSIAN_OPTIONS = {
    "yes": "بله", "no": "خیر",
    "normal": "طبیعی", "abnormal": "غیرطبیعی",
    "present": "وجود دارد", "notpresent": "وجود ندارد",
    "good": "خوب", "poor": "ضعیف",
}


# -------------------- Medical visual theme --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

:root {
    color-scheme: dark;
}
html, body, [class*="css"], button, input, textarea, select {
    font-family: 'Vazirmatn', sans-serif !important;
}
.stApp {
    background:
      radial-gradient(ellipse at 12% 0%, rgba(13,148,136,.17), transparent 34%),
      radial-gradient(ellipse at 92% 10%, rgba(38,91,130,.18), transparent 32%),
      linear-gradient(145deg, #07111d 0%, #0b1927 52%, #0d1d2b 100%);
    color: #e6f0f5;
}
[data-testid="stHeader"] {
    background: rgba(7,17,29,.82);
}
.block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(115deg, #0b2031 0%, #10394a 58%, #075e61 100%);
    border: 1px solid rgba(115,210,205,.20);
    border-radius: 24px;
    padding: 30px;
    color: #f4fbff;
    box-shadow: 0 18px 48px rgba(0,0,0,.30);
    margin-bottom: 22px;
}
.hero h1 {
    font-size: 30px;
    font-weight: 800;
    margin: 0 0 8px 0;
    color: #f4fbff;
}
.hero p {
    font-size: 14px;
    color: #c1d9e3;
    margin: 0;
    line-height: 2;
}
.hero-tag {
    display:inline-block;
    margin-top:14px;
    padding:6px 12px;
    border-radius:30px;
    background:rgba(134,220,211,.12);
    border:1px solid rgba(134,220,211,.18);
    color:#b9f1e8;
    font-size:12px;
}
.section-title {
    font-size:19px;
    font-weight:800;
    color:#e4f2f7;
    margin: 18px 0 5px;
}
.section-sub {
    font-size:12px;
    color:#91aab9;
    margin-bottom:14px;
}
div[data-testid="stForm"] {
    background: linear-gradient(145deg, rgba(17,38,55,.96), rgba(13,31,46,.96));
    border:1px solid #294455;
    border-radius:20px;
    padding:20px 20px 12px;
    box-shadow:0 12px 32px rgba(0,0,0,.22);
}
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    font-size:13px;
    font-weight:600;
    color:#c2d6e0;
}
.stNumberInput input,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] > div {
    border-radius:11px !important;
    background:#102536 !important;
    color:#edf7fb !important;
    border-color:#345366 !important;
}
div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background:#102536 !important;
    color:#edf7fb !important;
}
div[role="listbox"] {
    background:#102536 !important;
}
.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background:linear-gradient(100deg,#087f82,#16a6a0);
    color:white;
    border:1px solid rgba(126,235,222,.18);
    border-radius:12px;
    padding:.72rem 1.4rem;
    font-weight:700;
    box-shadow:0 8px 22px rgba(8,127,130,.22);
}
.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    color:white;
    border:1px solid #53c9bd;
    filter:brightness(1.08);
}
.result-card {
    background:linear-gradient(145deg,#122b3d,#102536);
    border:1px solid #2b4a5d;
    border-radius:18px;
    padding:20px;
    box-shadow:0 10px 28px rgba(0,0,0,.22);
    min-height:170px;
}
.result-card h3 {
    color:#c7e4eb;
    font-size:15px;
    margin:0 0 12px;
}
.result-label {
    font-size:12px;
    color:#91adbc;
}
.result-value {
    font-size:23px;
    font-weight:800;
    color:#effaff;
    margin:5px 0;
}
.result-good {color:#64d6b1;}
.result-warn {color:#ffb38f;}
.metric-note {
    font-size:11px;
    color:#9bb4c1;
    line-height:1.9;
}
[data-testid="stMetric"] {
    background:#122b3d;
    border:1px solid #2b4a5d;
    border-radius:14px;
    padding:12px 14px;
}
[data-testid="stMetricLabel"] {
    color:#a9c1cd !important;
}
[data-testid="stMetricValue"] {
    color:#e9f8fc !important;
}
.stAlert {
    border-radius:14px;
    background:#142c3c;
    color:#e6f0f5;
}
.stProgress > div > div {
    background:linear-gradient(90deg,#0d9488,#55c9b8);
}
.stCaption, [data-testid="stCaptionContainer"] {
    color:#8fa9b7 !important;
}
hr {
    border-color:#294455;
}
footer {visibility:hidden;}
#MainMenu {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# -------------------- Data and models --------------------
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("فایل دیتاست در پوشه data پیدا نشد.")
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.astype(str).str.strip().str.lower()
    df = df.replace(r"^\s*$", np.nan, regex=True).replace("?", np.nan)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_COLS + ["class"]:
        df[col] = df[col].apply(
            lambda x: str(x).strip().lower() if pd.notna(x) else np.nan
        )
    df["class"] = df["class"].replace({
        "ckd.": "ckd", "notckd.": "notckd"
    })
    df = df[df["class"].isin(["ckd", "notckd"])].copy()
    if df.empty:
        raise ValueError("کلاس‌های دیتاست باید ckd و notckd باشند.")
    return df


def make_pipeline(estimator):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_COLS),
        ("categorical", categorical_pipe, CATEGORICAL_COLS),
    ])
    return Pipeline([("preprocess", prep), ("model", estimator)])


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=5000, solver="lbfgs", C=1.0,
            class_weight="balanced", random_state=42
        ),
        "SVM (Linear)": SVC(
            kernel="linear", C=1.0, class_weight="balanced",
            probability=True, random_state=42
        ),
    }


@st.cache_resource
def train_models():
    data = load_data()
    X = data[FEATURES].copy()
    y = (data["class"] == "ckd").astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trained = {}
    evaluation = {}

    for name, estimator in build_models().items():
        pipe = make_pipeline(estimator)
        pred = cross_val_predict(pipe, X, y, cv=cv, method="predict", n_jobs=1)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        evaluation[name] = {
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "correct": int((pred == y.to_numpy()).sum()),
            "wrong": int((pred != y.to_numpy()).sum()),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        final_pipe = make_pipeline(estimator)
        final_pipe.fit(X, y)
        trained[name] = final_pipe
    return data, trained, evaluation


def format_option(value):
    return PERSIAN_OPTIONS.get(str(value).lower(), str(value))


def render_confusion_matrix(title, scores):
    """Render a separate, clearly labeled confusion matrix for one model."""
    tn, fp, fn, tp = (
        scores["tn"], scores["fp"], scores["fn"], scores["tp"]
    )
    st.markdown(f"""
    <div class="result-card" style="min-height:0; margin-bottom:12px;">
      <h3 style="font-size:17px; color:#12374d;">{title}</h3>
      <p style="font-size:12px; color:#668092; margin-bottom:10px;">
        سطرها: مقدار واقعی | ستون‌ها: پیش‌بینی مدل
      </p>
      <table style="width:100%; border-collapse:separate; border-spacing:5px;
                    text-align:center; direction:rtl; font-size:13px;">
        <thead>
          <tr>
            <th style="padding:9px; color:#31566b;">واقعی / پیش‌بینی</th>
            <th style="padding:9px; background:#e8f1f5; border-radius:8px; color:#173247;">عدم بیماری</th>
            <th style="padding:9px; background:#e8f1f5; border-radius:8px; color:#173247;">بیماری CKD</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th style="padding:10px; background:#f1f6f8; border-radius:8px; color:#173247;">واقعی: عدم بیماری</th>
            <td style="padding:15px 8px; background:#d9f2e5; border:1px solid #a8dfbf; border-radius:9px; color:#145c38; font-size:20px; font-weight:800;">{tn}<div style="font-size:10px; font-weight:500;">TN</div></td>
            <td style="padding:15px 8px; background:#fde6e3; border:1px solid #f3b8b1; border-radius:9px; color:#9c332b; font-size:20px; font-weight:800;">{fp}<div style="font-size:10px; font-weight:500;">FP</div></td>
          </tr>
          <tr>
            <th style="padding:10px; background:#f1f6f8; border-radius:8px; color:#173247;">واقعی: بیماری CKD</th>
            <td style="padding:15px 8px; background:#fde6e3; border:1px solid #f3b8b1; border-radius:9px; color:#9c332b; font-size:20px; font-weight:800;">{fn}<div style="font-size:10px; font-weight:500;">FN</div></td>
            <td style="padding:15px 8px; background:#d9f2e5; border:1px solid #a8dfbf; border-radius:9px; color:#145c38; font-size:20px; font-weight:800;">{tp}<div style="font-size:10px; font-weight:500;">TP</div></td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:11px; color:#668092; margin:8px 0 0;">
        سبز: پیش‌بینی صحیح | قرمز: پیش‌بینی اشتباه
      </p>
    </div>
    """, unsafe_allow_html=True)


# -------------------- Main page --------------------
def main():
    st.markdown("""
    <div class="hero">
      <h1>سامانه پژوهشی بررسی بیماری مزمن کلیه</h1>
      <p>تحلیل داده‌های آزمایشگاهی با دو الگوریتم یادگیری ماشین</p>
      <span class="hero-tag">CKD Research • Logistic Regression + Linear SVM</span>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "این سامانه صرفاً برای آموزش و پژوهش دانشگاهی طراحی شده است. "
        "خروجی مدل تشخیص پزشکی قطعی نیست و نباید مبنای تصمیم درمانی قرار گیرد."
    )

    try:
        with st.spinner("در حال آماده‌سازی مدل‌ها و ارزیابی پنج‌بخشی..."):
            data, models, evaluation = train_models()
    except Exception as exc:
        st.error(f"خطا در آماده‌سازی پروژه: {exc}")
        st.stop()

    st.markdown('<div class="section-title">اطلاعات نمونه</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">مقادیر آزمایش و اطلاعات بیمار را وارد کنید؛ '
        'سپس نتیجه هر دو مدل نمایش داده می‌شود.</div>',
        unsafe_allow_html=True
    )

    inputs = {}
    with st.form("ckd_patient_form", clear_on_submit=False):
        cols = st.columns(3)
        for i, feature in enumerate(FEATURES):
            target = cols[i % 3]
            label = PERSIAN_NAMES[feature]
            if feature in NUMERIC_COLS:
                median = pd.to_numeric(data[feature], errors="coerce").median()
                default = float(median) if pd.notna(median) else 0.0
                inputs[feature] = target.number_input(
                    label, min_value=0.0, value=float(round(default, 2)),
                    step=0.1, format="%.2f"
                )
            else:
                values = sorted(data[feature].dropna().astype(str).unique().tolist())
                if not values:
                    values = ["unknown"]
                mode = data[feature].dropna().astype(str).mode()
                default = str(mode.iloc[0]) if not mode.empty else values[0]
                if default not in values:
                    values.append(default)
                values = sorted(values)
                index = values.index(default)
                inputs[feature] = target.selectbox(
                    label, values, index=index, format_func=format_option
                )

        submitted = st.form_submit_button(
            "تحلیل و نمایش نتیجه", type="primary", use_container_width=True
        )

    if submitted:
        sample = pd.DataFrame([{f: inputs[f] for f in FEATURES}])
        st.markdown('<div class="section-title">نتیجه تحلیل مدل‌ها</div>', unsafe_allow_html=True)
        result_cols = st.columns(2)
        for col, (name, model) in zip(result_cols, models.items()):
            pred = int(model.predict(sample)[0])
            probs = model.predict_proba(sample)[0]
            ckd_prob = float(probs[list(model.classes_).index(1)])
            label = "CKD" if pred == 1 else "Not CKD"
            persian_label = "الگوی نزدیک‌تر به CKD" if pred == 1 else "الگوی نزدیک‌تر به عدم CKD"
            tone = "result-warn" if pred == 1 else "result-good"
            with col:
                st.markdown(f"""
                <div class="result-card">
                  <h3>{name}</h3>
                  <div class="result-label">خروجی دسته‌بندی</div>
                  <div class="result-value {tone}">{persian_label}</div>
                  <div class="result-label">امتیاز احتمالاتی مدل برای کلاس CKD</div>
                  <div class="result-value">{ckd_prob * 100:.1f}%</div>
                  <div class="metric-note">برچسب فنی: {label}</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(max(ckd_prob, 0.0), 1.0))

        lr_pred = int(models["Logistic Regression"].predict(sample)[0])
        svm_pred = int(models["SVM (Linear)"].predict(sample)[0])
        if lr_pred == svm_pred:
            if lr_pred == 1:
                st.warning("هر دو مدل نمونه را در گروه CKD دسته‌بندی کرده‌اند.")
            else:
                st.success("هر دو مدل نمونه را در گروه Not CKD دسته‌بندی کرده‌اند.")
        else:
            st.warning("نتیجه دو مدل یکسان نیست؛ بررسی تخصصی داده‌ها ضروری است.")

        st.caption(
            "درصد نمایش‌داده‌شده، امتیاز احتمالاتی خروجی مدل است و به‌معنای "
            "احتمال پزشکی کالیبره‌شده یا ریسک قطعی بیمار نیست."
        )

    st.markdown('<div class="section-title">عملکرد مدل‌ها در ارزیابی</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">نتایج اعتبارسنجی متقاطع طبقه‌بندی‌شده ۵ بخشی '
        'روی دیتاست پروژه، با پیش‌پردازش داخل Pipeline.</div>',
        unsafe_allow_html=True
    )
    metric_cols = st.columns(2)
    for col, name in zip(metric_cols, ["Logistic Regression", "SVM (Linear)"]):
        scores = evaluation[name]
        with col:
            st.markdown(f"**{name}**")
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{scores['accuracy']*100:.2f}%")
            m2.metric("Precision", f"{scores['precision']*100:.2f}%")
            m3, m4 = st.columns(2)
            m3.metric("Recall", f"{scores['recall']*100:.2f}%")
            m4.metric("F1-score", f"{scores['f1']*100:.2f}%")
            st.caption(
                f"درست: {scores['correct']} | اشتباه: {scores['wrong']}  •  "
                f"TN: {scores['tn']} | FP: {scores['fp']} | "
                f"FN: {scores['fn']} | TP: {scores['tp']}"
            )


    st.markdown('<div class="section-title">ماتریس درهم‌ریختگی هر الگوریتم</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">این ماتریس‌ها بر اساس پیش‌بینی‌های اعتبارسنجی متقاطع ۵ بخشی محاسبه شده‌اند.</div>',
        unsafe_allow_html=True
    )
    matrix_cols = st.columns(2)
    for col, name in zip(matrix_cols, ["Logistic Regression", "SVM (Linear)"]):
        with col:
            render_confusion_matrix(name, evaluation[name])

    st.caption(
        f"دیتاست: {len(data)} نمونه و {len(FEATURES)} ویژگی ورودی. "
        "کلاس مثبت: CKD. این نتایج پژوهشی هستند و تضمین عملکرد روی داده‌های جدید نیستند."
    )


if __name__ == "__main__":
    main()
