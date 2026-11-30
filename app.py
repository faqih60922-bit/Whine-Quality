import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Prediksi Kualitas Wine", page_icon="🍷", layout="wide")

# ---------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------
MODEL_PATH = "wine_quality_model.pkl"
DATA_PATH = "winequality-red.csv"

# SESUAIKAN dengan definisi label saat training: quality >= GOOD_THRESHOLD -> "Baik"
GOOD_THRESHOLD = 6

# (key, label, default, min, max, step, format)
FEATURES = [
    ("fixed_acidity",        "Fixed Acidity",        7.4,    3.0,   16.0,  0.1,    "%.2f"),
    ("volatile_acidity",     "Volatile Acidity",     0.70,   0.05,  1.6,   0.01,   "%.2f"),
    ("citric_acid",          "Citric Acid",          0.00,   0.0,   1.0,   0.01,   "%.2f"),
    ("residual_sugar",       "Residual Sugar",       1.9,    0.5,   16.0,  0.1,    "%.2f"),
    ("chlorides",            "Chlorides",            0.076,  0.01,  0.7,   0.001,  "%.3f"),
    ("free_sulfur_dioxide",  "Free Sulfur Dioxide",  11.0,   1.0,   75.0,  1.0,    "%.1f"),
    ("total_sulfur_dioxide", "Total Sulfur Dioxide", 34.0,   5.0,   300.0, 1.0,    "%.1f"),
    ("density",              "Density",              0.9978, 0.985, 1.005, 0.0001, "%.4f"),
    ("ph",                   "pH",                   3.51,   2.5,   4.5,   0.01,   "%.2f"),
    ("sulphates",            "Sulphates",            0.56,   0.3,   2.0,   0.01,   "%.2f"),
    ("alcohol",              "Alcohol (%)",          9.4,    8.0,   15.0,  0.1,    "%.1f"),
]
FEATURE_KEYS = [f[0] for f in FEATURES]


# ---------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------
def norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH)
    if df.shape[1] == 1:  # format UCI asli memakai ';'
        df = pd.read_csv(DATA_PATH, sep=";")
    df.columns = [norm(c) for c in df.columns]
    return df


def feature_specs():
    """Range & nilai awal input mengikuti data CSV (min/max + margin 10%, default = median)."""
    df = load_data()
    if df is None:
        return FEATURES
    out = []
    for key, label, default, vmin, vmax, step, fmt in FEATURES:
        if key in df.columns:
            lo, hi = float(df[key].min()), float(df[key].max())
            pad = (hi - lo) * 0.1
            vmin = max(0.0, round(lo - pad, 4))
            vmax = round(hi + pad, 4)
            default = round(float(df[key].median()), 4)
        out.append((key, label, default, vmin, vmax, step, fmt))
    return out


def require_data():
    df = load_data()
    if df is None:
        st.error(f"File `{DATA_PATH}` tidak ditemukan. Taruh di folder yang sama dengan file ini.")
        st.stop()
    needed = FEATURE_KEYS + ["quality"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        st.error(f"Kolom berikut tidak ada di CSV: {missing}")
        st.write("Kolom yang terbaca di file kamu:", list(df.columns))
        st.stop()
    return df


def require_model():
    m = load_model()
    if m is None:
        st.error(f"File model `{MODEL_PATH}` tidak ditemukan. Taruh di folder yang sama dengan file ini.")
        st.stop()
    return m


def align_columns(df: pd.DataFrame, model) -> pd.DataFrame:
    """Samakan nama & urutan kolom dengan yang dipakai saat training."""
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        expected = FEATURE_KEYS
    lookup = {norm(c): c for c in df.columns}
    missing = [e for e in expected if norm(e) not in lookup]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan: {missing}")
    return pd.DataFrame({e: df[lookup[norm(e)]] for e in expected})


def prepare_xy(df):
    X = df[FEATURE_KEYS]
    y = (df["quality"] >= GOOD_THRESHOLD).astype(int)
    return X, y


@st.cache_data(show_spinner="Melatih & membandingkan model...")
def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    X, y = prepare_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        proba = m.predict_proba(X_te)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "ROC-AUC": roc_auc_score(y_te, proba),
        })
    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


def kpi(col, label, value):
    with col:
        with st.container(border=True):
            st.caption(label)
            st.markdown(f"## {value}")


def step_card(col, title, body):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)


# ---------------------------------------------------------------------
# Halaman: Pengantar
# ---------------------------------------------------------------------
def beranda():
    df = require_data()
    results = compare_models(df)
    best = results.iloc[0]
    _, y = prepare_xy(df)

    st.title("Prediksi Kualitas Wine Merah")
    st.caption("Implementasi Machine Learning berbasis web dengan Streamlit")
    st.markdown(
        "Website ini memaparkan tahapan proyek **prediksi kualitas wine merah** "
        "(Baik / Buruk) pada dataset *Wine Quality*: mulai dari pengenalan data, eksplorasi, "
        "preprocessing, perbandingan beberapa algoritma klasifikasi, hingga **prediksi langsung** "
        "yang bisa dicoba pengguna."
    )

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Jumlah sampel", f"{len(df):,}")
    kpi(c2, "Proporsi kualitas baik", f"{y.mean():.1%}")
    kpi(c3, "Model terbaik (F1)", best["Model"])
    kpi(c4, "ROC-AUC model terbaik", f"{best['ROC-AUC']:.3f}")

    st.divider()
    st.subheader("Alur pengerjaan")
    s1, s2, s3, s4 = st.columns(4)
    step_card(s1, "1. Dataset", f"Karakteristik data: {df.shape[0]:,} baris, {df.shape[1]} kolom, klasifikasi biner.")
    step_card(s2, "2. EDA & Preprocessing", "Mengecek data hilang, duplikat, distribusi fitur, dan membentuk label biner.")
    step_card(s3, "3. Modelling", "Beberapa algoritma dibandingkan, lalu model terbaik dipakai untuk prediksi.")
    step_card(s4, "4. Penerapan", "Prediksi satu sampel lewat form, atau banyak sampel lewat unggah CSV.")

    st.divider()
    st.subheader("Anggota Kelompok")
    st.write("- Abidzar Maulana\n- Muhammad Faqih M\n- Tyas Mukti F")


def tentang_dataset():
    df = require_data()
    st.title("Tentang Dataset")
    st.write(
        "Dataset *Wine Quality* (red) berisi hasil uji fisikokimia wine merah beserta skor "
        "kualitas hasil penilaian sensorik (0-10)."
    )
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Jumlah baris", f"{df.shape[0]:,}")
    kpi(c2, "Jumlah kolom", df.shape[1])
    kpi(c3, "Label", f"Baik jika quality ≥ {GOOD_THRESHOLD}")

    st.subheader("Cuplikan data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Deskripsi fitur")
    desc = {
        "fixed_acidity": "Asam tetap (tidak mudah menguap)",
        "volatile_acidity": "Asam menguap, kadar tinggi memberi rasa cuka",
        "citric_acid": "Asam sitrat, memberi kesegaran",
        "residual_sugar": "Gula sisa setelah fermentasi",
        "chlorides": "Kadar garam",
        "free_sulfur_dioxide": "SO₂ bebas",
        "total_sulfur_dioxide": "Total SO₂ (bebas + terikat)",
        "density": "Massa jenis",
        "ph": "Tingkat keasaman",
        "sulphates": "Aditif sulfat (antimikroba/antioksidan)",
        "alcohol": "Kadar alkohol (%)",
    }
    st.table(pd.DataFrame({"Fitur": desc.keys(), "Keterangan": desc.values()}))


def eda():
    df = require_data()
    X, y = prepare_xy(df)
    st.title("Eksplorasi Data (EDA)")

    tab1, tab2, tab3 = st.tabs(["Statistik", "Distribusi", "Korelasi"])

    with tab1:
        st.dataframe(df.describe().T, use_container_width=True)

    with tab2:
        left, right = st.columns(2)
        with left:
            st.markdown("**Distribusi skor kualitas**")
            st.bar_chart(df["quality"].value_counts().sort_index())
        with right:
            st.markdown("**Proporsi label**")
            st.bar_chart(y.map({1: "Baik", 0: "Buruk"}).value_counts())
        st.markdown("**Distribusi satu fitur**")
        feat = st.selectbox("Pilih fitur", FEATURE_KEYS)
        counts, edges = np.histogram(df[feat], bins=25)
        hist = pd.DataFrame({"jumlah": counts}, index=np.round(edges[:-1], 4))
        st.bar_chart(hist)

    with tab3:
        st.markdown("**Korelasi fitur terhadap skor kualitas**")
        corr = df[FEATURE_KEYS + ["quality"]].corr()["quality"].drop("quality").sort_values()
        st.bar_chart(corr)


# ---------------------------------------------------------------------
# Halaman: Pengolahan & Model
# ---------------------------------------------------------------------
def preprocessing():
    df = require_data()
    X, y = prepare_xy(df)
    st.title("Preprocessing")

    # Duplikat dihitung tanpa kolom id (kalau ada) supaya akurat
    cols_cek = [c for c in df.columns if c != "id"]
    n_dup = int(df.duplicated(subset=cols_cek).sum())
    # Outlier dengan aturan IQR (1.5 x IQR)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    outlier = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Missing value", int(df.isna().sum().sum()))
    kpi(c2, "Baris duplikat", n_dup)
    kpi(c3, "Total outlier (IQR)", int(outlier.sum()))
    kpi(c4, "Jumlah fitur", len(FEATURE_KEYS))
    if df.isna().sum().sum() == 0 and n_dup == 0 and int(outlier.sum()) == 0:
        st.success(
            f"Hasil pemeriksaan: dari {len(df):,} baris tidak ditemukan missing value, "
            "baris duplikat, maupun outlier (aturan IQR). Data sudah bersih, sehingga tidak ada "
            "baris yang dihapus atau diimputasi."
        )
    else:
        st.info("Ada data yang perlu ditangani, lihat rincian di bawah.")

    st.subheader("Ringkasan kualitas data per kolom")
    ringkas = pd.DataFrame({
        "Tipe": df.dtypes.astype(str),
        "Missing": df.isna().sum(),
        "Unik": df.nunique(),
        "Min": df.min(),
        "Maks": df.max(),
    })
    st.dataframe(ringkas, use_container_width=True)

    st.subheader("Langkah yang dilakukan")
    st.markdown(
        f"""
1. **Pemeriksaan data**: cek nilai hilang, duplikat, dan outlier (hasilnya di atas).
2. **Pembentukan label biner**: `quality ≥ {GOOD_THRESHOLD}` → **Baik (1)**, selain itu **Buruk (0)**.
3. **Pemisahan data**: 80% latih dan 20% uji, stratified agar proporsi kelas terjaga.
4. **Scaling**: `StandardScaler` dipakai pada model yang sensitif skala (Logistic Regression, KNN).
        """
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Label biner", "Split data", "Outlier per fitur", "Contoh scaling"]
    )

    with tab1:
        vc = y.map({1: "Baik", 0: "Buruk"}).value_counts()
        a, b = st.columns(2)
        kpi(a, "Kelas Baik", f"{vc.get('Baik', 0):,} ({y.mean():.1%})")
        kpi(b, "Kelas Buruk", f"{vc.get('Buruk', 0):,} ({1 - y.mean():.1%})")
        st.bar_chart(vc)

    with tab2:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        a, b = st.columns(2)
        kpi(a, "Data latih (80%)", f"{len(X_tr):,}")
        kpi(b, "Data uji (20%)", f"{len(X_te):,}")
        st.write(
            f"Proporsi kelas Baik: latih **{y_tr.mean():.1%}**, uji **{y_te.mean():.1%}** "
            "(terjaga berkat stratify)."
        )

    with tab3:
        st.write("Jumlah data di luar batas 1.5 × IQR untuk tiap fitur:")
        st.bar_chart(outlier.sort_values())

    with tab4:
        scaler = StandardScaler().fit(X)
        scaled = pd.DataFrame(scaler.transform(X), columns=FEATURE_KEYS)
        a, b = st.columns(2)
        with a:
            st.markdown("**Sebelum scaling**")
            st.dataframe(X.head(), use_container_width=True)
        with b:
            st.markdown("**Sesudah scaling (mean 0, std 1)**")
            st.dataframe(scaled.head().round(3), use_container_width=True)


def modelling():
    df = require_data()
    st.title("Modelling & Evaluasi")
    st.write("Empat algoritma dibandingkan pada data uji (20%, `random_state=42`).")

    results = compare_models(df)
    st.dataframe(
        results.style.format({"Accuracy": "{:.3f}", "F1": "{:.3f}", "ROC-AUC": "{:.3f}"}),
        use_container_width=True,
    )
    st.bar_chart(results.set_index("Model")[["Accuracy", "F1", "ROC-AUC"]])

    best = results.iloc[0]
    st.success(f"Model terbaik berdasarkan F1: **{best['Model']}** (F1 = {best['F1']:.3f}).")

    model = load_model()
    if model is not None and hasattr(model, "feature_importances_"):
        st.subheader("Feature importance (model yang dipakai aplikasi)")
        names = getattr(model, "feature_names_in_", FEATURE_KEYS)
        imp = pd.Series(model.feature_importances_, index=names).sort_values()
        st.bar_chart(imp)


# ---------------------------------------------------------------------
# Halaman: Penerapan
# ---------------------------------------------------------------------
def prediksi_satu():
    model = require_model()
    st.title("Prediksi Satu Wine")
    st.write("Masukkan fitur kimia wine, lalu klik **Prediksi Kualitas**.")

    with st.form("prediction_form"):
        cols = st.columns(3)
        values = {}
        for i, (key, label, default, vmin, vmax, step, fmt) in enumerate(feature_specs()):
            with cols[i % 3]:
                values[key] = st.number_input(
                    label, min_value=float(vmin), max_value=float(vmax),
                    value=float(default), step=float(step), format=fmt,
                )
        submitted = st.form_submit_button("Prediksi Kualitas", type="primary")

    if not submitted:
        return

    try:
        input_df = align_columns(pd.DataFrame([values]), model)
        pred = model.predict(input_df)[0]
    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")
        return

    st.subheader("Hasil Prediksi")
    if pred == 1:
        st.success("Kualitas wine ini diprediksi **BAIK** ✅")
    else:
        st.error("Kualitas wine ini diprediksi **BURUK** ❌")

    if hasattr(model, "predict_proba") and 1 in list(model.classes_):
        p = float(model.predict_proba(input_df)[0][list(model.classes_).index(1)])
        c1, c2 = st.columns(2)
        kpi(c1, "Probabilitas Baik", f"{p:.1%}")
        kpi(c2, "Probabilitas Buruk", f"{1 - p:.1%}")
        st.progress(p)


def prediksi_massal():
    model = require_model()
    st.title("Prediksi Massal (CSV)")
    st.write(
        "Unggah file CSV berisi 11 kolom fitur kimia (nama kolom boleh pakai spasi atau underscore, "
        "pemisah `,` atau `;`). Kolom `quality` jika ada akan diabaikan."
    )

    template = pd.DataFrame([{f[0]: f[2] for f in feature_specs()}])
    st.download_button("Unduh template CSV", template.to_csv(index=False), "template_wine.csv", "text/csv")

    file = st.file_uploader("Unggah CSV", type="csv")
    if file is None:
        return

    raw = pd.read_csv(file)
    if raw.shape[1] == 1:
        file.seek(0)
        raw = pd.read_csv(file, sep=";")

    try:
        X = align_columns(raw, model)
        out = raw.copy()
        out["prediksi"] = np.where(model.predict(X) == 1, "Baik", "Buruk")
    except Exception as e:
        st.error(f"Gagal memproses file: {e}")
        return

    c1, c2 = st.columns(2)
    kpi(c1, "Jumlah sampel", len(out))
    kpi(c2, "Diprediksi Baik", f"{(out['prediksi'] == 'Baik').mean():.1%}")
    st.dataframe(out, use_container_width=True)
    st.download_button("Unduh hasil prediksi", out.to_csv(index=False), "hasil_prediksi.csv", "text/csv")


def kesimpulan():
    df = require_data()
    best = compare_models(df).iloc[0]
    st.title("Kesimpulan & Saran")
    st.subheader("Kesimpulan")
    st.markdown(
        f"""
- Dataset terdiri dari **{len(df):,} sampel** dengan 11 fitur fisikokimia.
- Dari empat algoritma yang dibandingkan, **{best['Model']}** memberi F1 tertinggi
  (**{best['F1']:.3f}**) dengan ROC-AUC **{best['ROC-AUC']:.3f}**.
- Aplikasi dapat memprediksi kualitas wine untuk satu sampel maupun banyak sampel sekaligus.
        """
    )
    st.subheader("Saran")
    st.markdown(
        """
- Coba *hyperparameter tuning* (GridSearchCV) dan *cross-validation* untuk hasil yang lebih stabil.
- Tangani ketidakseimbangan kelas jika threshold label dinaikkan (mis. SMOTE atau `class_weight`).
- Tambahkan data wine putih atau fitur baru untuk meningkatkan generalisasi.
        """
    )


# ---------------------------------------------------------------------
# Navigasi (menu dikelompokkan di sidebar)
# ---------------------------------------------------------------------
pages = {
    "Pengantar": [
        st.Page(beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
        st.Page(eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page(prediksi_satu, title="Prediksi Satu Wine", icon=":material/wine_bar:"),
        st.Page(prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page(kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

nav = st.navigation(pages)
st.sidebar.divider()
st.sidebar.caption("Tugas Machine Learning - Kelompok X")
nav.run()