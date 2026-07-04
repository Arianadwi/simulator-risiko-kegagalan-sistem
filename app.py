import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ======================================================
# KONFIGURASI HALAMAN
# ======================================================
st.set_page_config(
    page_title="Simulator Risiko Kegagalan Sistem",
    layout="centered"
)

# ======================================================
# LOAD MODEL
# ======================================================
model = joblib.load("model_risiko_v1.joblib")
scaler = joblib.load("scaler_risiko_v1.joblib")

# ======================================================
# CUSTOM CSS
# ======================================================
st.markdown("""
<style>

/* Background */
.stApp{
    background: linear-gradient(135deg,#FFE4EC,#FFD6E7,#FFF8FA);
}

/* Card */
.main .block-container{
    max-width:750px;
    background:#FFFFFF;
    padding:40px;
    border-radius:20px;
    margin-top:30px;
    box-shadow:0px 8px 25px rgba(0,0,0,.08);
}

/* Semua teks */
body,
p,
label,
span,
div,
small{
    color:#222222 !important;
}

/* Judul */
h1{
    color:#C2185B !important;
    text-align:center;
    font-weight:700;
}

/* Subtitle */
.subtitle{
    color:#444444 !important;
    text-align:center;
    font-size:18px;
    margin-bottom:25px;
}

/* Heading */
h2,h3{
    color:#C2185B !important;
}

/* Label Input */
[data-testid="stWidgetLabel"] p{
    color:#222222 !important;
    font-size:17px;
    font-weight:600;
}

/* Number Input */
input{
    color:#222222 !important;
    background:white !important;
    font-weight:600;
}

/* Button */
.stButton>button{
    width:100%;
    height:52px;
    border:none;
    border-radius:12px;
    background:linear-gradient(90deg,#F8A5C2,#F78FB3);
    color:white;
    font-size:18px;
    font-weight:bold;
}

.stButton>button:hover{
    background:linear-gradient(90deg,#F78FB3,#EC407A);
}

/* Success */
[data-testid="stSuccess"]{
    color:#222222 !important;
}

/* Info */
[data-testid="stInfo"]{
    color:#222222 !important;
}

/* Warning */
[data-testid="stWarning"]{
    color:#222222 !important;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# JUDUL
# ======================================================
st.markdown(
"""
<h1>Simulator Risiko Kegagalan Sistem</h1>

<div class="subtitle">
Masukkan nilai suhu dan getaran mesin untuk memprediksi risiko kegagalan sistem menggunakan model Machine Learning.
</div>
""",
unsafe_allow_html=True
)

st.divider()

# ======================================================
# INPUT
# ======================================================
suhu = st.number_input(
    "Suhu Mesin",
    min_value=0.0,
    value=80.0,
    step=1.0
)

getaran = st.number_input(
    "Getaran Mesin",
    min_value=0.0,
    value=5.0,
    step=1.0
)

# ======================================================
# MONITORING INPUT
# ======================================================
if suhu > 120 or suhu < 10:
    st.warning(
        "Input suhu berada di luar rentang data pelatihan."
    )

if getaran > 20:
    st.warning(
        "Input getaran berada di luar rentang data pelatihan."
    )

# ======================================================
# DATA DRIFT
# ======================================================
def check_data_drift(new_data, train_mean, threshold=2.0):

    drift = abs(
        np.mean(new_data) -
        np.mean(train_mean)
    )

    if drift > threshold:
        return f"WARNING : Drift terdeteksi ({drift:.2f})"

    return "Sistem Stabil"

# ======================================================
# ANONYMIZATION
# ======================================================
def clean_sensitive_data(df_input):

    cols_to_remove = [
        "Nama_Operator",
        "NIK_Petugas"
    ]

    return df_input.drop(
        columns=[
            c for c in cols_to_remove
            if c in df_input.columns
        ]
    )

# ======================================================
# PREDIKSI
# ======================================================
if st.button("Prediksi"):

    raw_input = pd.DataFrame({
        "Nama_Operator":["Operator"],
        "Suhu":[suhu],
        "Getaran":[getaran]
    })

    final_input = clean_sensitive_data(raw_input)

    data = final_input.values

    data_scaled = scaler.transform(data)

    hasil = model.predict(data_scaled)

    st.success(
        f"Hasil Risiko : {hasil[0]:.2f}"
    )

    train_mean_ref = np.mean([
        [60,2],
        [70,4],
        [80,6],
        [90,8],
        [100,10]
    ])

    status = check_data_drift(
        data,
        train_mean_ref
    )

    st.info(status)

# ======================================================
# ETHICAL AUDIT
# ======================================================
st.divider()

st.subheader("Keterbatasan Model")

st.write("""
Model ini dibangun menggunakan data historis sederhana sehingga hasil prediksi hanya valid apabila data baru masih memiliki karakteristik yang serupa dengan data pelatihan. Apabila terjadi perubahan distribusi data (data drift) secara signifikan, model perlu diperbarui melalui proses pelatihan ulang agar akurasi tetap terjaga.
""")

st.subheader("Etika Penggunaan")

st.write("""
Aplikasi ini tidak menggunakan informasi identitas pribadi seperti nama atau NIK dalam proses prediksi. Data sensitif dihapus terlebih dahulu (anonymization) sehingga keputusan model hanya didasarkan pada parameter teknis mesin.
""")

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")

st.markdown(
"""
<div style="text-align:center;color:gray;">
By Ariana Dwi Herlinawati
</div>
""",
unsafe_allow_html=True
)