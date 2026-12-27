# Analisis Sentimen Ulasan Pengguna Aplikasi WhatsApp Menggunakan LSTM dan GRU

Aplikasi web berbasis **Deep Learning** untuk mengklasifikasikan sentimen ulasan Google Play Store aplikasi **WhatsApp** (bahasa Inggris), membandingkan performa arsitektur **LSTM** dan **GRU**, serta menampilkan interpretasi kata pemicu prediksi menggunakan **Explainable AI (LIME)**.

* **Nama:** Fandy Rohman Sifa Aminulloh
* **NIM:** 202310370311241
* **Mata Kuliah:** Ujian Akhir Praktikum (UAP) Machine Learning — Kelas C
* **Institusi:** Universitas Muhammadiyah Malang (UMM)
* **Tema / Tipe Data:** Technology (`Text Data`)
* **Dataset:** [Whatssap Reviews Daily Updated (Kaggle)](https://www.kaggle.com/datasets/ashishkumarak/whatssap-reviews-daily-updated)
* **Repositori:** https://github.com/PanDiy2022/uap-ml-whatsapp-sentiment
* **Live Demo:** https://whatsapp-sentiment-lstm-gru.streamlit.app/

---

## 1. Project Description

Ulasan pengguna di Google Play Store berisi umpan balik langsung terkait kualitas aplikasi, pembaruan fitur, dan kendala teknis. Proyek ini bertujuan untuk:

1. Membangun pipeline pemrosesan teks (*preprocessing*, *balancing*, tokenisasi) dari dataset ulasan WhatsApp berskala besar (**1.845.152 baris mentah**, rentang **8 Januari 2014 – 25 Desember 2026**).
2. Membandingkan performa **LSTM** dan **GRU** pada klasifikasi sentimen dengan kondisi data serta *hyperparameter* yang setara.
3. Mengurangi *overfitting* dan *label noise* melalui eksperimen lanjutan (dari baseline 3 kelas ke model *improved* biner + regularisasi).
4. Menyediakan aplikasi web interaktif dengan fitur **prediksi satuan**, **perbandingan side-by-side**, **uji batch CSV**, **dashboard evaluasi**, serta **XAI berbasis LIME**.

### Ringkasan Dataset

* **Sumber:** Kaggle — `ashishkumarak/whatssap-reviews-daily-updated` (`whatssap_reviews.csv`, 250,41 MB, 8 kolom).
* **Distribusi Mentah (1.845.017 ulasan valid):**
  * Negatif (Score 1–2): **403.568** (21,87%) — Score 1: 319.401 | Score 2: 84.167
  * Netral (Score 3): **108.238** (5,87%)
  * Positif (Score 4–5): **1.333.211** (72,26%) — Score 4: 167.762 | Score 5: 1.165.449
* **Preprocessing Utama:** Penghapusan *missing values* dan duplikat `reviewId`, penyaringan ulasan dominan karakter ASCII/Latin, *case folding*, penghapusan URL dan simbol, ekspansi kontraksi negasi (`can't` → `cannot`, `don't` → `do not`, `it's` → `it is`), penyaringan panjang 3–100 kata, penghapusan teks identik berlabel konflik, serta **tanpa menghapus stopwords** agar kata negasi tetap terjaga.
* **Dataset Final (Eksperimen 2):** **120.000 ulasan biner seimbang** (60.000 Negatif + 60.000 Positif), dibagi secara *stratified* menjadi **96.000 Train (80%)**, **12.000 Validation (10%)**, dan **12.000 Test (10%)**.

![Distribusi Rating Mentah](artifacts/eda_distribution.png)
![Distribusi Biner Sebelum dan Sesudah Balancing](artifacts/eda_before_after_balancing.png)

---

## 2. Installation Steps

Aplikasi menggunakan **Python 3.12** (direkomendasikan untuk kompatibilitas TensorFlow).

### Windows (PowerShell)

```powershell
git clone [https://github.com/PanDiy2022/uap-ml-whatsapp-sentiment.git](https://github.com/PanDiy2022/uap-ml-whatsapp-sentiment.git)
cd uap-ml-whatsapp-sentiment

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

### Linux / macOS (Bash)

```bash
git clone [https://github.com/PanDiy2022/uap-ml-whatsapp-sentiment.git](https://github.com/PanDiy2022/uap-ml-whatsapp-sentiment.git)
cd uap-ml-whatsapp-sentiment

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

Setelah server berjalan, buka alamat lokal `http://localhost:8501` di browser.

### Struktur Proyek

```text
uap-ml-whatsapp-sentiment/
├── .streamlit/
│   └── config.toml                # Tema dark slate & aksen emerald
├── artifacts/
│   ├── model_lstm.keras           # Model LSTM final (tanpa optimizer state)
│   ├── model_gru.keras            # Model GRU final (tanpa optimizer state)
│   ├── model_lstm.weights.h5      # Cadangan bobot LSTM
│   ├── model_gru.weights.h5       # Cadangan bobot GRU
│   ├── word_index.json            # Kosakata hasil build dari data train
│   ├── model_metadata.json        # Konfigurasi arsitektur, metrik, & histori
│   ├── model_comparison.csv       # Tabel metrik evaluasi akhir
│   ├── sample_test_reviews.csv    # Sampel test set untuk uji batch
│   └── *.png                      # Grafik EDA & evaluasi
├── notebooks/
│   └── UAP_ML_WhatsApp_LSTM_GRU.ipynb
├── app.py                         # Aplikasi web Streamlit + LIME
├── requirements.txt
└──
