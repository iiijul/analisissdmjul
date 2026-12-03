# IBM HR Analytics & Attrition Risk Predictor

Analisis Risiko Resign Karyawan & Simulator Retensi SDM (Kaggle → Google Colab → GitHub → Streamlit Community Cloud)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iiijul/analisissdmjul/blob/main/hr_attrition_colab_github_streamlit.ipynb)
[![Panduan PDF](https://img.shields.io/badge/Panduan%20Replikasi-PDF-D93025?style=flat&logo=adobeacrobatreader&logoColor=white)](https://github.com/iiijul/analisissdmjul/blob/main/Panduan_Replikasi_Project.pdf)
[![Streamlit](https://img.shields.io/badge/Deploy-Streamlit%20Community%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://share.streamlit.io)

---

## Ringkasan Proyek

- **Dataset Kaggle:** [`pavansubhasht/ibm-hr-analytics-attrition-dataset`](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) — 1.470 data karyawan (35 kolom) dengan tingkat attrition (resign) sebesar 16,12%.
- **Output Model:** `models/attrition_model.joblib & models/model_comparison.json`
- Model terpilih: **Random Forest** (threshold `0.40`) berdasarkan *CV Composite HR Score* (50% ROC-AUC + 50% F1 Resign)
- 5-Fold Stratified CV (X_train): ROC-AUC **80,00%**, Recall Resign **55,79%**, F1 **49,19%**
- Holdout Test (20%): ROC-AUC **77,54%**, Recall Resign **59,57%**, Akurasi **79,25%**

### Fitur Dashboard 4-Tab (`app.py`)
1. **Ringkasan & EDA** — Kualitas data HR, tingkat attrition, dan faktor pendorong utama resign.
2. **Dashboard Analitik** — Filter departemen/jabatan/lembur, 4 KPI utama, dan 4 grafik Plotly.
3. **Modeling & Simulator** — Perbandingan 4 model (5-Fold CV bebas leakage), Holdout Test, dan simulator risiko resign.
4. **Data & Cara Replikasi** — Pratinjau data terfilter, unduh CSV, dan panduan replikasi lengkap.

---

## Cara Replikasi Cepat (Plug-and-Play di Google Colab, Tanpa Install Python)

Anda tidak perlu menginstal Python di laptop. Cukup ikuti 4 langkah ini:

1. **Siapkan Repository Kosong di GitHub**
   - Buat repository baru di akun GitHub Anda (misal: `analisissdmjul`) — **jangan centang** *"Add a README file"*.
   - Buat Personal Access Token (PAT) di **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens**:
     - Pada **Repository access**, pilih **Only select repositories** → pilih repo baru Anda.
     - Buka dropdown **Permissions → Repository permissions → Contents** → ubah menjadi **Read and write** → klik **Generate token**, lalu **langsung salin tokennya** (`github_pat_...`) karena hanya tampil sekali.

2. **Buka Notebook & Simpan `GITHUB_TOKEN`**
   - Klik tombol **Open in Colab** di bagian atas halaman ini. *(Jika saat menjalankan sel muncul pop-up "This notebook was not authored by Google", klik **Run anyway**.)*
   - Klik ikon kunci (**Secrets**) di sidebar kiri Google Colab → tambahkan secret bernama `GITHUB_TOKEN` berisi token yang baru disalin → **aktifkan sakelar *Notebook access***.

3. **Isi Form Cell 0 & Jalankan Semua Sel**
   - Pada **Cell 0 (`Konfigurasi GitHub Anda`)**, isi `TARGET_USER` (username GitHub Anda) dan `TARGET_REPO` (nama repo kosong Anda). **Anda HANYA perlu mengisi Cell 0 — jangan ubah kode di Cell 1 sampai sel terakhir.**
   - Klik **Runtime → Run all** (atau jalankan sel satu per satu). Notebook otomatis meng-clone template lengkap (termasuk `app.py`, `requirements.txt`, dan `.streamlit/config.toml`), mengunduh dataset Kaggle, melatih model, lalu mem-push semuanya ke repo GitHub Anda dengan aman.

4. **Deploy Gratis ke Streamlit Community Cloud**
   - Buka [share.streamlit.io](https://share.streamlit.io) → login dengan GitHub → klik **Create app → Deploy a public app from GitHub**.
   - Pilih Repository `<username_anda>/analisissdmjul`, Branch `main`, Main file path `app.py`, lalu klik **Deploy!**.

> Ingin panduan bergambar/cetak langkah demi langkah dari nol? Baca [`Panduan_Replikasi_Project.pdf`](Panduan_Replikasi_Project.pdf).

---

## Troubleshooting Cepat

| Pesan Error | Penyebab | Solusi |
| :--- | :--- | :--- |
| `TARGET_USER belum diisi` | Form Cell 0 belum diisi | Isi username GitHub Anda di Cell 0, jalankan ulang Cell 0, lalu jalankan sel Push |
| `SecretNotFoundError` / gagal baca `GITHUB_TOKEN` | Secret belum dibuat atau akses notebook belum aktif | Buka ikon kunci (Secrets) di Colab, pastikan nama tepat `GITHUB_TOKEN` dan sakelar *Notebook access* **ON** |
| `403 Permission Denied` | Token tidak punya izin tulis atau `TARGET_USER` salah | Cek Fine-grained PAT: pilih repo target dan ubah izin **Contents** menjadi **Read and write** |
| `404 Repository Not Found` | Repo belum dibuat di GitHub atau salah eja | Buat repo terlebih dahulu di GitHub dan samakan ejaan `TARGET_REPO` |
| `fetch first` / `non-fast-forward` | Repo baru di GitHub sudah berisi README/commit awal | Centang `FORCE_PUSH_NEW_REPO = True` di Cell 0, jalankan ulang Cell 0, lalu jalankan sel Push |

---

## Menjalankan Secara Lokal (Opsional)

```bash
git clone https://github.com/iiijul/analisissdmjul.git
cd analisissdmjul
pip install -r requirements.txt
streamlit run app.py
```

---

## Struktur Repository

```text
analisissdmjul/
├── app.py                              # Aplikasi Streamlit 4-tab (Light/Dark Mode)
├── hr_attrition_colab_github_streamlit.ipynb  # Notebook end-to-end Google Colab
├── Panduan_Replikasi_Project.pdf       # Panduan replikasi lengkap untuk pemula
├── requirements.txt                    # Daftar dependensi Python
├── .streamlit/config.toml              # Konfigurasi tema dasar Light Mode
├── data/                               # Dataset CSV hasil akuisisi Kaggle
└── models/                             # Model terlatih (.joblib) & metadata benchmark
```
