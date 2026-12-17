# WomenThink
Prototipe klasifikasi emosi teks Indonesia. Model baseline sintetis, bukan alat membaca pikiran.

## Lokal
Python 3.12: `pip install -r requirements.txt`, lalu `streamlit run app.py`.

## Render
Ekstrak ZIP, upload semua isi folder WomenThink ke root repository GitHub (termasuk .streamlit). Buat Web Service dari repo. Build: `pip install -r requirements.txt`. Start: `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT`. Set PYTHON_VERSION=3.12.8. Pilih Free jika tersedia. Alternatif: gunakan Blueprint render.yaml.

Model disertakan, tidak perlu training ulang. Jangan memuat pickle dari sumber tak tepercaya. Jika mengganti model hasil Colab, sesuaikan versi scikit-learn dengan metadata.json. Dataset sintetis dan konteks berulang; hasil tidak membuktikan generalisasi pada wanita.
