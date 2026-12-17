from pathlib import Path
import re, unicodedata
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='WomenThink', page_icon='💬', layout='centered')
ROOT = Path(__file__).resolve().parent
@st.cache_resource
def load_models():
    return {k: joblib.load(ROOT / 'models' / f'model_{k}.pkl') for k in ('text','context')}

def clean(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', s)).strip()

st.title('WomenThink.')
st.caption('Understand the emotion behind her words.')
st.info('Prototipe NLP bahasa Indonesia. Prediksi bukan kepastian tentang perasaan seseorang.')
analysis, about = st.tabs(['Analisis emosi', 'Performa & metodologi'])
with analysis:
    with st.form('analyze'):
        text = st.text_area('Pesan', placeholder='Contoh: gpp.', max_chars=1000)
        context = st.text_area('Konteks percakapan (opsional)', placeholder='Contoh: janji bertemu dibatalkan', max_chars=2000)
        submit = st.form_submit_button('Analisis emosi', type='primary', use_container_width=True)
    if submit:
        text, context = clean(text), clean(context)
        if not text:
            st.warning('Masukkan pesan terlebih dahulu.')
        else:
            model = load_models()['context' if context else 'text']
            x = f'PESAN: {text} KONTEKS: {context}' if context else text
            probs = pd.Series(model.predict_proba([x])[0], index=model.classes_).sort_values(ascending=False)
            label = probs.index[0]
            emoji = dict(Marah='😠', Kesal='😒', Kecewa='😞', Sedih='😢', Senang='😊', Rindu='🥺', Pasrah='😔', Netral='😐')
            st.subheader(f'{emoji.get(label, "💬")} {label}')
            st.metric('Skor model (belum terkalibrasi)', f'{probs.iloc[0]:.1%}')
            st.caption('Mode: teks + konteks' if context else 'Mode: teks saja')
            if not context or probs.iloc[0] < .6 or probs.iloc[0]-probs.iloc[1] < .15:
                st.warning('Interpretasi mungkin ambigu. Tambahkan konteks atau konfirmasi langsung kepada pengirim.')
            for emotion, score in probs.items():
                st.progress(float(score), text=f'{emotion} — {score:.1%}')
            st.markdown('**Saran respons**')
            st.write({'Senang':'Ikut apresiasi kabar baiknya.', 'Rindu':'Tanyakan apakah ia ingin mengobrol atau bertemu.', 'Netral':'Lanjutkan percakapan secara wajar.'}.get(label,'Tanyakan perasaannya tanpa mengasumsikan bahwa prediksi ini benar.'))
with about:
    st.subheader('Evaluasi baseline')
    metrics = pd.read_csv(ROOT/'models'/'metrics.csv')
    st.dataframe(metrics.style.format({'accuracy':'{:.2%}','macro_f1':'{:.2%}'}), hide_index=True)
    st.write('TF-IDF karakter dan kata + Logistic Regression. Delapan kelas emosi. Dataset sintetis 2.400 sampel; evaluasi pada 360 sampel sintetis.')
    st.warning('Konteks berulang lintas subset; skor evaluasi dapat terlalu optimistis. Belum divalidasi pada responden wanita atau percakapan nyata. Skor prediksi bukan probabilitas emosi manusia yang terkalibrasi.')
    st.caption('Aplikasi tidak menyimpan input ke file atau database. Jangan masukkan informasi pribadi.')
