from pathlib import Path
import json
import io
import hashlib
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models/VGG16_Transfer_Learning_Final.keras'
FILTER = ROOT / 'models/model1_xray_filterCNN.keras'
CONFIG = ROOT / 'config'
EVAL = ROOT / 'evaluation'
CLASSES = ['Avulsion fracture', 'Comminuted fracture', 'Fracture Dislocation',
           'Greenstick fracture', 'Hairline Fracture', 'Impacted fracture',
           'Longitudinal fracture', 'Normal', 'Oblique fracture',
           'Pathological fracture', 'Spiral Fracture']

st.set_page_config(page_title='Bone Break Clasification| Research Studio', layout='wide', initial_sidebar_state='expanded')
st.markdown("""
<style>
.block-container {width: 100%; max-width: 1180px; box-sizing: border-box; padding: 4.5rem clamp(1rem, 3vw, 2rem) 3rem; margin-inline: auto;}
[data-testid="stMainBlockContainer"] {min-width:0;}
[data-testid="stColumn"] {min-width:0;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.55rem;}
[data-testid="stSidebar"] hr {margin:.8rem 0;}
[data-testid="stSidebar"] {background: #e9f0f4; border-right: 1px solid #d7e3ea;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .15rem;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .35rem .55rem; border-radius: 9px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#d1e8e9; font-weight:650;}
[data-testid="stMetric"] {background:#fff; border:1px solid #dce6ec; border-radius:14px; padding:14px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-radius:16px;}
.stButton button, .stDownloadButton button {border-radius:9px; min-height:44px; font-weight:600;}
.hero {background:linear-gradient(120deg,#102b40,#155969); color:#fff; padding:clamp(18px,3vw,30px); border-radius:16px; margin-bottom:8px; box-sizing:border-box; overflow-wrap:anywhere;}
.hero h1 {color:#fff; font-size:clamp(1.65rem,3vw,2.5rem); line-height:1.15; margin:12px 0; padding:0;}
.hero p {color:#d3e8ec; max-width:700px; margin:0; line-height:1.65;}
.eyebrow {font-size:.72rem; letter-spacing:.16em; font-weight:700; color:#087f83; text-transform:uppercase;}
[data-testid="stMetricValue"] {font-size:clamp(1.15rem,2vw,1.65rem);}
[data-testid="stMetricValue"] > div {white-space:normal; overflow-wrap:anywhere;}
.hero .eyebrow {color:#9de8de;}
.brand {font-size:1.45rem; font-weight:800; letter-spacing:-.04em; color:#153448;}
.result {background:#e5f5f2; border:1px solid #c2e4de; border-radius:14px; padding:22px; margin-bottom:16px; color:#153448;}
.result h2 {font-size:1.5rem; padding:8px 0; margin:0; color:#153448;}
.result .score {font-size:2.2rem; font-weight:750; color:#087f83;}
.small-note {font-size:.83rem; color:#486477; line-height:1.5;}
.step-num {color:#087f83; font-weight:750; font-size:.8rem; letter-spacing:.08em;}
@media(max-width:640px){.hero{padding:24px}.block-container{padding-top:4rem}.result{padding:16px}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path):
    import tensorflow as tf
    return tf.keras.models.load_model(str(path), compile=False)

def read_labels(path):
    labels = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(labels, dict):
        labels = [labels[str(i)] for i in range(len(labels))]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError('Format label harus berupa daftar nama kelas.')
    return labels

def preprocess_vgg16(image):
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import preprocess_input
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    resized = tf.image.resize(rgb, (256, 256), method='bilinear').numpy()
    return np.expand_dims(preprocess_input(resized), axis=0)

def preprocess_filter(image):
    rgb = image.convert('RGB').resize((224, 224))
    return np.expand_dims(np.asarray(rgb, dtype=np.float32) / 255.0, axis=0)

def predict(model, batch, n):
    p = np.asarray(model(batch, training=False))[0]
    if p.shape != (n,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-4):
        raise ValueError(f'Output model harus berupa {n} probabilitas Softmax.')
    return p

def read_csv(name):
    p = EVAL / name
    if p.is_file():
        return pd.read_csv(p)
    return None

def show_csv(name, title):
    df = read_csv(name)
    if df is not None:
        st.subheader(title)
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button('Unduh ' + name, df.to_csv(index=False), name, 'text/csv', key=name)
    else:
        st.caption(f'Belum tersedia: {name}')

def heading(section, title, subtitle):
    st.markdown(f'<div class="eyebrow">{escape(section)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)

PAGES = ['Overview', 'X-Ray Classification', 'Model Performance', 'Fracture Library', 'About Research']
if 'navigation' not in st.session_state:
    st.session_state.navigation = PAGES[0]

def navigate(target):
    st.session_state.navigation = target

with st.sidebar:
    st.markdown('<div class="eyebrow">Research Studio</div><div class="brand">Bone Break Classification</div>', unsafe_allow_html=True)
    st.caption('VGG16 / Radiographic image classification')
    st.divider()
    page = st.radio('Workspace', PAGES, key='navigation')
    st.divider()
    st.caption('MODEL ASSETS')
    st.write('VGG16: ' + ('File tersedia' if MODEL.is_file() else 'Belum tersedia'))
    st.write('X-Ray filter: ' + ('File tersedia' if FILTER.is_file() else 'Opsional / belum tersedia'))
    st.caption('Prototipe penelitian • Bukan alat diagnosis klinis')

if page == 'Overview':
    st.markdown('<div class="hero"><div class="eyebrow">Computer vision / Research prototype</div><h1>Bone Fracture Classification</h1><p>Eksplorasi klasifikasi citra radiografi menggunakan VGG16 Transfer Learning. Dari citra masukan hingga probabilitas 11 kelas dalam satu ruang kerja penelitian.</p></div>', unsafe_allow_html=True)
    st.button('Mulai klasifikasi X-Ray', type='primary', on_click=navigate, args=('X-Ray Classification',))
    a,b,c,d = st.columns(4)
    a.metric('Kelas output', '11'); b.metric('Resolusi input', '256 × 256'); c.metric('Backbone', 'VGG16')
    with d.container(border=True):
        st.caption('Metode')
        st.markdown('**Transfer Learning**')
    st.subheader('Bagaimana sistem bekerja')
    for col, (num,title,desc) in zip(st.columns(4), [('01','Upload','Citra JPG, PNG atau BMP.'),('02','Preprocessing','RGB, bilinear resize dan mean subtraction.'),('03','Feature extraction','VGG16 dan classification head.'),('04','Prediction','Softmax, Argmax dan Top-3.')]):
        with col.container(border=True):
            st.markdown(f'<span class="step-num">STEP {num}</span>', unsafe_allow_html=True)
            st.markdown(f'**{title}**'); st.caption(desc)
    st.subheader('Research workspace')
    for col, (title,desc,target) in zip(st.columns(3), [('Model Performance','Grafik training, confusion matrix dan metrik validation.',PAGES[2]),('Fracture Library','Jelajahi 11 kelas pada dataset.',PAGES[3]),('About Research','Metode, arsitektur dan keterbatasan penelitian.',PAGES[4])]):
        with col.container(border=True):
            st.markdown(f'**{title}**'); st.write(desc)
            st.button('Buka halaman', key='go_'+target, on_click=navigate, args=(target,))
    st.info('Aplikasi ini untuk demonstrasi penelitian, bukan diagnosis medis.')

elif page == 'X-Ray Classification':
    heading('01 / Inference', 'X-Ray Classification', 'Unggah citra, jalankan model, dan eksplorasi distribusi probabilitas.')
    st.warning('Khusus penelitian. Jangan gunakan hasil untuk diagnosis atau pengobatan. Unggah hanya citra tanpa identitas pasien.')
    use_filter = FILTER.is_file()
    if not use_filter:
        st.info('Filter X-Ray tidak tersedia. Model 11 kelas tidak dapat memastikan bahwa gambar merupakan X-Ray.')
    if not MODEL.is_file():
        st.error(f'Model belum tersedia: {MODEL.name}')
    left,right = st.columns([1,1.15], gap='large')
    with left:
        with st.container(border=True):
            st.markdown('### 01 · Input image')
            st.caption('Format JPG, JPEG, PNG, BMP')
            uploaded = st.file_uploader('Pilih citra X-Ray', type=['jpg','jpeg','png','bmp'], key='xray_upload')
            image = None
            fingerprint = None
            if uploaded is not None:
                try:
                    raw = uploaded.getvalue()
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    image = Image.open(io.BytesIO(raw)).convert('RGB')
                    st.image(image, caption='Citra input', width='stretch')
                    st.caption(f'{image.width} × {image.height} px · RGB')
                except Exception as e:
                    st.error(f'Gambar tidak dapat dibaca: {e}')
            run = st.button('Klasifikasikan gambar', type='primary', width='stretch', disabled=image is None or not MODEL.is_file())
    if st.session_state.get('prediction_key') != fingerprint or image is None:
        st.session_state.pop('prediction_result', None)
        st.session_state.pop('prediction_key', None)
    with right:
        with st.container(border=True):
            st.markdown('### 02 · Prediction result')
            if run:
                st.session_state.pop('prediction_result', None)
                try:
                    with st.spinner('Menjalankan inferensi VGG16...'):
                        filter_label = None
                        if use_filter:
                            filter_labels = read_labels(CONFIG / 'class_names_model1.json')
                            if len(filter_labels) != 2:
                                raise ValueError('Filter harus memiliki dua label.')
                            fp = predict(load_model(FILTER), preprocess_filter(image), 2)
                            filter_label = filter_labels[int(np.argmax(fp))]
                            if ''.join(ch for ch in filter_label.lower() if ch.isalnum()) != 'xray':
                                st.warning('Filter tidak menerima citra sebagai X-Ray. Klasifikasi dihentikan.')
                                st.stop()
                        labels = read_labels(CONFIG / 'class_names.json')
                        if labels != CLASSES:
                            raise ValueError('Urutan label berbeda dari konfigurasi penelitian.')
                        probs = predict(load_model(MODEL), preprocess_vgg16(image), len(labels))
                        st.session_state.prediction_result = (labels, probs, filter_label)
                        st.session_state.prediction_key = fingerprint
                except Exception as e:
                    st.error(f'Gagal memproses gambar: {e}')
            result = st.session_state.get('prediction_result')
            if result is None:
                st.info('Hasil akan tampil setelah gambar diklasifikasikan.')
                st.caption('Output: kelas prediksi, probabilitas Softmax dan tiga kelas teratas.')
            else:
                labels, probs, filter_label = result
                idx = int(np.argmax(probs))
                if filter_label is not None:
                    st.caption('Prediksi filter: ' + filter_label)
                st.markdown(f'<div class="result"><div class="eyebrow">Predicted class</div><h2>{escape(labels[idx])}</h2><div class="score">{probs[idx]*100:.2f}%</div><div class="small-note">Probabilitas Softmax, bukan kepastian diagnosis.</div></div>', unsafe_allow_html=True)
                st.markdown('**Top-3 predictions**')
                for rank,i in enumerate(np.argsort(-probs, kind='stable')[:3],1):
                    st.write(f'{rank:02d} · {labels[i]} — {probs[i]*100:.2f}%')
                    st.progress(float(np.clip(probs[i],0,1)))
    result = st.session_state.get('prediction_result')
    if result is not None:
        import altair as alt
        labels,probs,_ = result
        df = pd.DataFrame({'kelas':labels,'probabilitas':probs,'persen':probs*100}).sort_values('probabilitas',ascending=False)
        with st.container(border=True):
            st.subheader('03 · Distribusi probabilitas')
            chart_tab,table_tab = st.tabs(['Probability chart','Detail table'])
            with chart_tab:
                chart = alt.Chart(df).mark_bar(cornerRadiusEnd=5).encode(y=alt.Y('kelas:N',sort='-x',title=None),x=alt.X('persen:Q',title='Probabilitas (%)',scale=alt.Scale(domain=[0,100])),color=alt.condition(alt.datum.kelas==labels[int(np.argmax(probs))],alt.value('#087F83'),alt.value('#9DBCC9')),tooltip=['kelas',alt.Tooltip('persen:Q',format='.2f')]).properties(height=350)
                st.altair_chart(chart,width='stretch')
            with table_tab:
                st.dataframe(df,hide_index=True,width='stretch',column_config={'persen':st.column_config.ProgressColumn('Probabilitas (%)',min_value=0,max_value=100,format='%.2f%%')})
            st.download_button('Unduh CSV prediksi',df.to_csv(index=False),'prediksi.csv','text/csv')

elif page == 'Model Performance':
    heading('02 / Evaluation','Model Performance','Hasil validation dari Kaggle, bukan metrik gambar yang diunggah.')
    st.warning('Pastikan split training dan validation tidak overlap dan seluruh file berasal dari eksperimen serta model yang sama.')
    summary = read_csv('ringkasan_prediksi.csv')
    cols = st.columns(3)
    for col,key,label in zip(cols,['jumlah_data','accuracy','top3_accuracy'],['Jumlah gambar','Accuracy','Top-3 Accuracy']):
        value = '—'
        if summary is not None and not summary.empty and key in summary:
            v = summary.iloc[0][key]
            if pd.notna(v): value = str(int(v)) if key=='jumlah_data' else f'{float(v):.2%}'
        col.metric(label,value)
    curves,matrix,metrics = st.tabs(['Learning curves','Confusion matrix','Evaluation tables'])
    with curves:
        import altair as alt
        history = read_csv('training_history.csv')
        if history is not None and 'epoch' in history:
            for col,(title,fields) in zip(st.columns(2), [('Training & Validation Loss',['loss','val_loss']),('Training & Validation Accuracy',['accuracy','val_accuracy'])]):
                with col.container(border=True):
                    st.markdown(f'**{title}**')
                    if all(c in history for c in fields):
                        long = history[['epoch']+fields].melt('epoch',var_name='series',value_name='value')
                        chart = alt.Chart(long).mark_line(strokeWidth=2.5).encode(x=alt.X('epoch:Q',title='Epoch'),y=alt.Y('value:Q',title=None),color=alt.Color('series:N',scale=alt.Scale(range=['#087F83','#D88A4A'])),tooltip=['epoch','series',alt.Tooltip('value:Q',format='.4f')]).properties(height=270)
                        st.altair_chart(chart,width='stretch')
                    else: st.caption('Kolom training history belum lengkap.')
        else: st.info('training_history.csv belum tersedia.')
    with matrix:
        if (EVAL/'confusion_matrix_11x11.png').is_file():
            st.image(str(EVAL/'confusion_matrix_11x11.png'),caption='Baris: kelas asli · Kolom: kelas prediksi')
        show_csv('confusion_matrix_11x11.csv','Confusion Matrix 11 × 11')
    with metrics:
        show_csv('precision_recall_f1_per_kelas.csv','Metrik per kelas')
        show_csv('metrik_macro_micro_weighted.csv','Macro, Micro, Weighted Average')
        show_csv('classification_report.csv','Classification Report')

elif page == 'Fracture Library':
    heading('03 / Dataset','Fracture Library','Kenali kategori pada dataset penelitian.')
    descriptions = ['Fragmen tulang tertarik oleh tendon atau ligamen.', 'Tulang pecah menjadi beberapa fragmen.', 'Fraktur disertai dislokasi sendi.', 'Fraktur tidak lengkap, sering pada anak.', 'Retakan tipis pada tulang.', 'Fragmen tulang terdorong masuk satu sama lain.', 'Garis fraktur searah sumbu panjang tulang.', 'Kelas normal dalam dataset.', 'Garis fraktur miring.', 'Fraktur pada tulang yang melemah akibat penyakit.', 'Garis fraktur berpola spiral akibat gaya rotasi.']
    search = st.text_input('Cari kelas',placeholder='Misalnya: Oblique')
    items = [(i,label,desc) for i,(label,desc) in enumerate(zip(CLASSES,descriptions)) if search.lower() in label.lower()]
    for start in range(0,len(items),3):
        for col,(i,label,desc) in zip(st.columns(3),items[start:start+3]):
            with col.container(border=True):
                st.markdown(f'<div class="eyebrow">Class {i:02d}</div>',unsafe_allow_html=True)
                st.markdown(f'**{label}**')
                sample = ROOT/'assets/samples'/f'{i:02d}.png'
                if sample.is_file(): st.image(str(sample),caption='Contoh dataset',width='stretch')
                else: st.caption('Citra contoh belum tersedia')
                st.write(desc)
    if not items: st.info('Tidak ada kelas yang cocok.')
    st.caption('Deskripsi edukatif; bukan pedoman diagnosis.')

else:
    heading('04 / Methodology','About Research','Arsitektur, preprocessing dan ruang lingkup penelitian.')
    st.markdown('<div class="hero"><div class="eyebrow">Research title</div><h1>VGG16 Transfer Learning</h1><p>for Bone Fracture Classification Using X-Ray Images</p></div>',unsafe_allow_html=True)
    a,b = st.columns(2,gap='large')
    with a.container(border=True):
        st.subheader('Preprocessing')
        st.write('RGB → Resize bilinear 256 × 256 → BGR → ImageNet mean subtraction')
        st.dataframe(pd.DataFrame({'Channel':['B','G','R'],'Mean':[103.939,116.779,123.680]}),hide_index=True,width='stretch')
    with b.container(border=True):
        st.subheader('Classification head')
        for layer in ['VGG16 feature extractor','Global Average Pooling','Dense 128 + ReLU','Batch Normalization','Dropout','Dense 11 + Softmax']:
            st.write(layer)
    st.subheader('Research limitations')
    st.write('Dataset terbatas, kemungkinan bias dan kemiripan antarkelas. Validasi independen diperlukan sebelum penggunaan klinis.')
