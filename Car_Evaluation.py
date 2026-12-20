import io
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

NAMA_KELOMPOK = 'Kelompok 7'
KUARTER_A, KUARTER_B = 'A', 'B'
DAFTAR_KUARTER = [KUARTER_A, KUARTER_B]
FILE_LOKAL = {KUARTER_A: 'Kuarter_A_80.xlsx',   # 80% -> data latih (training)
              KUARTER_B: 'Kuarter_B_20.xlsx'}   # 20% -> data validasi


class AnalisisCar:
    NAMA_KOLOM = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
    FITUR = NAMA_KOLOM[:-1]
    URUTAN_KELAS = ['unacc', 'acc', 'good', 'vgood']
    URUTAN_LEVEL = ['low', 'med', 'high', 'vhigh']
    URUTAN_SAFETY = ['low', 'med', 'high']
    WARNA_KELAS = ['#ef4444', '#f59e0b', '#38bdf8', '#22c55e']
    KRITERIA_A = 'buying=low & safety=high'
    KRITERIA_B = 'buying=low & safety=high & class=acc'
    JUDUL_PERBANDINGAN = ('Perbandingan jumlah mobil yang memenuhi kriteria, '
                          'Kuarter: A vs Kuarter: B')
    CATATAN_SIMULASI = (
        'Catatan: Kuarter: A (80%) dan Kuarter: B (20%) hanya simulasi dari pembagian acak. '
        'Dataset asli tidak mencantumkan waktu atau penjualan. Karena ukuran kedua file '
        'berbeda, bandingkan persentasenya, bukan jumlah mentahnya.'
    )

    def __init__(self, df):
        self.df = df
        self.daftar_kuarter = sorted(df['kuarter'].unique())

    @staticmethod
    def baca_excel(sumber, kuarter):
        if isinstance(sumber, bytes):
            sumber = io.BytesIO(sumber)
        df = pd.read_excel(sumber, header=None, names=AnalisisCar.NAMA_KOLOM,
                           engine='openpyxl').dropna(how='all')
        for kolom in AnalisisCar.NAMA_KOLOM:
            df[kolom] = (df[kolom].astype('string').str.strip().str.lower()
                         .str.replace(r'\.1$', '', regex=True))
        df = df[df['buying'] != 'buying'].dropna(subset=AnalisisCar.NAMA_KOLOM)
        df = df.reset_index(drop=True)
        df['kuarter'] = str(kuarter)
        return df

    @staticmethod
    def gabung(daftar_df):
        return pd.concat(daftar_df, ignore_index=True)

    def validasi(self):
        masalah = []
        if self.df.empty:
            return ['Dataset tidak memiliki data valid.']
        nilai_valid = {
            'buying': ['low', 'med', 'high', 'vhigh'],
            'maint': ['low', 'med', 'high', 'vhigh'],
            'doors': ['2', '3', '4', '5more'],
            'persons': ['2', '4', 'more'],
            'lug_boot': ['small', 'med', 'big'],
            'safety': ['low', 'med', 'high'],
            'class': self.URUTAN_KELAS,
        }
        for kolom, pilihan in nilai_valid.items():
            if not self.df[kolom].isin(pilihan).all():
                contoh = self.df.loc[~self.df[kolom].isin(pilihan), kolom].unique().tolist()
                masalah.append(f'Kolom {kolom} memiliki nilai tidak dikenal: {contoh[:5]}')
        return masalah

    def baris_kembar(self):
        return int(self.df.duplicated(subset=self.NAMA_KOLOM, keep=False).sum())

    def jumlah_per_kuarter(self):
        return self.df['kuarter'].value_counts().sort_index()

    def jumlah_kelas(self):
        return self.df['class'].value_counts().reindex(self.URUTAN_KELAS, fill_value=0)

    def persen_unacc(self):
        n = int((self.df['class'] == 'unacc').sum())
        return n, n / len(self.df) * 100

    def _urutan(self, kolom):
        return self.URUTAN_SAFETY if kolom == 'safety' else self.URUTAN_LEVEL

    def tabel_silang(self, kolom, persen=False):
        tabel = pd.crosstab(self.df[kolom], self.df['class'],
                            normalize='index' if persen else False)
        if persen:
            tabel *= 100
        return tabel.reindex(index=self._urutan(kolom),
                             columns=self.URUTAN_KELAS, fill_value=0)

    def safety_high_unacc(self):
        tinggi = self.df[self.df['safety'] == 'high']
        return int((tinggi['class'] == 'unacc').sum()), len(tinggi)

    def mobil_bagus(self):
        return self.df[self.df['class'].isin(['good', 'vgood'])]

    def ciri_khas(self):
        bagus = self.mobil_bagus()
        return {k: bagus[k].value_counts() for k in self.FITUR}

    def safety_low(self):
        rendah = self.df[self.df['safety'] == 'low']
        return len(rendah), int((rendah['class'] == 'unacc').sum())

    def buying_low(self):
        murah = self.df[self.df['buying'] == 'low']
        n_unacc = int((murah['class'] == 'unacc').sum())
        return len(murah), n_unacc, n_unacc / len(murah) * 100 if len(murah) else 0.0

    def rekomendasi(self, harga, kuarter='Semua'):
        pilih = self.df[(self.df['buying'] == harga) &
                        (self.df['class'].isin(['good', 'vgood']))].copy()
        if kuarter != 'Semua':
            pilih = pilih[pilih['kuarter'] == kuarter]
        if pilih.empty:
            return pilih
        pilih['_kelas'] = pilih['class'].map({'vgood': 0, 'good': 1})
        pilih['_maint'] = pilih['maint'].map({'low': 0, 'med': 1, 'high': 2, 'vhigh': 3})
        return pilih.sort_values(['_kelas', '_maint'])[self.NAMA_KOLOM + ['kuarter']]

    def kriteria_per_kuarter(self):
        a = self.df[(self.df['buying'] == 'low') & (self.df['safety'] == 'high')]
        b = a[a['class'] == 'acc']
        return pd.DataFrame({self.KRITERIA_A: a['kuarter'].value_counts(),
                             self.KRITERIA_B: b['kuarter'].value_counts()}).reindex(
                                 self.daftar_kuarter).fillna(0).astype(int)

    def persen_kriteria_per_kuarter(self):
        return self.kriteria_per_kuarter().div(self.jumlah_per_kuarter(), axis=0) * 100

    def detail_kelas_per_kuarter(self):
        a = self.df[(self.df['buying'] == 'low') & (self.df['safety'] == 'high')]
        return pd.crosstab(a['kuarter'], a['class']).reindex(
            index=self.daftar_kuarter, columns=self.URUTAN_KELAS, fill_value=0)

    def sebaran_buying_per_kuarter(self):
        return pd.crosstab(self.df['kuarter'], self.df['buying']).reindex(
            index=self.daftar_kuarter, columns=self.URUTAN_LEVEL, fill_value=0)

    def ringkas_perbandingan(self):
        persen = self.persen_kriteria_per_kuarter()
        return [f'Kuarter: {kuarter}: {nilai[self.KRITERIA_A]} mobil '
                f'({persen.loc[kuarter, self.KRITERIA_A]:.2f}%) memenuhi {self.KRITERIA_A}, '
                f'{nilai[self.KRITERIA_B]} di antaranya class=acc.'
                for kuarter, nilai in self.kriteria_per_kuarter().iterrows()]

    def penjelasan_perbedaan(self):
        ukuran = self.jumlah_per_kuarter()
        isi = '; '.join(f'Kuarter: {k} berisi {ukuran[k]} baris' for k in self.daftar_kuarter)
        return (isi + '. Perbedaan jumlah terutama berasal dari ukuran pembagian acak 80/20, '
                'bukan perubahan pasar.')

    def kesimpulan(self):
        total = len(self.df)
        baik = len(self.mobil_bagus())
        n_unacc, p_unacc = self.persen_unacc()
        n_low, n_low_unacc = self.safety_low()
        _, _, p_murah = self.buying_low()
        return [
            f'Dari {total:,} kombinasi mobil, {baik:,} ({baik / total * 100:.2f}%) '
            f'Good/Very Good dan {n_unacc:,} ({p_unacc:.2f}%) Unacceptable.',
            f'Dari {n_low:,} mobil safety rendah, {n_low_unacc:,} '
            f'({n_low_unacc / n_low * 100 if n_low else 0:.2f}%) Unacceptable.',
            f'Sebanyak {p_murah:.2f}% mobil buying=low tetap Unacceptable.'
        ] + self.ringkas_perbandingan() + [self.CATATAN_SIMULASI]

    def rekap_teks(self):
        n_unacc, p_unacc = self.persen_unacc()
        a, b = self.safety_high_unacc()
        n_low, n_low_unacc = self.safety_low()
        n_murah, murah_unacc, p_murah = self.buying_low()
        baris = [
            f'Total data: {len(self.df)} {self.jumlah_per_kuarter().to_dict()}',
            f'Jumlah per kelas: {self.jumlah_kelas().to_dict()}',
            f'Persen unacc: {p_unacc:.2f}% ({n_unacc})',
            f'Safety=high -> unacc: {a} dari {b}',
            f'Good/vgood: {len(self.mobil_bagus())}',
            f'Safety=low -> unacc: {n_low_unacc} dari {n_low}',
            f'Buying=low -> unacc: {murah_unacc} dari {n_murah} ({p_murah:.2f}%)',
            '', self.JUDUL_PERBANDINGAN
        ] + self.ringkas_perbandingan() + ['', self.CATATAN_SIMULASI]
        return '\n'.join(baris) + '\n'

    def _style_ax(self, ax, title, xlabel, ylabel):
        fig = ax.figure
        fig.patch.set_facecolor('#1e293b')
        ax.set_facecolor('#0f172a')
        ax.set_title(title, color='#f8fafc', fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel(xlabel, color='#cbd5e1', fontsize=9)
        ax.set_ylabel(ylabel, color='#cbd5e1', fontsize=9)
        ax.tick_params(colors='#cbd5e1', labelsize=8.5)
        ax.grid(axis='y', linestyle='--', alpha=0.25, color='#94a3b8')
        for spine in ax.spines.values():
            spine.set_color('#334155')

    def grafik_distribusi(self):
        jumlah = self.jumlah_kelas()
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        batang = ax.bar(jumlah.index, jumlah.values, color=self.WARNA_KELAS, width=0.55)
        ax.bar_label(batang, color='#f8fafc', fontsize=8.5, padding=3)
        self._style_ax(ax, 'Distribusi Kelas Mobil (Gabungan)', 'Kelas', 'Jumlah mobil')
        fig.tight_layout()
        return fig

    def grafik_tabel(self, tabel, judul, xlabel, ylabel):
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        tabel.plot(kind='bar', ax=ax, color=self.WARNA_KELAS, width=0.72)
        self._style_ax(ax, judul, xlabel, ylabel)
        ax.tick_params(axis='x', rotation=0)
        leg = ax.legend(title='Kelas', loc='upper left', bbox_to_anchor=(1.02, 1),
                        facecolor='#1e293b', edgecolor='#334155', fontsize=8)
        if leg and leg.get_title():
            leg.get_title().set_color('#f8fafc')
            leg.get_title().set_fontsize(8.5)
        for text in leg.get_texts() if leg else []:
            text.set_color('#e2e8f0')
        fig.tight_layout()
        return fig

    def grafik_perbandingan(self, hasil):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        hasil.plot(kind='bar', ax=ax, color=['#38bdf8', '#22c55e'], width=0.6)
        for wadah in ax.containers:
            ax.bar_label(wadah, color='#f8fafc', fontsize=8.5, padding=3)
        self._style_ax(ax, 'Jumlah Mobil Memenuhi Kriteria (Simulasi)', 'Kuarter', 'Jumlah')
        ax.tick_params(axis='x', rotation=0)
        leg = ax.legend(title='Kriteria', loc='upper left', bbox_to_anchor=(1.02, 1),
                        facecolor='#1e293b', edgecolor='#334155', fontsize=8)
        if leg and leg.get_title():
            leg.get_title().set_color('#f8fafc')
            leg.get_title().set_fontsize(8.5)
        for text in leg.get_texts() if leg else []:
            text.set_color('#e2e8f0')
        fig.tight_layout()
        return fig


class ModelDecisionTree:
    """Dilatih HANYA dengan Kuarter: A (80%), divalidasi HANYA dengan Kuarter: B (20%).
    Kolom kuarter tidak ikut memprediksi kelas."""

    def __init__(self, df_latih, df_validasi, max_depth=8, min_samples_leaf=1):
        self.fitur = AnalisisCar.FITUR
        self.X_train = df_latih[self.fitur].astype(str)
        self.y_train = df_latih['class'].astype(str)
        self.X_val = df_validasi[self.fitur].astype(str)
        self.y_val = df_validasi['class'].astype(str)
        self.pipeline = Pipeline([
            ('encoder', ColumnTransformer([
                ('kategori', OneHotEncoder(handle_unknown='ignore'), self.fitur)
            ])),
            ('pohon', DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42))
        ])
        self.pipeline.fit(self.X_train, self.y_train)
        self.prediksi_val = self.pipeline.predict(self.X_val)

    def evaluasi(self):
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_val, self.prediksi_val, average='weighted', zero_division=0)
        return {'Accuracy': accuracy_score(self.y_val, self.prediksi_val),
                'Precision': precision, 'Recall': recall, 'F1-score': f1}

    def laporan(self):
        return pd.DataFrame(classification_report(
            self.y_val, self.prediksi_val, output_dict=True, zero_division=0)).T

    def confusion_figure(self):
        urutan = AnalisisCar.URUTAN_KELAS
        matriks = confusion_matrix(self.y_val, self.prediksi_val, labels=urutan)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        fig.patch.set_facecolor('#1e293b')
        ConfusionMatrixDisplay(matriks, display_labels=urutan).plot(
            ax=ax, cmap='Blues', values_format='d', colorbar=False)
        ax.set_title('Confusion Matrix - Data Validasi (Kuarter: B)', color='#f8fafc', fontsize=11, fontweight='bold')
        ax.set_xlabel('Prediksi', color='#cbd5e1')
        ax.set_ylabel('Aktual', color='#cbd5e1')
        ax.tick_params(colors='#cbd5e1')
        fig.tight_layout()
        return fig

    def feature_importance(self):
        encoder = self.pipeline.named_steps['encoder']
        names = encoder.get_feature_names_out()
        importance = self.pipeline.named_steps['pohon'].feature_importances_
        hasil = pd.DataFrame({'encoded_feature': names, 'importance': importance})
        return pd.Series({f: float(hasil.loc[
            hasil['encoded_feature'].str.startswith(f'kategori__{f}_'),
            'importance'].sum()) for f in self.fitur}).sort_values(ascending=False)

    def tree_figure(self, max_plot_depth=3):
        names = self.pipeline.named_steps['encoder'].get_feature_names_out()
        clf = self.pipeline.named_steps['pohon']
        fig, ax = plt.subplots(figsize=(18, 8.5))
        fig.patch.set_facecolor('#1e293b')
        plot_tree(clf, feature_names=names, class_names=clf.classes_,
                  filled=True, rounded=True, fontsize=8,
                  max_depth=max_plot_depth, ax=ax)
        fig.tight_layout()
        return fig

    def predict(self, input_dict):
        baru = pd.DataFrame([input_dict], columns=self.fitur)
        hasil = str(self.pipeline.predict(baru)[0])
        proba = self.pipeline.predict_proba(baru)[0]
        peluang = pd.Series(proba, index=self.pipeline.classes_).reindex(
            AnalisisCar.URUTAN_KELAS, fill_value=0) * 100
        return hasil, peluang


@st.cache_data
def muat_dataset(sumber, kuarter):
    return AnalisisCar.baca_excel(sumber, kuarter)


def tampilkan_grafik(fig):
    st.pyplot(fig, width='stretch')
    plt.close(fig)


st.set_page_config(
    page_title='Car Evaluation Dashboard + Decision Tree',
    page_icon='🚗',
    layout='wide',
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-left: 5px solid #38bdf8;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 4px 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 16px 18px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1e293b;
        border: 1px solid #334155 !important;
        border-radius: 14px !important;
        padding: 6px 10px;
    }
    .badge-kelas {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        background-color: #0f172a;
        border: 1px solid #38bdf8;
        color: #7dd3fc;
        margin: 4px 0 12px 0;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### 🚗 Car Evaluation Suite')
    menu = st.radio(
        'Pilih halaman:',
        ['Dashboard Utama', 'Analisis Data', 'Prediksi Mobil'],
    )
    st.divider()
    st.markdown('### 📂 Sumber Dataset')
    st.caption('Upload 2 file hasil pembagian dari split_dataset.ipynb.')
    upload = {
        KUARTER_A: st.file_uploader('Kuarter: A - data latih 80% (.xlsx)', type=['xlsx'], key='up_a'),
        KUARTER_B: st.file_uploader('Kuarter: B - data validasi 20% (.xlsx)', type=['xlsx'], key='up_b'),
    }

st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🚗 Car Evaluation Dashboard + Decision Tree</div>
    <p class="hero-sub">Ringkasan KPI, eksplorasi spesifikasi &amp; keselamatan, evaluasi model Decision Tree, dan prediksi kelas mobil.</p>
</div>
""", unsafe_allow_html=True)

sumber = {}
for kuarter in DAFTAR_KUARTER:
    if upload[kuarter] is not None:
        sumber[kuarter] = upload[kuarter].getvalue()
    elif os.path.exists(FILE_LOKAL[kuarter]):
        sumber[kuarter] = FILE_LOKAL[kuarter]

if len(sumber) < 2:
    st.warning('Upload file Kuarter: A (80%) dan Kuarter: B (20%) di sidebar.')
    st.stop()

try:
    daftar_df = [muat_dataset(sumber[k], k) for k in DAFTAR_KUARTER]
except Exception as e:
    st.error(f'Terjadi kesalahan saat membaca Excel: {e}')
    st.stop()

analisis = AnalisisCar(AnalisisCar.gabung(daftar_df))
df = analisis.df
masalah = analisis.validasi()
if masalah:
    for pesan in masalah:
        st.error(pesan)
    st.stop()
if analisis.baris_kembar():
    st.warning(f'Ada {analisis.baris_kembar()} baris spesifikasi identik. '
               'Periksa sumber data jika ini tidak disengaja.')

if menu == 'Dashboard Utama':
    per_kuarter = analisis.jumlah_per_kuarter()
    n_unacc, p_unacc = analisis.persen_unacc()
    n_baik = len(analisis.mobil_bagus())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Total Data Gabungan', f'{len(df):,}', 'Kuarter: A & B')
    k2.metric('Unacceptable (unacc)', f'{p_unacc:.2f}%', f'{n_unacc:,} mobil')
    k3.metric('Good / Very Good', f'{n_baik:,}', f'{n_baik / len(df) * 100:.2f}%')
    k4.metric('Data Kuarter: A / B',
              f'{per_kuarter.get(KUARTER_A, 0):,} / {per_kuarter.get(KUARTER_B, 0):,}',
              f'{df["class"].nunique()} kelas')

    st.write('')
    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            st.subheader('📊 Distribusi Kelas Mobil')
            tampilkan_grafik(analisis.grafik_distribusi())
            st.dataframe(analisis.jumlah_kelas().rename('Jumlah Mobil'), width='stretch')
    with g2:
        with st.container(border=True):
            st.subheader('📈 Perbandingan Kriteria (Kuarter: A vs B)')
            hasil_banding = analisis.kriteria_per_kuarter()
            tampilkan_grafik(analisis.grafik_perbandingan(hasil_banding))
            st.caption(AnalisisCar.CATATAN_SIMULASI)

    st.write('')
    with st.container(border=True):
        st.subheader('📝 Ringkasan & Kesimpulan')
        for kalimat in analisis.kesimpulan():
            st.write('- ' + kalimat)
        st.download_button(
            'Unduh rekap hasil (.txt)',
            data=analisis.rekap_teks(),
            file_name='rekap_hasil.txt',
        )

    st.write('')
    with st.expander('Lihat dataset gabungan dan nilai unik'):
        st.dataframe(df, width='stretch')
        for kolom in df.columns:
            st.write(f'**{kolom}**: {sorted(df[kolom].unique())}')

elif menu == 'Analisis Data':
    sub1, sub2, sub3, sub4 = st.tabs([
        'Crosstab Harga & Safety',
        'Filter Good / VGood',
        'Analisis Harga Murah',
        'Rekomendasi & Kuarter A vs B',
    ])

    with sub1:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader('Crosstab buying vs class')
                tabel_buying = analisis.tabel_silang('buying')
                st.dataframe(tabel_buying, width='stretch')
                tampilkan_grafik(analisis.grafik_tabel(
                    tabel_buying, 'Harga Beli vs Kelas', 'Harga beli', 'Jumlah mobil'))
        with c2:
            with st.container(border=True):
                st.subheader('Crosstab safety vs class')
                tabel_safety = analisis.tabel_silang('safety')
                st.dataframe(tabel_safety, width='stretch')
                tampilkan_grafik(analisis.grafik_tabel(
                    tabel_safety, 'Keselamatan vs Kelas', 'Safety', 'Jumlah mobil'))
                n, total = analisis.safety_high_unacc()
                st.info(f'Safety=high yang unacc: {n} dari {total} ({n / total * 100 if total else 0:.2f}%).')

    with sub2:
        with st.container(border=True):
            st.subheader('Mobil good atau vgood')
            bagus = analisis.mobil_bagus()
            st.write(f'Jumlah: **{len(bagus)}** mobil.')
            st.dataframe(bagus, width='stretch')
        st.write('')
        with st.container(border=True):
            st.subheader('Ciri khas good/vgood')
            daftar = list(analisis.ciri_khas().items())
            for mulai in range(0, len(daftar), 3):
                kolom_ui = st.columns(3)
                for ui, (nama, sebaran) in zip(kolom_ui, daftar[mulai:mulai + 3]):
                    ui.write(f'**{nama}**')
                    ui.dataframe(sebaran.rename('Jumlah'), width='stretch')
            n_low, n_unacc = analisis.safety_low()
            st.info(f'Safety low: {n_unacc} dari {n_low} unacc '
                    f'({n_unacc / n_low * 100 if n_low else 0:.2f}%).')

    with sub3:
        with st.container(border=True):
            st.subheader('Mobil murah (buying=low)')
            n, n_unacc, persen = analisis.buying_low()
            st.info(f'Dari {n} mobil murah, {n_unacc} unacc ({persen:.2f}%).')
            st.write('**Jawaban:** Mobil murah belum tentu acceptable.' if n_unacc
                     else '**Jawaban:** Semua mobil murah pada data ini acceptable.')
            proporsi = analisis.tabel_silang('buying', persen=True)
            st.dataframe(proporsi.round(2), width='stretch')
            tampilkan_grafik(analisis.grafik_tabel(
                proporsi, 'Persentase Kelas per Harga', 'Harga beli', 'Persentase (%)'))

    with sub4:
        with st.container(border=True):
            st.subheader('Rekomendasi mobil (good / vgood)')
            kiri, kanan = st.columns(2)
            pilihan = kiri.selectbox('Pilih kategori harga:', analisis.URUTAN_LEVEL)
            pilihan_kuarter = kanan.selectbox(
                'Pilih sumber kuarter:', ['Semua'] + analisis.daftar_kuarter,
                format_func=lambda k: k if k == 'Semua' else f'Kuarter: {k}')
            hasil = analisis.rekomendasi(pilihan, pilihan_kuarter)
            if hasil.empty:
                st.warning('Tidak ada mobil Good atau Very Good pada pilihan ini.')
            else:
                st.success(f'Ditemukan {len(hasil)} pilihan good/vgood.')
                st.dataframe(hasil, width='stretch')

        st.write('')
        with st.container(border=True):
            st.subheader(AnalisisCar.JUDUL_PERBANDINGAN)
            st.warning(AnalisisCar.CATATAN_SIMULASI)
            st.write('**Parameter:** buying=low, safety=high; dipersempit class=acc.')
            hasil_banding = analisis.kriteria_per_kuarter()
            st.dataframe(hasil_banding, width='stretch')
            st.write('**Persentase dari total baris tiap kuarter:**')
            st.dataframe(analisis.persen_kriteria_per_kuarter().round(2), width='stretch')
            tampilkan_grafik(analisis.grafik_perbandingan(hasil_banding))
            k_a, k_b = st.columns(2)
            with k_a:
                st.write('**Rincian kelas pada buying=low & safety=high:**')
                st.dataframe(analisis.detail_kelas_per_kuarter(), width='stretch')
            with k_b:
                st.write('**Sebaran buying tiap kuarter:**')
                st.dataframe(analisis.sebaran_buying_per_kuarter(), width='stretch')
            for kalimat in analisis.ringkas_perbandingan():
                st.write('- ' + kalimat)
            st.info(analisis.penjelasan_perbedaan())

elif menu == 'Prediksi Mobil':
    model = ModelDecisionTree(df[df['kuarter'] == KUARTER_A],
                              df[df['kuarter'] == KUARTER_B])
    metrik = model.evaluasi()
    with st.container(border=True):
         st.subheader('Evaluasi Model Decision Tree (data validasi)')
         st.caption(f'Data latih: Kuarter: A ({len(model.X_train)} baris). '
                    f'Data validasi: Kuarter: B ({len(model.X_val)} baris).')
         m1,m2,m3,m4 = st.columns(4)
         m1.metric('Accuracy',f"{metrik['Accuracy'] * 100:.2f}%")
         m2.metric('Precision',f"{metrik['Precision'] * 100:.2f}%")
         m3.metric('Recall',f"{metrik['Recall'] * 100:.2f}%")
         m4.metric('F1-score',f"{metrik['F1-score'] * 100:.2f}%")

         st.write('**Classification report per kelas:**')
         st.dataframe(model.laporan().round(2), width='stretch')

         g_cm, g_fi = st.columns(2)
         with g_cm:
              tampilkan_grafik(model.confusion_figure())
         with g_fi:
              st.write('**Feature Importance per Fitur:**')
              st.bar_chart(model.feature_importance())

         with st.expander('Lihat Struktur Pohon Keputusan (max_depth=3)'):
              tampilkan_grafik(model.tree_figure(max_plot_depth=3))


    with st.container(border=True):
        st.subheader('🔮 Prediksi Kualitas Mobil')
        with st.form('form_prediksi'):
            kiri, kanan, ketiga = st.columns(3)
            input_mobil = {
                'buying': kiri.selectbox('Harga beli (buying)', AnalisisCar.URUTAN_LEVEL),
                'maint': kanan.selectbox('Biaya perawatan (maint)', AnalisisCar.URUTAN_LEVEL),
                'doors': ketiga.selectbox('Jumlah pintu (doors)', ['2', '3', '4', '5more']),
                'persons': kiri.selectbox('Kapasitas penumpang (persons)', ['2', '4', 'more']),
                'lug_boot': kanan.selectbox('Bagasi (lug_boot)', ['small', 'med', 'big']),
                'safety': ketiga.selectbox('Keselamatan (safety)', AnalisisCar.URUTAN_SAFETY),
            }
            tombol_prediksi = st.form_submit_button('Prediksi Kelas Mobil', type='primary')

    if tombol_prediksi:
        kelas, probabilitas = model.predict(input_mobil)
        keterangan = {'unacc': 'Unacceptable (tidak layak)',
                      'acc': 'Acceptable (cukup layak)',
                      'good': 'Good (baik)', 'vgood': 'Very Good (sangat baik)'}
        st.write('')
        with st.container(border=True):
            st.markdown(
                f'<span class="badge-kelas">{kelas.upper()}</span>',
                unsafe_allow_html=True,
            )
            st.success(f'Prediksi kelas: **{kelas.upper()}** - {keterangan[kelas]}')
            st.write('**Estimasi probabilitas per kelas (menurut model):**')
            st.bar_chart(probabilitas)
            st.dataframe(probabilitas.round(2).rename('Probabilitas (%)').to_frame(), width='stretch')
            st.caption('Prediksi adalah keluaran model dari dataset evaluasi sintetis, '
                       'bukan inspeksi keselamatan atau rekomendasi membeli mobil nyata.')

st.divider()
st.caption(f'Tugas Besar Python - {NAMA_KELOMPOK}')