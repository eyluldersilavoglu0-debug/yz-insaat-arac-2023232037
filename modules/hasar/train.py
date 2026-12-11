# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretir:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 1.0,                 # Düzenlileştirme ters katsayısı (büyüdükçe ceza azalır)
        "class_weight": "balanced",  # Sınıf dengesizliği için ağırlıklandırma
        "max_iter": 1000,         # Yakınsama için en fazla iterasyon sayısı
    },
    "rastgele_orman": {
        "n_estimators": 250,      # Ağaç sayısı
        "max_depth": 10,          # En fazla ağaç derinliği
        "min_samples_leaf": 2,    # Yaprak düğümde en az örnek sayısı
        "max_features": "sqrt",   # Bölünmede bakılacak özellik sayısı/oranı
        "class_weight": None,     # Sınıf ağırlığı (None veya "balanced")
    },
    "gradient_boosting": {
        "n_estimators": 150,      # Boosting aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 0.85,        # Her adımda kullanılan örnek oranı
    },
}

MODUL = "hasar"
GIRIS_SIRASI = [
    "yapi_turu",
    "kat_sayisi",
    "insaat_yili",
    "deprem_bolgesi",
    "pga_g",
    "catl_yogunluk",
    "deformasyon_yuzde",
    "doseme_hasari",
    "kolon_hasari",
]

X, y, gruplar = veri_yukle(MODUL)
X = X[GIRIS_SIRASI].copy()

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# Yasaklı sütunlar (bina_no, hasar_etiketi) kullanılmaz.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    "Lojistik Regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=42)),
    ]),
    "Rastgele Orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

# TODO 2: taban_olc ve cv_olc ile en az iki adayı karşılaştırın.
print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# TODO 3: en iyisini TÜM veriyle fit edin ve model_kaydet(...) ile kaydedin.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

secilen_parametreler = {
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
}
if secilen == "Lojistik Regresyon":
    secilen_parametreler.update(PARAMETRELER["lojistik_regresyon"])
elif secilen == "Rastgele Orman":
    secilen_parametreler.update(PARAMETRELER["rastgele_orman"])
elif secilen == "Gradient Boosting":
    secilen_parametreler.update(PARAMETRELER["gradient_boosting"])

model_kaydet(
    MODUL,
    model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler=secilen_parametreler,
    sinirlar=[
        "Model yalnızca eğitim verisindeki yapı türleri, deprem ivmesi (pga_g), çatlak yoğunluğu, deformasyon ve hasar aralıkları için öğrenilmiştir; bu aralıkların dışındaki ekstrem deprem veya yapı koşullarında hasar sınıfı tahmini yanılabilir.",
        "Eğitim verisindeki gözlemler ve yüzeysel hasar göstergeleri tek başına yapısal taşıma gücü veya gizli donatı/malzeme kusurlarını tam yansıtmayabilir; gerçek saha hasar tespitinde uzman mühendis incelemesi yerine geçmez.",
    ],
)
