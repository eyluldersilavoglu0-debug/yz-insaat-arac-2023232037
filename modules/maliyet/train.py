# -*- coding: utf-8 -*-
"""
MALIYET MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretir:        modules/maliyet/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py maliyet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge_alpha": 10.0,  # Ridge düzenlileştirme katsayısı (daha büyük = daha fazla düzenlileştirme)
    "rastgele_orman": {
        "n_estimators": 300,      # Ağaç sayısı
        "max_depth": 12,          # Maksimum derinlik (ezberlemeyi önlemek için sınırlandırıldı)
        "min_samples_leaf": 2,    # Yaprak düğümde en az örnek sayısı
        "max_features": "sqrt",   # Her bölünmede bakılacak özellik sayısı
    },
    "gradient_boosting": {
        "n_estimators": 250,      # Boosting aşama sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 4,           # Ağaç derinliği
        "subsample": 0.85,        # Alt örnekleme oranı
        "min_samples_leaf": 2,    # Yaprak düğümde en az örnek sayısı
    },
    "log_hedef_dene": True,       # Hedefin logaritmasını alıp geri çeviren aday eklensin mi?
}

MODUL = "maliyet"
GIRIS_SIRASI = ["alan_m2", "kat_sayisi", "insaat_yili", "zemin_sinifi", "sehir"]

X, y, gruplar = veri_yukle(MODUL)
X = X[GIRIS_SIRASI].copy()

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# Yasaklı sütunlar (proje_no, sure_ay) kullanılmaz; tüm ön işleme Pipeline içindedir.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    # Basit / düzenli doğrusal aday
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"], random_state=42)),
    ]),
    # Esnek ağaç tabanlı aday
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42, n_jobs=-1)),
    ]),
}

if PARAMETRELER["log_hedef_dene"]:
    # Hedef dönüşümlü aday (log1p ile eğitir, expm1 ile TL cinsine geri çevirir)
    gbr_pipeline = Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ])
    adaylar["Gradient Boosting + log hedef"] = TransformedTargetRegressor(
        regressor=gbr_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )

# TODO 2: taban_olc ve cv_olc ile en az iki adayı karşılaştırın.
print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# TODO 3: en iyisini TÜM veriyle fit edin ve model_kaydet(...) ile kaydedin.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
model = adaylar[secilen].fit(X, y)

secilen_parametreler = {
    "on_isleme": "OneHotEncoder + StandardScaler",
    "hedef_donusumu": "log1p/expm1" if "log hedef" in secilen else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if secilen == "Ridge":
    secilen_parametreler["alpha"] = PARAMETRELER["ridge_alpha"]
elif secilen == "Rastgele orman":
    secilen_parametreler.update(PARAMETRELER["rastgele_orman"])
elif "Gradient Boosting" in secilen:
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
        "Model yalnızca eğitim verisindeki alan, kat sayısı, inşaat yılı, zemin sınıfı ve şehir aralıklarında öğrenir; uç değerlerde ve eğitimde görülmeyen sıra dışı kombinasyonlarda tahmin hatası artabilir.",
        "Eğitim verisi simüle edilmiş yapay veridir; enflasyon, malzeme fiyat dalgalanmaları ve özel proje kalemleri gibi gerçek saha maliyet etkenlerini yansıtmadığından gerçek mühendislik kararlarında kullanılmamalıdır.",
    ],
)
