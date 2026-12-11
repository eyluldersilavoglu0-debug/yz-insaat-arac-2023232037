# -*- coding: utf-8 -*-
"""
SÜRE MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/sure/train.py
Üretir:        modules/sure/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sure
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge_alpha": 10.0,               # Ridge düzenlileştirme katsayısı
    "rastgele_orman": {
        "n_estimators": 250,           # Ağaç sayısı
        "max_depth": 10,               # En fazla ağaç derinliği
        "min_samples_leaf": 2,         # Yaprak düğümde en az örnek sayısı
        "max_features": 1.0,           # Bölünmede bakılacak özellik oranı/sayısı
    },
    "gradient_boosting": {
        "n_estimators": 200,           # Boosting aşaması sayısı
        "learning_rate": 0.05,         # Öğrenme hızı
        "max_depth": 3,                # Ağaç derinliği
        "subsample": 0.85,             # Her adımda kullanılan örnek oranı
        "min_samples_leaf": 2,         # Yaprak düğümde en az örnek sayısı
    },
    "log_hedef_donusumu": True,        # TransformedTargetRegressor (log hedef) adayı denensin mi?
}

MODUL = "sure"
GIRIS_SIRASI = [
    "alan_m2",
    "kat_sayisi",
    "insaat_yili",
    "zemin_sinifi",
    "sehir",
]

X, y, gruplar = veri_yukle(MODUL)
X = X[GIRIS_SIRASI].copy()

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# Yasaklı sütunlar (proje_no, toplam_maliyet_TL) kullanılmaz.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    "Lineer": Pipeline([
        ("on", on_isleme),
        ("model", LinearRegression()),
    ]),
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"], random_state=42)),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

if PARAMETRELER["log_hedef_donusumu"]:
    adaylar["Rastgele orman + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([
            ("on", on_isleme),
            ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42)),
        ]),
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
    "on_isleme": "OneHotEncoder(handle_unknown='ignore') + StandardScaler",
    "hedef_donusumu": "log1p/expm1" if "log hedef" in secilen else "yok",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if secilen == "Ridge":
    secilen_parametreler["alpha"] = PARAMETRELER["ridge_alpha"]
elif "Rastgele orman" in secilen:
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
        "Model yalnızca eğitim verisindeki alan, kat sayısı, inşaat yılı, zemin sınıfı ve şehir aralıklarıyla eğitilmiştir; bu aralıkların dışındaki çok büyük projeler, sıra dışı kat sayıları veya farklı şehir/zemin koşullarında süre tahmini yanılabilir.",
        "Gerçek şantiye süresini etkileyen ruhsat gecikmeleri, tedarik aksaklıkları, hava koşulları, işçi/ekipman kapasitesi ve proje kapsam değişiklikleri bu tablodaki girdilerde yer almadığı için saha planlamasında tek başına belirleyici sayılmamalıdır.",
    ],
)
