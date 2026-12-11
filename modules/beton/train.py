# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — EĞİTİM BETİĞİ.

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretir:        modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge_alpha": 10.0,  # Ridge düzenlileştirme katsayısı
    "gradient_boosting": {
        "n_estimators": 250,      # Ağaç / boosting aşaması sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 4,           # Ağaç derinliği (ezberlemeyi sınırlar)
        "subsample": 0.85,        # Her adımda kullanılan örnek oranı
        "min_samples_leaf": 2,    # Yaprak düğümde en az örnek sayısı
    },
    "mlp": {
        "hidden_layer_sizes": (32, 16),  # Gizli katman nöron sayıları
        "alpha": 1e-3,                   # L2 ağırlık cezası
        "learning_rate_init": 1e-3,      # Başlangıç öğrenme hızı
        "max_iter": 800,                 # En fazla iterasyon sayısı
        "early_stopping": True,          # Aşırı uyumu önlemek için erken durdurma
        "random_state": 42,              # Tekrarlanabilirlik tohumu
    },
    "mlp_hedef_olcekle": True,  # MLPRegressor için hedefi StandardScaler ile ölçekle (log alma)
}

MODUL = "beton"
GIRIS_SIRASI = [
    "cimento_kg",
    "curuf_kg",
    "kul_kg",
    "su_kg",
    "superakiskan_kg",
    "iri_agrega_kg",
    "ince_agrega_kg",
    "yas_gun",
]

X, y, gruplar = veri_yukle(MODUL)
X = X[GIRIS_SIRASI].copy()

# TODO 1: sklearn Pipeline kurun (ön işleme + model).
# Yasaklı sütunlar (numune_no, su_bag_orani) kullanılmaz; tüm girdiler sayısaldır.
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), sayi),
])

adaylar = {
    # Basit / düzenli doğrusal aday
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge_alpha"], random_state=42)),
    ]),
    # Esnek ağaç tabanlı aday
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

mlp_reg = MLPRegressor(**PARAMETRELER["mlp"])
mlp_pipeline = Pipeline([
    ("on", on_isleme),
    ("model", mlp_reg),
])
if PARAMETRELER["mlp_hedef_olcekle"]:
    # Hedef dayanım değerleri için log dönüşümü yerine StandardScaler kullanılır
    adaylar["MLPRegressor + hedef StandardScaler"] = TransformedTargetRegressor(
        regressor=mlp_pipeline,
        transformer=StandardScaler(),
    )
else:
    adaylar["MLPRegressor"] = mlp_pipeline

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
    "on_isleme": "StandardScaler",
    "cv": "KFold(5, shuffle=True, random_state=42)",
}
if secilen == "Ridge":
    secilen_parametreler["alpha"] = PARAMETRELER["ridge_alpha"]
elif secilen == "Gradient Boosting":
    secilen_parametreler.update(PARAMETRELER["gradient_boosting"])
elif "MLPRegressor" in secilen:
    secilen_parametreler.update(PARAMETRELER["mlp"])
    secilen_parametreler["hedef_olcekleme"] = "StandardScaler" if PARAMETRELER["mlp_hedef_olcekle"] else "yok"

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
        "Model yalnızca eğitim verisindeki çimento, cüruf, uçucu kül, su, süperakışkanlaştırıcı, agrega ve numune yaşı aralıklarında genelleme yapar; bu aralıkların dışındaki karışımlarda veya alışılmadık kür yaşlarında tahmin sapması artabilir.",
        "Eğitim verisi yapay (simüle) veridir; gerçek şantiye koşulları, kür sıcaklığı/nemi, agrega gradasyonu ve işçilik farklılıkları modelde yer almadığından gerçek mühendislik dayanım kararlarında kullanılmamalıdır.",
    ],
)
