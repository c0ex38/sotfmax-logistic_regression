# Kredi Risk Tahmini - Çoklu Sınıflandırma Projesi

Bu proje, **One-vs-Rest (OvR)** ve **Softmax Regresyon** yöntemlerini kullanarak kredi risk sınıflandırması yapan bir makine öğrenmesi projesidir.

## 📋 Proje Hakkında

Proje, kredi başvurularını **Düşük Risk**, **Orta Risk** ve **Yüksek Risk** olmak üzere 3 sınıfa ayırmak için lojistik regresyon yöntemlerini kullanır. Görseldeki örneğe göre, girdi vektörü `x_ext = [1, 4, 720]` formatındadır:

- `x_0`: Bias terimi (her zaman 1)
- `x_1`: Aylık gelir (binlerce TL cinsinden)
- `x_2`: Kredi notu (300-850 arası)

## 🎯 Proje Yapısı

```
sotf-max-logistic-regression/
├── 1_data_generation.py          # Sentetik kredi verisi oluşturma
├── 2_ovr_logistic_regression.py  # One-vs-Rest stratejisi
├── 3_softmax_regression.py       # Softmax regresyon
├── 4_visualization.py            # Karşılaştırmalı görselleştirmeler
├── requirements.txt               # Gerekli kütüphaneler
├── credit_data.csv               # Oluşturulan veri seti
└── README.md                     # Bu dosya
```

## 🚀 Kurulum

1. **Gerekli kütüphaneleri yükleyin:**

```bash
pip install -r requirements.txt
```

2. **Sanal ortam oluşturun (önerilir):**

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya
venv\Scripts\activate     # Windows
```

## 📊 Kullanım

### 1. Veri Oluşturma

```bash
python 1_data_generation.py
```

Bu komut:

- 1000 örnek içeren sentetik kredi verisi oluşturur
- Verileri normalize eder (bias hariç)
- `credit_data.csv` dosyasına kaydeder
- Veri dağılımını görselleştirir

**Çıktı Görseli:**
![Veri Dağılımı](data_distribution.png)

### 2. One-vs-Rest (OvR) Lojistik Regresyon

```bash
python 2_ovr_logistic_regression.py
```

Bu komut:

- Her sınıf için ayrı ikili lojistik regresyon modeli eğitir
- W ağırlık matrisini hesaplar
- Karar sınırlarını ve performans metriklerini görselleştirir

**Çıktı Görseli:**
![OvR Sonuçları](ovr_results.png)

**Performans:**

- Doğruluk: **%73.4**
- Kayıp: 0.29-0.63 aralığında

### 3. Softmax Regresyon

```bash
python 3_softmax_regression.py
```

Bu komut:

- Çoklu sınıf çapraz entropi kaybı ile model eğitir
- 3x3 W ağırlık matrisini hesaplar (görseldeki format)
- Görseldeki örneği test eder: `x_ext = [1, 4, 720]`
- Tüm görselleştirmeleri oluşturur

**Çıktı Görseli:**
![Softmax Sonuçları](softmax_results.png)

**Performans:**

- Doğruluk: **%79.5** (En iyi performans)
- Kayıp: 0.56

### 4. Karşılaştırmalı Görselleştirme (Opsiyonel)

```bash
python 4_visualization.py
```

Bu komut, OvR ve Softmax modellerini karşılaştırmalı olarak görselleştirir.

## 📈 Sonuçlar

### Model Karşılaştırması

| Metrik                    | OvR       | Softmax   |
| ------------------------- | --------- | --------- |
| **Doğruluk**              | 73.4%     | **79.5%** |
| **Kayıp**                 | 0.29-0.63 | **0.56**  |
| **Düşük Risk Precision**  | 1.00      | 0.90      |
| **Düşük Risk Recall**     | 0.14      | **0.47**  |
| **Orta Risk Precision**   | 0.65      | **0.73**  |
| **Orta Risk Recall**      | 0.77      | **0.81**  |
| **Yüksek Risk Precision** | 0.80      | **0.84**  |
| **Yüksek Risk Recall**    | 0.95      | **0.92**  |

**Sonuç:** Softmax Regresyon, bu problem için daha iyi performans göstermektedir.

### W Ağırlık Matrisi (Softmax)

Görseldeki formata göre W matrisi:

| Sınıf       | Bias (w_0) | Gelir (w_1) | Kredi Notu (w_2) |
| ----------- | ---------- | ----------- | ---------------- |
| Düşük Risk  | -0.59      | 1.03        | 0.42             |
| Orta Risk   | 0.49       | 0.38        | 0.04             |
| Yüksek Risk | 0.14       | -1.42       | -0.46            |

**Yorum:**

- **Gelir (w_1)**: Düşük ve Orta Risk için pozitif, Yüksek Risk için negatif (beklendiği gibi)
- **Kredi Notu (w_2)**: Düşük ve Orta Risk için pozitif, Yüksek Risk için negatif (beklendiği gibi)

### Örnek Tahmin

Görseldeki örnek: `x_ext = [1, 4, 720]`

- **Tahmin:** Düşük Risk (%100 olasılık)
- **Mantık:** Yüksek kredi notu (720) ve orta gelir (4000 TL) → Düşük risk

## 🔧 Teknik Detaylar

### Veri Özellikleri

- **Örnek Sayısı:** 1000
- **Özellikler:**
  - Bias (sabit 1)
  - Aylık Gelir (1-10 bin TL, normalize edilmiş)
  - Kredi Notu (300-850, normalize edilmiş)
- **Sınıflar:** 3 (Düşük, Orta, Yüksek Risk)

### Model Parametreleri

**OvR:**

- Learning Rate: 0.1
- İterasyon: 2000
- Kayıp Fonksiyonu: Binary Cross-Entropy

**Softmax:**

- Learning Rate: 0.1
- İterasyon: 2000
- Regularizasyon: 0.001
- Kayıp Fonksiyonu: Çoklu Sınıf Çapraz Entropi

### Normalizasyon

Veriler standardizasyon ile normalize edilmiştir:

```
x_normalized = (x - mean) / std
```

Bias terimi normalize edilmez (her zaman 1).

## 📚 Kütüphaneler

- `numpy` >= 1.21.0
- `pandas` >= 1.3.0
- `matplotlib` >= 3.4.0
- `seaborn` >= 0.11.0
- `scikit-learn` >= 1.0.0

## 🎓 Öğrenilen Kavramlar

1. **One-vs-Rest (OvR) Stratejisi:** Her sınıf için ayrı ikili lojistik regresyon
2. **Softmax Regresyon:** Çoklu sınıf lojistik regresyon
3. **W Ağırlık Matrisi:** Her sınıf için özellik ağırlıkları
4. **Veri Normalizasyonu:** Gradient descent için kritik
5. **Çapraz Entropi Kaybı:** Çoklu sınıf sınıflandırma için kayıp fonksiyonu

## 📝 Notlar

- Veriler sentetik olarak oluşturulmuştur
- Normalizasyon, model performansını önemli ölçüde iyileştirmiştir
- Softmax regresyon, bu problem için OvR'den daha iyi sonuç vermiştir
- Tüm görseller otomatik olarak PNG formatında kaydedilir

## 👤 Yazar

Bu proje, kredi risk tahmini için çoklu sınıflandırma yöntemlerinin karşılaştırılması amacıyla oluşturulmuştur.

## 📄 Lisans

Bu proje eğitim amaçlıdır.

---

**Son Güncelleme:** 2025
