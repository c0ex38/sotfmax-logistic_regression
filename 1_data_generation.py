"""
Kredi Risk Tahmini için Sentetik Veri Oluşturma
Görseldeki örneğe göre: x_ext = [1, 4, 720] formatında veri üretir
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def generate_credit_data(n_samples=1000, random_state=42):
    """
    Sentetik kredi risk verisi oluşturur.
    
    Parametreler:
    - x_0 (bias): Her zaman 1
    - x_1 (aylık gelir): 1000-10000 TL arası (binlerce TL cinsinden)
    - x_2 (kredi notu): 300-850 arası
    
    Sınıflar:
    - 0: Düşük Risk
    - 1: Orta Risk  
    - 2: Yüksek Risk
    """
    np.random.seed(random_state)
    
    # Özellikler oluştur
    income = np.random.uniform(1, 10, n_samples)  # Binlerce TL (1k-10k)
    credit_score = np.random.uniform(300, 850, n_samples)
    
    # Sınıf etiketlerini oluştur (gerçekçi kurallar)
    # Yüksek gelir + yüksek kredi notu → Düşük Risk
    # Düşük gelir + düşük kredi notu → Yüksek Risk
    
    risk_score = (income * 50) + (credit_score * 0.3) + np.random.normal(0, 50, n_samples)
    
    labels = np.zeros(n_samples, dtype=int)
    
    # Düşük Risk (0): risk_score > 600
    # Orta Risk (1): 400 <= risk_score <= 600
    # Yüksek Risk (2): risk_score < 400
    
    labels[risk_score > 600] = 0  # Düşük Risk
    labels[(risk_score >= 400) & (risk_score <= 600)] = 1  # Orta Risk
    labels[risk_score < 400] = 2  # Yüksek Risk
    
    # Bias terimi ekle (x_0 = 1)
    X = np.column_stack([
        np.ones(n_samples),  # x_0: bias
        income,               # x_1: aylık gelir (binlerce TL)
        credit_score          # x_2: kredi notu
    ])
    
    return X, labels, income, credit_score

def normalize_features(X):
    """
    Özellikleri normalize eder (bias hariç)
    Standardizasyon: (x - mean) / std
    """
    X_normalized = X.copy()
    # Bias (ilk sütun) hariç diğer sütunları normalize et
    for i in range(1, X.shape[1]):
        mean = np.mean(X[:, i])
        std = np.std(X[:, i])
        if std > 0:
            X_normalized[:, i] = (X[:, i] - mean) / std
    return X_normalized

def save_data(X, y, income, credit_score, filename='credit_data.csv', normalized=False):
    """Veriyi CSV dosyasına kaydeder"""
    df = pd.DataFrame({
        'bias': X[:, 0],
        'income': X[:, 1],
        'credit_score': X[:, 2],
        'risk_class': y,
        'risk_label': ['Düşük Risk' if label == 0 else 'Orta Risk' if label == 1 else 'Yüksek Risk' for label in y]
    })
    df.to_csv(filename, index=False)
    print(f"Veri {filename} dosyasına kaydedildi.")
    if normalized:
        print("Not: Veriler normalize edilmiş halde kaydedildi.")
    return df

def visualize_data_generation(income, credit_score, labels):
    """Oluşturulan veriyi detaylı görselleştirir"""
    fig = plt.figure(figsize=(16, 10))
    
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    colors = ['green', 'orange', 'red']
    
    # 1. Scatter plot - Gelir vs Kredi Notu
    plt.subplot(2, 3, 1)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = labels == i
        plt.scatter(income[mask], credit_score[mask], 
                   c=color, label=name, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    plt.xlabel('Aylık Gelir (Binlerce TL)', fontsize=12)
    plt.ylabel('Kredi Notu', fontsize=12)
    plt.title('Kredi Risk Verisi Dağılımı', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Sınıf dağılımı (Bar chart)
    plt.subplot(2, 3, 2)
    unique, counts = np.unique(labels, return_counts=True)
    bars = plt.bar(class_names, counts, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Örnek Sayısı', fontsize=12)
    plt.title('Sınıf Dağılımı', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                str(count), ha='center', fontsize=11, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Gelir dağılımı (Histogram)
    plt.subplot(2, 3, 3)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = labels == i
        plt.hist(income[mask], bins=30, alpha=0.6, label=name, 
                color=color, edgecolor='black')
    plt.xlabel('Aylık Gelir (Binlerce TL)', fontsize=12)
    plt.ylabel('Frekans', fontsize=12)
    plt.title('Gelir Dağılımı (Sınıflara Göre)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Kredi Notu Dağılımı (Histogram)
    plt.subplot(2, 3, 4)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = labels == i
        plt.hist(credit_score[mask], bins=30, alpha=0.6, label=name, 
                color=color, edgecolor='black')
    plt.xlabel('Kredi Notu', fontsize=12)
    plt.ylabel('Frekans', fontsize=12)
    plt.title('Kredi Notu Dağılımı (Sınıflara Göre)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Box plot - Gelir
    plt.subplot(2, 3, 5)
    data_income = [income[labels == i] for i in range(3)]
    bp = plt.boxplot(data_income, patch_artist=True)
    plt.xticks(range(1, 4), class_names, rotation=45, ha='right')
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    plt.ylabel('Aylık Gelir (Binlerce TL)', fontsize=12)
    plt.title('Gelir Box Plot (Sınıflara Göre)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 6. Box plot - Kredi Notu
    plt.subplot(2, 3, 6)
    data_score = [credit_score[labels == i] for i in range(3)]
    bp = plt.boxplot(data_score, patch_artist=True)
    plt.xticks(range(1, 4), class_names, rotation=45, ha='right')
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    plt.ylabel('Kredi Notu', fontsize=12)
    plt.title('Kredi Notu Box Plot (Sınıflara Göre)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('data_distribution.png', dpi=300, bbox_inches='tight')
    print("\nVeri görselleştirmesi 'data_distribution.png' olarak kaydedildi.")
    plt.show()

if __name__ == "__main__":
    print("=" * 60)
    print("Kredi Risk Verisi Oluşturuluyor...")
    print("=" * 60)
    
    # Veri oluştur
    X, y, income, credit_score = generate_credit_data(n_samples=1000)
    
    print(f"\nVeri Boyutu: {X.shape}")
    print(f"Sınıf Dağılımı:")
    unique, counts = np.unique(y, return_counts=True)
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    for label, count in zip(unique, counts):
        print(f"  {class_names[label]}: {count} örnek")
    
    # Örnek veri göster (görseldeki gibi - normalize edilmeden önce)
    print("\nÖrnek Veri (Normalize edilmeden önce):")
    print("x_ext = [x_0, x_1, x_2]")
    print(f"Örnek 1: x_ext = [{X[0,0]:.0f}, {X[0,1]:.2f}, {X[0,2]:.0f}] → Sınıf: {class_names[y[0]]}")
    print(f"Örnek 2: x_ext = [{X[1,0]:.0f}, {X[1,1]:.2f}, {X[1,2]:.0f}] → Sınıf: {class_names[y[1]]}")
    
    # Veriyi normalize et (bias hariç)
    X_normalized = normalize_features(X)
    print("\nVeriler normalize edildi (bias hariç).")
    print(f"Normalize edilmiş örnek 1: x_ext = [{X_normalized[0,0]:.0f}, {X_normalized[0,1]:.4f}, {X_normalized[0,2]:.4f}]")
    
    # Veriyi kaydet (normalize edilmiş halde)
    df = save_data(X_normalized, y, income, credit_score, normalized=True)
    
    # Görselleştir
    visualize_data_generation(income, credit_score, y)
    
    print("\n" + "=" * 60)
    print("Veri oluşturma tamamlandı!")
    print("=" * 60)

