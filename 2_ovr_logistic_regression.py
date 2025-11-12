"""
One-vs-Rest (OvR) Lojistik Regresyon
Her sınıf için ayrı ikili lojistik regresyon modeli eğitir
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class OvRLogisticRegression:
    """
    One-vs-Rest Lojistik Regresyon
    Her sınıf için ayrı ikili lojistik regresyon modeli
    """
    
    def __init__(self, learning_rate=0.1, n_iterations=2000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = {}  # Her sınıf için ayrı ağırlık vektörü
        self.loss_history = {}  # Her sınıf için kayıp geçmişi
        
    def sigmoid(self, z):
        """Sigmoid aktivasyon fonksiyonu"""
        # Numerik kararlılık için
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        """
        Her sınıf için ayrı model eğitir
        
        X: (n_samples, n_features) - bias dahil
        y: (n_samples,) - sınıf etiketleri (0, 1, 2)
        """
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        
        print(f"OvR Lojistik Regresyon Eğitimi Başlıyor...")
        print(f"Örnek sayısı: {n_samples}, Özellik sayısı: {n_features}, Sınıf sayısı: {n_classes}")
        print("-" * 60)
        
        # Her sınıf için model eğit
        for class_label in range(n_classes):
            print(f"\nSınıf {class_label} vs Diğerleri eğitiliyor...")
            
            # İkili sınıflandırma için etiketleri dönüştür
            y_binary = (y == class_label).astype(int)
            
            # Ağırlıkları başlat (küçük rastgele değerler)
            w = np.random.randn(n_features) * 0.01
            
            loss_history = []
            
            # Gradient descent
            for iteration in range(self.n_iterations):
                # Forward pass
                z = X @ w
                predictions = self.sigmoid(z)
                
                # Kayıp (binary cross-entropy)
                loss = -np.mean(y_binary * np.log(predictions + 1e-15) + 
                               (1 - y_binary) * np.log(1 - predictions + 1e-15))
                loss_history.append(loss)
                
                # Gradient hesapla
                gradient = X.T @ (predictions - y_binary) / n_samples
                
                # Ağırlıkları güncelle
                w -= self.learning_rate * gradient
                
                # İlerleme göster
                if (iteration + 1) % 400 == 0:
                    print(f"  İterasyon {iteration + 1}/{self.n_iterations}, Kayıp: {loss:.4f}")
            
            self.weights[class_label] = w
            self.loss_history[class_label] = loss_history
            
            print(f"  Sınıf {class_label} eğitimi tamamlandı. Final kayıp: {loss:.4f}")
        
        print("\n" + "=" * 60)
        print("Tüm modeller eğitildi!")
        print("=" * 60)
    
    def predict_proba(self, X):
        """
        Her sınıf için olasılık tahminleri döndürür
        
        Returns: (n_samples, n_classes) - her örnek için her sınıfın olasılığı
        """
        n_samples = X.shape[0]
        n_classes = len(self.weights)
        probabilities = np.zeros((n_samples, n_classes))
        
        for class_label in range(n_classes):
            z = X @ self.weights[class_label]
            probabilities[:, class_label] = self.sigmoid(z)
        
        # Normalize et (her satırın toplamı 1 olsun)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        
        return probabilities
    
    def predict(self, X):
        """En yüksek olasılıklı sınıfı tahmin eder"""
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)
    
    def get_weights_matrix(self):
        """
        Tüm ağırlıkları matris formatında döndürür
        W: (n_classes, n_features)
        """
        n_classes = len(self.weights)
        n_features = len(self.weights[0])
        W = np.zeros((n_classes, n_features))
        
        for class_label in range(n_classes):
            W[class_label] = self.weights[class_label]
        
        return W

def visualize_ovr_results(model, X, y, income, credit_score):
    """OvR sonuçlarını görselleştirir"""
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Kayıp eğrileri
    plt.subplot(2, 3, 1)
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    colors = ['green', 'orange', 'red']
    
    for class_label, (name, color) in enumerate(zip(class_names, colors)):
        plt.plot(model.loss_history[class_label], 
                label=f'{name} vs Diğerleri', color=color, linewidth=2)
    
    plt.xlabel('İterasyon', fontsize=11)
    plt.ylabel('Kayıp (Binary Cross-Entropy)', fontsize=11)
    plt.title('OvR: Eğitim Kaybı Eğrileri', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Ağırlık matrisi heatmap
    plt.subplot(2, 3, 2)
    W = model.get_weights_matrix()
    sns.heatmap(W, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                xticklabels=['Bias (w_0)', 'Gelir (w_1)', 'Kredi Notu (w_2)'],
                yticklabels=class_names, cbar_kws={'label': 'Ağırlık Değeri'})
    plt.title('OvR: Ağırlık Matrisi (W)', fontsize=12, fontweight='bold')
    plt.ylabel('Sınıf', fontsize=11)
    plt.xlabel('Özellik', fontsize=11)
    
    # 3. Tahmin sonuçları
    plt.subplot(2, 3, 3)
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('OvR: Karışıklık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Gerçek', fontsize=11)
    plt.xlabel('Tahmin', fontsize=11)
    
    # 4. Karar sınırları (2D projeksiyon)
    plt.subplot(2, 3, 4)
    # Gelir ve kredi notu üzerinden karar sınırları
    x1_min, x1_max = income.min() - 0.5, income.max() + 0.5
    x2_min, x2_max = credit_score.min() - 10, credit_score.max() + 10
    
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 100),
                          np.linspace(x2_min, x2_max, 100))
    
    # Her grid noktası için tahmin yap
    grid_points = np.c_[np.ones(xx1.ravel().shape[0]), 
                       xx1.ravel(), 
                       xx2.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx1.shape)
    
    # Contour plot
    plt.contourf(xx1, xx2, Z, alpha=0.3, levels=[-0.5, 0.5, 1.5, 2.5], 
                colors=['green', 'orange', 'red'])
    
    # Veri noktaları
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        plt.scatter(income[mask], credit_score[mask], 
                   c=color, label=name, alpha=0.7, s=30, edgecolors='black', linewidth=0.5)
    
    plt.xlabel('Aylık Gelir (Binlerce TL)', fontsize=11)
    plt.ylabel('Kredi Notu', fontsize=11)
    plt.title('OvR: Karar Sınırları', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Olasılık dağılımları
    plt.subplot(2, 3, 5)
    probabilities = model.predict_proba(X)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        plt.hist(probabilities[:, i], bins=30, alpha=0.6, 
                label=name, color=color, edgecolor='black')
    plt.xlabel('Tahmin Edilen Olasılık', fontsize=11)
    plt.ylabel('Frekans', fontsize=11)
    plt.title('OvR: Olasılık Dağılımları', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Doğruluk metrikleri
    plt.subplot(2, 3, 6)
    accuracy = np.mean(y_pred == y)
    report = classification_report(y, y_pred, target_names=class_names, output_dict=True)
    
    metrics = ['precision', 'recall', 'f1-score']
    x_pos = np.arange(len(class_names))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        values = [report[class_name][metric] for class_name in class_names]
        plt.bar(x_pos + i*width, values, width, label=metric.capitalize(), alpha=0.8)
    
    plt.xlabel('Sınıf', fontsize=11)
    plt.ylabel('Skor', fontsize=11)
    plt.title(f'OvR: Metrikler (Genel Doğruluk: {accuracy:.3f})', fontsize=12, fontweight='bold')
    plt.xticks(x_pos + width, class_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim([0, 1.1])
    
    plt.tight_layout()
    plt.savefig('ovr_results.png', dpi=300, bbox_inches='tight')
    print("\nOvR görselleştirmeleri 'ovr_results.png' olarak kaydedildi.")
    plt.show()

if __name__ == "__main__":
    print("=" * 60)
    print("One-vs-Rest (OvR) Lojistik Regresyon")
    print("=" * 60)
    
    # Veriyi yükle
    try:
        df = pd.read_csv('credit_data.csv')
        X = df[['bias', 'income', 'credit_score']].values
        y = df['risk_class'].values
        income = df['income'].values
        credit_score = df['credit_score'].values
        print("Veri 'credit_data.csv' dosyasından yüklendi.")
    except FileNotFoundError:
        print("Veri dosyası bulunamadı. Önce '1_data_generation.py' çalıştırın.")
        exit(1)
    
    # Model oluştur ve eğit
    model = OvRLogisticRegression(learning_rate=0.01, n_iterations=1000)
    model.fit(X, y)
    
    # Tahmin yap
    y_pred = model.predict(X)
    accuracy = np.mean(y_pred == y)
    
    print(f"\nGenel Doğruluk: {accuracy:.4f}")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y, y_pred, 
                               target_names=['Düşük Risk', 'Orta Risk', 'Yüksek Risk']))
    
    # Ağırlık matrisini göster
    W = model.get_weights_matrix()
    print("\nAğırlık Matrisi (W):")
    print("Sınıf\\Özellik | Bias (w_0) | Gelir (w_1) | Kredi Notu (w_2)")
    print("-" * 65)
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    for i, name in enumerate(class_names):
        print(f"{name:15} | {W[i,0]:10.4f} | {W[i,1]:11.4f} | {W[i,2]:15.4f}")
    
    # Görselleştir
    visualize_ovr_results(model, X, y, income, credit_score)
    
    print("\n" + "=" * 60)
    print("OvR analizi tamamlandı!")
    print("=" * 60)

