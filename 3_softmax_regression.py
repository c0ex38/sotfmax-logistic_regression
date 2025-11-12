"""
Softmax Regresyon (Çoklu Sınıf Lojistik Regresyon)
Çoklu sınıf çapraz entropi kaybı kullanır
W ağırlık matrisi: (n_classes, n_features)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class SoftmaxRegression:
    """
    Softmax Regresyon
    Çoklu sınıf çapraz entropi kaybı ile eğitilir
    """
    
    def __init__(self, learning_rate=0.1, n_iterations=2000, regularization=0.001):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.W = None  # Ağırlık matrisi: (n_classes, n_features)
        self.loss_history = []
        
    def softmax(self, Z):
        """
        Softmax fonksiyonu
        Z: (n_samples, n_classes) - logitler
        Returns: (n_samples, n_classes) - olasılıklar
        """
        # Numerik kararlılık için: her satırdan maksimum değeri çıkar
        Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shifted)
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    
    def fit(self, X, y):
        """
        Softmax regresyon modelini eğitir
        
        X: (n_samples, n_features) - bias dahil
        y: (n_samples,) - sınıf etiketleri (0, 1, 2, ...)
        """
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        
        print(f"Softmax Regresyon Eğitimi Başlıyor...")
        print(f"Örnek sayısı: {n_samples}")
        print(f"Özellik sayısı: {n_features}")
        print(f"Sınıf sayısı: {n_classes}")
        print(f"W matrisi boyutu: ({n_classes}, {n_features})")
        print("-" * 60)
        
        # Ağırlık matrisini başlat (küçük rastgele değerler)
        self.W = np.random.randn(n_classes, n_features) * 0.01
        
        # One-hot encoding
        y_onehot = np.eye(n_classes)[y]
        
        # Gradient descent
        for iteration in range(self.n_iterations):
            # Forward pass
            Z = X @ self.W.T  # (n_samples, n_classes)
            probabilities = self.softmax(Z)  # (n_samples, n_classes)
            
            # Kayıp (çoklu sınıf çapraz entropi)
            loss = -np.mean(np.sum(y_onehot * np.log(probabilities + 1e-15), axis=1))
            
            # Regularizasyon ekle
            if self.regularization > 0:
                loss += self.regularization * np.sum(self.W ** 2)
            
            self.loss_history.append(loss)
            
            # Gradient hesapla
            # dL/dW = X^T @ (probabilities - y_onehot) / n_samples
            gradient = (probabilities - y_onehot).T @ X / n_samples
            
            # Regularizasyon gradient'i
            if self.regularization > 0:
                gradient += 2 * self.regularization * self.W
            
            # Ağırlıkları güncelle
            self.W -= self.learning_rate * gradient
            
            # İlerleme göster
            if (iteration + 1) % 400 == 0:
                print(f"İterasyon {iteration + 1}/{self.n_iterations}, Kayıp: {loss:.4f}")
        
        print(f"\nEğitim tamamlandı! Final kayıp: {loss:.4f}")
        print("=" * 60)
    
    def predict_proba(self, X):
        """
        Her sınıf için olasılık tahminleri döndürür
        
        Returns: (n_samples, n_classes) - her örnek için her sınıfın olasılığı
        """
        Z = X @ self.W.T
        return self.softmax(Z)
    
    def predict(self, X):
        """En yüksek olasılıklı sınıfı tahmin eder"""
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)
    
    def get_weights_matrix(self):
        """W ağırlık matrisini döndürür"""
        return self.W.copy()

def visualize_softmax_results(model, X, y, income, credit_score):
    """Softmax sonuçlarını görselleştirir"""
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Eğitim kaybı eğrisi
    plt.subplot(2, 3, 1)
    plt.plot(model.loss_history, 'b-', linewidth=2)
    plt.xlabel('İterasyon', fontsize=11)
    plt.ylabel('Kayıp (Çoklu Sınıf Çapraz Entropi)', fontsize=11)
    plt.title('Softmax: Eğitim Kaybı Eğrisi', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 2. W ağırlık matrisi heatmap (görseldeki gibi)
    plt.subplot(2, 3, 2)
    W = model.get_weights_matrix()
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    feature_names = ['Bias (w_0)', 'Gelir (w_1)', 'Kredi Notu (w_2)']
    
    sns.heatmap(W, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                xticklabels=feature_names,
                yticklabels=class_names, 
                cbar_kws={'label': 'Ağırlık Değeri'})
    plt.title('Softmax: W Ağırlık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Sınıf', fontsize=11)
    plt.xlabel('Özellik', fontsize=11)
    
    # 3. Karışıklık matrisi
    plt.subplot(2, 3, 3)
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Softmax: Karışıklık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Gerçek', fontsize=11)
    plt.xlabel('Tahmin', fontsize=11)
    
    # 4. Karar sınırları (2D projeksiyon)
    plt.subplot(2, 3, 4)
    x1_min, x1_max = income.min() - 0.5, income.max() + 0.5
    x2_min, x2_max = credit_score.min() - 10, credit_score.max() + 10
    
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 100),
                          np.linspace(x2_min, x2_max, 100))
    
    grid_points = np.c_[np.ones(xx1.ravel().shape[0]), 
                       xx1.ravel(), 
                       xx2.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx1.shape)
    
    plt.contourf(xx1, xx2, Z, alpha=0.3, levels=[-0.5, 0.5, 1.5, 2.5], 
                colors=['green', 'orange', 'red'])
    
    colors = ['green', 'orange', 'red']
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        plt.scatter(income[mask], credit_score[mask], 
                   c=color, label=name, alpha=0.7, s=30, edgecolors='black', linewidth=0.5)
    
    plt.xlabel('Aylık Gelir (Binlerce TL)', fontsize=11)
    plt.ylabel('Kredi Notu', fontsize=11)
    plt.title('Softmax: Karar Sınırları', fontsize=12, fontweight='bold')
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
    plt.title('Softmax: Olasılık Dağılımları', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Örnek tahmin (görseldeki gibi)
    plt.subplot(2, 3, 6)
    # Görseldeki örnek: x_ext = [1, 4, 720]
    example_x = np.array([[1, 4, 720]])
    example_probs = model.predict_proba(example_x)[0]
    example_pred = model.predict(example_x)[0]
    
    bars = plt.bar(class_names, example_probs, color=colors, alpha=0.7, edgecolor='black')
    plt.ylabel('Olasılık', fontsize=11)
    plt.title(f'Örnek Tahmin: x_ext = [1, 4, 720]\nTahmin: {class_names[example_pred]}', 
              fontsize=12, fontweight='bold')
    plt.ylim([0, 1.1])
    plt.xticks(rotation=45)
    
    # Değerleri göster
    for bar, prob in zip(bars, example_probs):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{prob:.3f}', ha='center', fontsize=10, fontweight='bold')
    
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('softmax_results.png', dpi=300, bbox_inches='tight')
    print("\nSoftmax görselleştirmeleri 'softmax_results.png' olarak kaydedildi.")
    plt.show()

def test_example_from_image(model):
    """Görseldeki örneği test eder: x_ext = [1, 4, 720]"""
    print("\n" + "=" * 60)
    print("Görseldeki Örnek Test Ediliyor...")
    print("=" * 60)
    
    # Görseldeki örnek
    x_ext = np.array([[1, 4, 720]])  # [bias, gelir (4k TL), kredi notu (720)]
    
    probabilities = model.predict_proba(x_ext)[0]
    prediction = model.predict(x_ext)[0]
    
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    
    print(f"\nGirdi Vektörü (x_ext):")
    print(f"  x_0 (Bias): {x_ext[0, 0]}")
    print(f"  x_1 (Aylık Gelir): {x_ext[0, 1]} (4000 TL)")
    print(f"  x_2 (Kredi Notu): {x_ext[0, 2]}")
    
    print(f"\nTahmin Edilen Olasılıklar:")
    for i, (name, prob) in enumerate(zip(class_names, probabilities)):
        print(f"  {name}: {prob:.4f} ({prob*100:.2f}%)")
    
    print(f"\nTahmin Edilen Sınıf: {class_names[prediction]}")
    
    # W matrisi ile hesaplama göster
    W = model.get_weights_matrix()
    print(f"\nW Matrisi ile Hesaplama:")
    print(f"W matrisi ({W.shape[0]}x{W.shape[1]}):")
    print("Sınıf\\Özellik | Bias (w_0) | Gelir (w_1) | Kredi Notu (w_2)")
    print("-" * 65)
    for i, name in enumerate(class_names):
        print(f"{name:15} | {W[i,0]:10.4f} | {W[i,1]:11.4f} | {W[i,2]:15.4f}")
    
    print(f"\nLogitler (z_k = W_k^T @ x_ext):")
    z = x_ext @ W.T
    for i, name in enumerate(class_names):
        print(f"  {name}: z_{i+1} = {z[0, i]:.4f}")
    
    print(f"\nSoftmax sonrası olasılıklar:")
    for i, name in enumerate(class_names):
        print(f"  {name}: P(y={i}|x) = {probabilities[i]:.4f}")

if __name__ == "__main__":
    print("=" * 60)
    print("Softmax Regresyon (Çoklu Sınıf Lojistik Regresyon)")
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
    model = SoftmaxRegression(learning_rate=0.01, n_iterations=1000, regularization=0.001)
    model.fit(X, y)
    
    # Tahmin yap
    y_pred = model.predict(X)
    accuracy = np.mean(y_pred == y)
    
    print(f"\nGenel Doğruluk: {accuracy:.4f}")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y, y_pred, 
                               target_names=['Düşük Risk', 'Orta Risk', 'Yüksek Risk']))
    
    # W ağırlık matrisini göster
    W = model.get_weights_matrix()
    print("\n" + "=" * 60)
    print("W Ağırlık Matrisi (Görseldeki Format):")
    print("=" * 60)
    print("Sınıf\\Özellik | Bias (w_0) | Gelir (w_1) | Kredi Notu (w_2)")
    print("-" * 65)
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    for i, name in enumerate(class_names):
        print(f"{name:15} | {W[i,0]:10.4f} | {W[i,1]:11.4f} | {W[i,2]:15.4f}")
    
    # Görseldeki örneği test et
    test_example_from_image(model)
    
    # Görselleştir
    visualize_softmax_results(model, X, y, income, credit_score)
    
    print("\n" + "=" * 60)
    print("Softmax analizi tamamlandı!")
    print("=" * 60)

