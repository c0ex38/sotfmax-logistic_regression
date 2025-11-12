"""
Tüm Görselleştirmeler
OvR ve Softmax sonuçlarını karşılaştırmalı olarak gösterir
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Türkçe karakter desteği için
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def visualize_comparison(ovr_model, softmax_model, X, y, income, credit_score):
    """
    OvR ve Softmax modellerini karşılaştırmalı olarak görselleştirir
    """
    fig = plt.figure(figsize=(20, 12))
    
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    colors = ['green', 'orange', 'red']
    
    # 1. Eğitim kaybı karşılaştırması
    plt.subplot(3, 4, 1)
    # OvR kayıpları (ortalama)
    ovr_losses = []
    for class_label in range(3):
        ovr_losses.append(ovr_model.loss_history[class_label])
    ovr_avg_loss = np.mean(ovr_losses, axis=0)
    plt.plot(ovr_avg_loss, 'b-', label='OvR (Ortalama)', linewidth=2)
    plt.plot(softmax_model.loss_history, 'r-', label='Softmax', linewidth=2)
    plt.xlabel('İterasyon', fontsize=11)
    plt.ylabel('Kayıp', fontsize=11)
    plt.title('Eğitim Kaybı Karşılaştırması', fontsize=12, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. OvR Ağırlık Matrisi
    plt.subplot(3, 4, 2)
    W_ovr = ovr_model.get_weights_matrix()
    sns.heatmap(W_ovr, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                xticklabels=['Bias', 'Gelir', 'Kredi Notu'],
                yticklabels=class_names, cbar_kws={'label': 'Ağırlık'})
    plt.title('OvR: W Ağırlık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Sınıf', fontsize=10)
    plt.xlabel('Özellik', fontsize=10)
    
    # 3. Softmax Ağırlık Matrisi
    plt.subplot(3, 4, 3)
    W_softmax = softmax_model.get_weights_matrix()
    sns.heatmap(W_softmax, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                xticklabels=['Bias', 'Gelir', 'Kredi Notu'],
                yticklabels=class_names, cbar_kws={'label': 'Ağırlık'})
    plt.title('Softmax: W Ağırlık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Sınıf', fontsize=10)
    plt.xlabel('Özellik', fontsize=10)
    
    # 4. Ağırlık Farkları
    plt.subplot(3, 4, 4)
    W_diff = W_softmax - W_ovr
    sns.heatmap(W_diff, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                xticklabels=['Bias', 'Gelir', 'Kredi Notu'],
                yticklabels=class_names, cbar_kws={'label': 'Fark'})
    plt.title('Ağırlık Farkları (Softmax - OvR)', fontsize=12, fontweight='bold')
    plt.ylabel('Sınıf', fontsize=10)
    plt.xlabel('Özellik', fontsize=10)
    
    # 5. OvR Karışıklık Matrisi
    plt.subplot(3, 4, 5)
    y_pred_ovr = ovr_model.predict(X)
    cm_ovr = confusion_matrix(y, y_pred_ovr)
    sns.heatmap(cm_ovr, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('OvR: Karışıklık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Gerçek', fontsize=10)
    plt.xlabel('Tahmin', fontsize=10)
    
    # 6. Softmax Karışıklık Matrisi
    plt.subplot(3, 4, 6)
    y_pred_softmax = softmax_model.predict(X)
    cm_softmax = confusion_matrix(y, y_pred_softmax)
    sns.heatmap(cm_softmax, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Softmax: Karışıklık Matrisi', fontsize=12, fontweight='bold')
    plt.ylabel('Gerçek', fontsize=10)
    plt.xlabel('Tahmin', fontsize=10)
    
    # 7. OvR Karar Sınırları
    plt.subplot(3, 4, 7)
    x1_min, x1_max = income.min() - 0.5, income.max() + 0.5
    x2_min, x2_max = credit_score.min() - 10, credit_score.max() + 10
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 100),
                          np.linspace(x2_min, x2_max, 100))
    grid_points = np.c_[np.ones(xx1.ravel().shape[0]), 
                       xx1.ravel(), xx2.ravel()]
    Z_ovr = ovr_model.predict(grid_points).reshape(xx1.shape)
    plt.contourf(xx1, xx2, Z_ovr, alpha=0.3, levels=[-0.5, 0.5, 1.5, 2.5], 
                colors=colors)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        plt.scatter(income[mask], credit_score[mask], c=color, 
                   label=name, alpha=0.5, s=20, edgecolors='black', linewidth=0.3)
    plt.xlabel('Gelir (Bin TL)', fontsize=10)
    plt.ylabel('Kredi Notu', fontsize=10)
    plt.title('OvR: Karar Sınırları', fontsize=12, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # 8. Softmax Karar Sınırları
    plt.subplot(3, 4, 8)
    Z_softmax = softmax_model.predict(grid_points).reshape(xx1.shape)
    plt.contourf(xx1, xx2, Z_softmax, alpha=0.3, levels=[-0.5, 0.5, 1.5, 2.5], 
                colors=colors)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        plt.scatter(income[mask], credit_score[mask], c=color, 
                   label=name, alpha=0.5, s=20, edgecolors='black', linewidth=0.3)
    plt.xlabel('Gelir (Bin TL)', fontsize=10)
    plt.ylabel('Kredi Notu', fontsize=10)
    plt.title('Softmax: Karar Sınırları', fontsize=12, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # 9. OvR Olasılık Dağılımları
    plt.subplot(3, 4, 9)
    probs_ovr = ovr_model.predict_proba(X)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        plt.hist(probs_ovr[:, i], bins=30, alpha=0.6, label=name, 
                color=color, edgecolor='black')
    plt.xlabel('Olasılık', fontsize=10)
    plt.ylabel('Frekans', fontsize=10)
    plt.title('OvR: Olasılık Dağılımları', fontsize=12, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # 10. Softmax Olasılık Dağılımları
    plt.subplot(3, 4, 10)
    probs_softmax = softmax_model.predict_proba(X)
    for i, (color, name) in enumerate(zip(colors, class_names)):
        plt.hist(probs_softmax[:, i], bins=30, alpha=0.6, label=name, 
                color=color, edgecolor='black')
    plt.xlabel('Olasılık', fontsize=10)
    plt.ylabel('Frekans', fontsize=10)
    plt.title('Softmax: Olasılık Dağılımları', fontsize=12, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    
    # 11. Doğruluk Karşılaştırması
    plt.subplot(3, 4, 11)
    accuracy_ovr = np.mean(y_pred_ovr == y)
    accuracy_softmax = np.mean(y_pred_softmax == y)
    methods = ['OvR', 'Softmax']
    accuracies = [accuracy_ovr, accuracy_softmax]
    bars = plt.bar(methods, accuracies, color=['blue', 'red'], alpha=0.7, edgecolor='black')
    plt.ylabel('Doğruluk', fontsize=11)
    plt.title('Doğruluk Karşılaştırması', fontsize=12, fontweight='bold')
    plt.ylim([0, 1.1])
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{acc:.3f}', ha='center', fontsize=11, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 12. Örnek Tahmin (Görseldeki gibi)
    plt.subplot(3, 4, 12)
    example_x = np.array([[1, 4, 720]])  # Görseldeki örnek
    example_probs_ovr = ovr_model.predict_proba(example_x)[0]
    example_probs_softmax = softmax_model.predict_proba(example_x)[0]
    
    x_pos = np.arange(len(class_names))
    width = 0.35
    
    plt.bar(x_pos - width/2, example_probs_ovr, width, label='OvR', 
           alpha=0.7, color='blue', edgecolor='black')
    plt.bar(x_pos + width/2, example_probs_softmax, width, label='Softmax', 
           alpha=0.7, color='red', edgecolor='black')
    
    plt.xlabel('Sınıf', fontsize=10)
    plt.ylabel('Olasılık', fontsize=10)
    plt.title('Örnek: x_ext = [1, 4, 720]', fontsize=12, fontweight='bold')
    plt.xticks(x_pos, class_names, rotation=45, ha='right')
    plt.legend(fontsize=8)
    plt.ylim([0, 1.1])
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('comparison_results.png', dpi=300, bbox_inches='tight')
    print("\nKarşılaştırmalı görselleştirmeler 'comparison_results.png' olarak kaydedildi.")
    plt.show()

def visualize_data_overview(X, y, income, credit_score):
    """Veri setinin genel görselleştirmesi"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    class_names = ['Düşük Risk', 'Orta Risk', 'Yüksek Risk']
    colors = ['green', 'orange', 'red']
    
    # 1. Scatter plot
    ax = axes[0, 0]
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        ax.scatter(income[mask], credit_score[mask], 
                  c=color, label=name, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    ax.set_xlabel('Aylık Gelir (Binlerce TL)', fontsize=12)
    ax.set_ylabel('Kredi Notu', fontsize=12)
    ax.set_title('Kredi Risk Verisi Dağılımı', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Sınıf dağılımı
    ax = axes[0, 1]
    unique, counts = np.unique(y, return_counts=True)
    bars = ax.bar(class_names, counts, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Örnek Sayısı', fontsize=12)
    ax.set_title('Sınıf Dağılımı', fontsize=14, fontweight='bold')
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
               str(count), ha='center', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. Gelir dağılımı
    ax = axes[1, 0]
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        ax.hist(income[mask], bins=30, alpha=0.6, label=name, 
               color=color, edgecolor='black')
    ax.set_xlabel('Aylık Gelir (Binlerce TL)', fontsize=12)
    ax.set_ylabel('Frekans', fontsize=12)
    ax.set_title('Gelir Dağılımı (Sınıflara Göre)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Kredi notu dağılımı
    ax = axes[1, 1]
    for i, (color, name) in enumerate(zip(colors, class_names)):
        mask = y == i
        ax.hist(credit_score[mask], bins=30, alpha=0.6, label=name, 
               color=color, edgecolor='black')
    ax.set_xlabel('Kredi Notu', fontsize=12)
    ax.set_ylabel('Frekans', fontsize=12)
    ax.set_title('Kredi Notu Dağılımı (Sınıflara Göre)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data_overview.png', dpi=300, bbox_inches='tight')
    print("Veri genel görünümü 'data_overview.png' olarak kaydedildi.")
    plt.show()

if __name__ == "__main__":
    print("=" * 60)
    print("Görselleştirme Modülü")
    print("=" * 60)
    print("\nBu modül, OvR ve Softmax modellerini karşılaştırmalı olarak görselleştirir.")
    print("Önce 2_ovr_logistic_regression.py ve 3_softmax_regression.py çalıştırın.")
    print("\nGörselleştirme fonksiyonları:")
    print("  - visualize_comparison(): OvR ve Softmax karşılaştırması")
    print("  - visualize_data_overview(): Veri seti genel görünümü")

