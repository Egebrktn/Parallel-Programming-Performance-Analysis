import pandas as pd
import numpy as np
import time
import multiprocessing
from functools import partial

def train(X, y):# lineer regresyon w ağırlıklarını hesaplama
    XtX = np.dot(X.T, X) # X'in transpozu ile X'i çarp
    XtX_inv = np.linalg.inv(XtX) # Tersi al
    Xty = np.dot(X.T, y) # X'in transpozu ile y'yi çarp
    weights = np.dot(XtX_inv, Xty) # Son ağırlıkları bul
    return weights

def tahmin(data_chunk, weights): #her işlemci tarafından ayrı ayrı çalıştırılcak tahmin fonksiyonu
    return np.dot(data_chunk, weights) # Kendiisne gelen veri parçasını alır ve w ile çarpar y=x*w

def parallel(X, weights, islemci_sayisi): #veriyi parçalara bölüp her işlemciye veriyi atar sonra işlemler bitince sonuçları birleştirir
    chunks = np.array_split(X, islemci_sayisi) # Veriyi işlemci sayısı kadar parçaya böl
    worker = partial(tahmin, weights=weights) # weights sabit argüman olarak worker fonksiyonuna verilir
    
    with multiprocessing.Pool(processes=islemci_sayisi) as pool: # process pool oluştur 
        results = pool.map(worker, chunks) #map fonksiyonu ile parçaları tüm işlemcilere dağıt
    
    final = np.concatenate(results) # Sonuçları birleştir
    return final

if __name__ == '__main__': 
    print("--- Paralel Programlama Projesi Başlatılıyor ---")

    df = pd.read_csv('housing_subset.csv') # veri setini oku
    print(f"Veri seti yüklendi: {df} ({len(df)} satır)")

    # input output ayrımı
    X1 = df.iloc[:, -4:].values   # Son 4 sütun input
    y = df.iloc[:, 0:1].values # İlk sütun output
    
    # Bias (w0) hesaplamak için X matrisinin başına 1'lerden oluşan bir sütun ekle (formül için gereklidir)
    ones = np.ones((X1.shape[0], 1)) 
    X = np.hstack((ones, X1))
    
    print(f"Girdi Matrisi Boyutu: {X.shape}") # matris boyutu

    # model eğitimi
    print("Model eğitiliyor (Ağırlıklar hesaplanıyor)...")
    weights = train(X, y) # train fonksiyonunu çalıştır (w ağırlıkları hesaplanır)
    print("Eğitim tamamlandı.")

    islemci_sayilari = [1, 4, 8, 16] #işlemci sayılarını belirleme
    sureler = [] #süreleri yazacağımız array
    
    print("\n--- Performans Testleri Başlıyor ---")
    for i in islemci_sayilari:
        start_time = time.time() #başlangıç zamanı
        
        if i == 1:
            y_tahmin = np.dot(X, weights) # seri çalışmada direkt numpy matris çarpımı yapıyor
        else:
            y_tahmin = parallel(X, weights, i) #paralel çalıştırma
            
        end_time = time.time() #bitiş zamanı
        sure = end_time - start_time # süre hesaplama
        sureler.append(sure) # süreleri array'e ekleme
        
        print(f"İşlemci Sayısı: {i:2} | Süre: {sure:.6f} saniye")

    # D. ANALİZ VE RAPORLAMA (SPEEDUP & EFFICIENCY)
    # -----------------------------------------------------
    seri = sureler[0]
    speedups = [seri / t for t in sureler]
    efficiencies = [s / p for s, p in zip(speedups, islemci_sayilari)]
    
    print("\n--- Sonuçlar ---")
    print(f"{'İşlemci':<10} {'Süre (s)':<15} {'Hızlanma':<15} {'Verimlilik':<15}")
    for i, islemci in enumerate(islemci_sayilari):
        print(f"{islemci:<10} {sureler[i]:<15.6f} {speedups[i]:<15.4f} {efficiencies[i]:<15.4f}")

