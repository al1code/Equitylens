# Geliştirme deneyleri · 17 Aralık 2026

Kararlar çalıştırmadan önce yazıldı. Finansal yıllar yalnız 2014–2017. Tohum 42. 2018 finansalları ve 2019 fiyatları önceden görüldüğü için yalnız dondurulmuş karşılaştırma. Yeni denemeler uygulamadaki modelleri kendiliğinden değiştirmez.

1. **Yeniden üretim.** Aday nesnelerini ayırmak mevcut kazananı değiştirmemeli. İlk arama uzayı, 25 sınıflandırma ve 6 regresyon ayarı korunur. Kabul için seçim ve üç dilim ortalamaları önceki BA ve MAE ile 1e-6 içinde eşleşmeli.
2. **Girdi duyarlılığı.** Dondurulmuş orman (100 ağaç, derinlik 6, dengeli ağırlık) ve aynı dilimlerde fiyatla bağlantılı altı alan çıkarılır. Ayrı bir koşulda yalnız kaynak ROA çıkarılır. BA kaybının bir puandan küçük olması ilgili alanlar olmadan benzer ayrım gücüne işaret eder. Birlikte çıkarma ayrıca ölçülür.
3. **Kapsam.** Gözlenen sayı en az 1, 6 veya 15 olan satırlar için aynı doğrulama alt kümesinde tam eğitim ile sadece uygun satırlarda eğitim karşılaştırılır. BA değişimi, kapsam ve dönemler ayrı raporlanır. Eşikler keşif amaçlıdır. Arayüzde sıfır gözlemde tahmin sunulmaz.
4. **Zaman.** Aynı kod, sektör ve ardışık yılla eşleşmiş satırlarda cari ve bir yıl gecikmeli girdiler karşılaştırılır. Ayrıca aynı doğrulama yıllarında en yakın eğitim yılını atlama etkisi ölçülür. Her iki deneyde iki dilim. BA kaybı ve örneklem kapsamı raporlanır. Eksik yayın tarihi nedeniyle hiçbir koşul gerçek zamanlı işlem kanıtı vermez.
5. **Orman ayarları.** Derinlik 4, 6, 9 ve yaprak alt sınırı 10, 20, 40 çaprazlanır. Diğer ayarlar sabit. Dondurulmuş ayara göre üç yıllık ortalama BA en az 0,005 ve en az iki dilim iyileşirse yeni aday olarak değerlendirilir.
6. **Dayanıklı regresyon.** Medyan ile Huber kayıplı boosting, mutlak kayıplı boosting ve işaretli log hedefli Ridge karşılaştırılır. Değerlendirme her zaman özgün yüzde ölçeğinde. Medyana göre üç yıllık MAE en az %1 düşmeli ve en az iki dilim iyileşmeli. MSE, RMSE, R² ve uç hedeflerin hata payı teşhis içindir.

Eşit ağırlıklı dilim ortalamaları kullanılır. Doğrulama örneklemleri farklı olan satırlar birlikte sıralanmaz. Başarı ölçütleri bu çalışmanın tercihidir. Yeni bağımsız dönem bulunmadan genelleme iddiası kurulmaz.
