# Veri kaynağı

[Nicolas Carbone, 200+ Financial Indicators of US stocks (2014–2018)](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks-20142018). Veri kartı kaynak olarak Financial Modeling Prep API ve pandas_datareader araçlarını belirtiyor. Lisans alanında “Data files © Original Authors” yazıyor. Yeniden dağıtım izni varsayılmadı. Kaynağı görüntülemek ve dosyaları indirmek farklı erişim koşulları gerektirebilir.

Arşivi data/raw/archive.zip olarak kaydedin veya beş dosyayı doğrudan data/raw/ içine açın.

- 2014_Financial_Data.csv
- 2015_Financial_Data.csv
- 2016_Financial_Data.csv
- 2017_Financial_Data.csv
- 2018_Financial_Data.csv

Hazır modellerle çalışan restore.py her CSV'nin SHA-256 özetini results/audit.csv ile karşılaştırır. Bilinmeyen bir ZIP'in içeriğini topluca çıkartmaz. Orijinal dosyalar korunur. Sürüm değişirse denetim ve eğitim yeniden yapılmalıdır.

Fiyat dönemi sonraki takvim yılının ilk ve son işlem günleri arasındadır. Kartın 2015 → 2016 örneği bu tanımı verir. Gerçek işlem günleri, kullanılan fiyat türü, temettü ve bölünme ayarlamaları ham CSV'den bağımsız doğrulanamaz. Kaynakta açıklanma zamanı, revizyon tarihi, CIK, kapanan firmaların tam listesi ve sürekli şirket kimliği yoktur.
