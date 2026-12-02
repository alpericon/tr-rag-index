# Türkçe RAG'de indeksleme: hangi tercih gerçekten fark ediyor?

Türkçe belgeler üzerinde RAG kurarken hep aynı sorulara takılıyorsunuz: belgeyi nasıl parçalamalı, BM25 Türkçe
eklerle baş edebiliyor mu, hangi embedding modeli, reranker şart mı? İngilizce için bu soruların bolca cevabı var,
Türkçe için çok az. Ben de bunları uzun Türkçe Wikipedia makaleleri üzerinde ölçtüm. Bu yazı sonuçların kısa hâli;
tüm tablolar [İngilizce raporda](report.md).

## Düzenek

Veri, RAGTurk'ün Wikipedia kısmı: 2.790 uzun makale ve her makale için yapay zekâyla üretilmiş iki soru. İlk soru
genelde tek bir pasaja dayanan bir olgu sorusu, ikincisi genelde iki ya da üç pasajı birlikte okumayı gerektiren bir yorum
sorusu. Soruları 20/80 oranında geliştirme ve test kümelerine ayırdım. Her ayarı geliştirme kümesinde seçtim; 4.463
soruluk test kümesini yalnızca bir kez, en sonda açtım. Arama her zaman bütün korpus üzerinde yapıldı (varsayılan
parçalamayla 33.341 parça).

Parça boyutu karşılaştırmayı bozmasın diye bağlam bütçesi 512 token'da sabit; büyük parça seçen sistem fazladan metin
kazanmıyor. İki ölçüt kullandım:

- hit@512: sorunun dayandığı metnin en az yarısı bütçeye giriyor mu?
- answer@512: cevap kaynak metinde birebir geçiyorsa (1.275 soru), cevabın tamamı bütçede mi?

Karar kuralını test koşusundan önce yazdım. Bir değişiklik ancak en az +2 puan kazandırıyor ve Holm düzeltmeli p
değeri 0,05'in altındaysa "önerilir". Anlamlı ama küçük farkları "eşiğin altında" diye ayrı raporladım, böylece
pratikte önemsiz bir farkı kazanç diye sunmadım.

## İşe yarayanlar

Ön kayıtlı yedi iddiadan üçü kuralı geçti.

BM25'i düz token'lar yerine Zeyrek lemmaları üzerinde çalıştırmak hit@512'yi +4,37 puan artırıyor. Snowball kökleri
de işe yarıyor (+2,82), ama lemmanın kazancı daha yüksek. Türkçenin ekleri sözcük tabanlı aramayı zorluyor ve basit bir morfoloji adımı
bunun bir kısmını telafi ediyor.

e5'in adaylarını çok dilli bge-reranker-v2-m3 ile yeniden sıralamak +3,52 hit@512 ve +4,16 answer@512 kazandırıyor.

En büyük kazanç bağlamsal aramadan geldi. Küçük bir dil modeli (Qwen3-4B) her parçaya kısa bir bağlam cümlesi yazıyor
ve parça bu cümleyle birlikte indeksleniyor. Bu, lemmalı BM25'i +8,20 puan yukarı taşıyor.

![Ön kayıtlı iddialar](figures/primary_claims.png)

## İşe yaramayanlar ve tuzaklar

Başlıklara göre bölen 256 token'lık parçalama (`struct-256`), RAGTurk'ün kendi parçalarından anlamlı biçimde farklı
değil (BM25 ile +0,94, bge-m3 ile +0,71). Büyük sabit parçalar ise zarar veriyor: 1.024 token'lık parçalarla bge-m3'ün
answer@512'si 19,84 puan düşüyor (Δ -19,84). Olası sebep, uzun bir parçanın cevabı 512 token'lık bütçenin dışına
itmesi.

Embedding tarafında e5 (`multilingual-e5-large`), bge-m3'ü +1,23 puanla geçiyor; fark anlamlı ama eşiğin altında.
Türkçeye özel iki embedding modeli bge-m3'ün açıkça gerisinde kaldı (Δ -9,16 ve -19,18).

Reranker seçimi önemli. RAGTurk makalesinin kullandığı İngilizce `ms-marco-MiniLM-L12-v2` sonucu 15,06 puan
düşürüyor (Δ -15,06). Qwen3-Reranker'ın Türkçe ince ayarlı bir sürümü ise tamamen çöküyor (Δ -45,01).

Late chunking beni neredeyse yanıltıyordu. Bu yöntemde belge uzun pencerelerle kodlanıyor ve her parçanın vektörü bu
kodlamadan çıkarılıyor. e5 ile hit@512'de +2,85 kazandırıyor; yalnızca ona bakılsa önerilirdi. Ama answer@512'de
12,08 puan kaybettiriyor (Δ -12,08). Geliştirme kümesindeki analize göre model doğru belgeyi buluyor, ama doğru
pasajı daha seyrek buluyor. bge-m3 ile iki ölçütte de çöküyor (hit@512'de Δ -45,15, answer@512'de Δ -57,18).

## Uçtan uca: cevaplar ne kadar doğru?

Retrieval puanının cevaba yansıyıp yansımadığını görmek için 500 test sorusunu dört pipeline ile Qwen3-4B'ye
cevaplattım. Cevapları yine bir 4B model değerlendirdi:

- basit temel çizgi (`fixed-512` + e5, reranker yok): %50,6
- `struct-256` + e5 + reranker: %55,0 (temel çizgiden farkı anlamlı değil)
- C0, lemmalı BM25 + e5 hibriti + reranker: %56,2
- C1, aynı hibrit bağlamsal indekslerle: %57,2

C0 ve C1 temel çizgiye göre önerilir (+5,60 ve +6,60) ama birbirlerinden anlamlı biçimde farklı değiller.

![Uçtan uca doğruluk](figures/phase2_accuracy.png)

Değerlendirici modelin güvenilir olup olmadığını görmek için 100 cevabı elle etiketledim. Uyum %87,0, Cohen kappası
0,729; ön kayıtlı %80 eşiğinin üstünde. Değerlendirici benden biraz daha katı çıktı.

Yorum soruları her pipeline'da %35,2 ile %38,0 arasında takılıyor. Retrieval bu sorularda biraz zayıf (C0'da hit@512
olgu sorularında 90,94, yorum sorularında 83,69), ama farkın çoğu muhtemelen üretici modelden geliyor.

## Hangi pipeline'ı seçtim?

C0: `struct-256` parçalar, lemmalı BM25 ile e5'in hibriti ve bge-reranker-v2-m3. hit@512'de 87,54, answer@512'de
97,65.

Geliştirme kümesi aslında bağlamsal sürümü (C1) seçmişti. Testte C1, C0'ı yalnızca +0,43 puan geçiyor; anlamlı ama
eşiğin çok altında. Reranker, bileşenler arasındaki farkların çoğunu kapatıyor gibi görünüyor. Bu küçük fark için bütün korpusa
bağlam üretmek 8 GB'lık bir dizüstü GPU'da 3,7 saat sürdü. Daha ucuz olan C0'ı seçmem bir maliyet yargısı, karar
kuralının sonucu değil. Bağlamsal arama BM25'te açıkça işe yaradığı için BM25'e ağırlık veren bir sistemde C1'i haklı
çıkarabilir, ama böyle bir sistemi test etmedim.

Wikipedia'daki (D1) sonuçlara göre, Türkçe RAG kuran birine önerim şu sırayla:

1. BM25 kullanıyorsanız lemmalı BM25'e geçin.
2. bge-reranker-v2-m3 gibi çok dilli bir reranker ekleyin. Denediğim İngilizce reranker zarar verdi.
3. Büyük sabit parçalardan kaçının. Başlıklara göre bölmekle korpusun kendi parçaları arasında anlamlı bir fark yok.
4. Sisteminiz BM25'e dayanıyorsa bağlamsal aramayı deneyin. Reranker'lı bir hibritte bedeli büyük, getirisi küçük.

## Sınırlar

- Sonuçlar yalnızca Wikipedia üzerinde ölçüldü. İkinci korpus olarak planladığım Türkçe mevzuatı, soru üretiminin API
  maliyeti yüzünden erteledim; bir sonucun başka alanlara genelleşip genelleşmediğini bilmiyorum.
- Sorular yapay zekâyla kaynak metinden üretildi ve bu BM25'i kayırabilir. Test sorularını kaynakla sözcük örtüşmesine
  göre ikiye böldüğümde her iddiada iki sistemin sırası iki yarıda da aynı kaldı.
- Üretici ve değerlendirici aynı aileden iki 4B model ve hepsi tek bir 8 GB GPU'da koştu. Ön kayıtlı 8B değerlendirici
  bu GPU'ya sığmadı.
- Değerlendiricinin cevabını okuyan ayrıştırıcı, "kısmen doğru" diyen birkaç cevabı doğru saydı; talimata göre bunlar
  yanlış sayılmalıydı.
- Uçtan uca karşılaştırma 500 soruyla sınırlı.

Tüm tablolar ve yeniden üretme adımları [raporda](report.md), kod ve planlar [repoda](../README.md).
