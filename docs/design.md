# Türkçe RAG'de doküman tarafı: indeksleme kararları ne kadar önemli?

**Durum:** ONAYLANDI 2026-11-25 · **Çalışma adı:** `tr-rag-index`

## 1. Neden bu proje: boşluk

Türkçe RAG üzerine en yakın çalışma **RAGTurk** (SIGTURK 2026). Bu çalışma bilinçli olarak sorgu tarafına ve
retrieval sonrasına odaklanıyor: HyDE, sorgu yeniden yazma, reranking, bağlam genişletme, özetleme. İndeksleme
tarafındaki her şeyi sabit tutuyor:

| RAGTurk'te sabit tutulan | Değer |
|---|---|
| Chunking | Header-aware, 1000 karakter, 200 overlap |
| Embedding | Yalnızca `embeddinggemma` |
| Sparse/hybrid | Yok, yalnızca dense |
| Reranker | `ms-marco-MiniLM-L-12-v2` (İngilizce bir model) |
| Değerlendirme | n=100 soru, anlamlılık testi yok |
| Alan | Wikipedia ve web, uzun resmi doküman yok |

RAGTurk'ün kendi "future work" listesinde tam olarak bunlar var: hukuk metinleri, lemma-aware sparse retrieval
ve "document-side, index-time methods".

TR-MTEB ve TurkColBERT ise embedding modellerini karşılaştırıyor. Ama çeviri BEIR setleri ve kısa dokümanlar
kullanıyorlar, RAG hattı ve chunking yok.

**Bizim sorumuz:** Uzun, yerli Türkçe dokümanlarda indeksleme kararlarının (chunking, Türkçe morfolojiye duyarlı
sparse arama, embedding modeli, contextual retrieval / late chunking, reranker) retrieval'a ve cevap kalitesine
etkisi ne? Her karşılaştırma eşleştirilmiş anlamlılık testiyle yapılacak.

## 2. Araştırma soruları

- **RQ1, chunking:** Sabit boyut, yapıya duyarlı (Wikipedia'da başlık, mevzuatta *madde*) ve boyut taraması (~256/512/1024 token).
  Ana metrik cevap-bağlamda@512, hit yardımcı metrik (§4).
- **RQ2, Türkçe sparse:** BM25 üç varyantla: ham token, Snowball Türkçe stemmer, lemma (Zeyrek/Zemberek).
  Ayrıca dense ile hybrid (RRF).
- **RQ3, embedding:** Çok dilli modeller (`bge-m3`, `multilingual-e5-large`, `Qwen3-Embedding-0.6B`) ve
  Türkçeye özel modeller (`Mursit-Large-TR-Retrieval`, `trmteb/turkish-embedding-model`).
  - `embeddinggemma` (RAGTurk'ün embedder'ı) 2026-11-25'te kapsamdan çıkarıldı (Alper'in kararı): lisans
    onayı (gated) gerektiriyor ve proje RAGTurk ile doğrudan karşılaştırmayı hedeflemiyor. İleride ek bir koşu
    olarak eklenebilir.
- **RQ4, bağlam ekleme:** Contextual retrieval (LLM her chunk'a doküman bağlamı yazar) ve late chunking
  (uzun bağlamlı embedder ile önce dokümanı embed edip sonra chunk'lara pool etmek). Karşılaştırma tabanı en iyi RQ1–3 konfigürasyonu.
- **RQ5, reranker:** İngilizce `ms-marco-MiniLM` (RAGTurk'ün kullandığı), çok dilli `bge-reranker-v2-m3` ve `Qwen3-Reranker-0.6B`.
- **Faz 2, uçtan uca:** En iyi 2–3 konfigürasyonun cevap doğruluğu, **basit bir taban** ile karşılaştırılır.
  Taban: sabit chunk'lar ve tek bir embedder, reranker yok. (2026-11-25: RAGTurk'e yakın referans hat yerine
  bu taban kullanılıyor; proje RAGTurk ile doğrudan karşılaştırmayı hedeflemiyor, RAGTurk ilgili çalışma olarak
  anlatılır.)

## 3. Veri

**D1, RAGTurk Wikipedia bölümü** (`metunlp/ragturk`, `formal_5k`)
- Makaleye göre 4.891 makale ve ~9.8k soru var. Ancak **HF release'inde yalnızca 2.790 makale JSON'u bulunuyor**
  (2026-11-25'te kontrol edildi), bu da yaklaşık 5.6k soru demek. Biz release'teki kadarını kullanıyoruz; kesin
  sayılar M0 veri raporunda. Makaleler ortalama ~4.7k karakter. Soruların ~%55'i factual, ~%45'i interpretation.
- Her makalede 2 soru var. 1. soru neredeyse hep factual ve tek chunk'lı. 2. soru çoğunlukla interpretation ve
  2–3 **ardışık** chunk'lı; bu chunk'ların arasında yalnızca whitespace ya da bölüm başlığı var. İlk tahmin
  ("overlap yüzünden") yanlış çıktı. Ayrıntı M0 veri raporunda.
- Kritik özellik: her chunk'ın `start_char`/`end_char` offset'i var. Bu yüzden gold'u **karakter aralığı (span)**
  olarak çıkarabiliyoruz. Böylece kendi chunking'imizle yeniden bölsek bile hangi chunk'ın ilgili olduğunu hesaplayabiliyoruz.
- Lisans **CC-BY-NC-SA-4.0**. Bundan türettiğimiz değerlendirme verisi de NC-SA olur. Bu araştırma için sorun değil.
- Web bölümü (ortalama 1.5k karakter) kapsam dışı. Dokümanlar kısa olduğu için chunking farkı orada görünmez.

**D2, Mevzuat (kendi setimiz)**
- Korpus: `hasankursun/turkish-legislation-corpus`. 899 yürürlükteki kanun, CC-BY-4.0, kaynağı mevzuat.gov.tr.
  Resmî metinler FSEK md. 31 kapsamında, yani koruma dışında.
- Kanunları madde madde parse ediyoruz. Gold = ilgili madde span'ı (gerekirse birden fazla).
- Soru üretimi: Claude rastgele örneklenen maddelerden soru üretir. Prompt'ta **madde metnini kopyalamadan,
  vatandaşın soracağı dille** sorulması istenir. İkinci bir model tutarlılık kontrolü yapar.
- **Elle doğrulama:** Alper 300 soruluk rastgele bir örneği etiketler (geçerli / gold yanlış / sorunlu). Ölçülen
  hata oranını raporlarız.
- Hedef ~1200 soru.
- Her soru, gold madde içinde **birebir geçen kısa bir cevap metni** de taşımalı. RQ1'in ana metriği
  (cevap-bağlamda) D2'de de uygulanabilsin diye bu şart (Review 2, bulgu 4). M1 planında soru üretimi ve elle
  doğrulama bunu kontrol edecek.

**Ayırım:** Her iki sette soruların %20'si dev (ayar ve iterasyon için), %80'i test. Test yalnızca bir kez,
sonda raporlanır.

## 4. Metodoloji

**Sabit bağlam bütçesi.** Farklı boyutlarda chunk'ları "top-k" ile karşılaştırmak hileli olur, çünkü büyük chunk
daha çok metin taşır. Bu yüzden metrikler sabit bir **bağlam bütçesi** üzerinden tanımlanıyor. Bütçe metin
miktarını eşitliyor ama gold'un genişliğinden gelen boyut bağımlılığını tamamen gidermiyor (aşağıda RQ1).

**DONDURULDU 2026-11-25.** Seçenek A; RQ1 metriği Review 1'den sonra eklendi; RQ1 kuralı Review 2'den sonra
(a) olarak belirlendi. Hepsini Alper onayladı; Review 2 APPROVE.
Kararlar M0 veri raporuna dayanıyor ([results/m0_data_report.md](../results/m0_data_report.md)) ve hiçbir
retrieval sonucu görülmeden verildi.

- **Gold:** Bir sorunun ilgili chunk'larının karakter span'ları alınır. Örtüşen ya da bitişik olanlar
  birleştirilir. Chunk'lar arasındaki boşluk ya da başlık metni gold'a **dahil edilmez**.
- **Hit@B (ana metrik):** Sıralı span'lar B Qwen3 token'ı dolana kadar alınır; bütçeyi aşan span token
  sınırında kesilir. Soru başarılı sayılır, eğer sorunun **tüm gold karakterlerinin toplamının en az %50'si**
  bağlamda yer alıyorsa. Bu, soru başına tek bir ölçü demek (`CoverageResult.hit`).
  - Gerekçe: Çok chunk'lı gold'ların hepsi 2–3 ardışık chunk. Aralarındaki 2.894 boşluğun 2.531'i yalnızca
    whitespace, 363'ü yalnızca başlık. Yani ayrı bölgeler RAGTurk'ün chunk'lama biçiminden kaynaklanıyor ve
    tek bir kanıt grubu olarak sayılmalılar.
  - İlk uygulamada boşluklar bölgeye katılıyordu ve iki sağlama vakası başarısız oldu (`= X =` biçiminde tek
    `=`'li başlık; 120 karakterlik başlık bloğu yüzünden gold chunk'ların kendisinin yalnızca %47.6 kapsaması).
    Toplamı tek grup olarak almak aynı niyeti regex'e ihtiyaç duymadan karşılıyor.
  - **Ana değer B=512** (2026-11-26'da 1024'ten değiştirildi, aşağıda). İkincil değerler B=1024 ve B=2048.
    Oracle tavanları M0 raporunda (B=512'de %99.8).
  - **Neden 512 (M2 smoke testi, Alper onayladı, seçenek A):** Dev sorularının %49.8'inde doküman 1024 token'a
    tamamen sığıyor. Bu yüzden doğru dokümanın chunk'ları rastgele sıralansa bile Hit@1024 %80–85 çıkıyor ve
    chunking ile doküman içi sıralamanın etkisini ölçecek alan ~%15–20'ye iniyor. B=512'de bu taban %53–61
    (fixed-1024'te %71). Değerler tüm dev setinde, M2 sonuçlarından.
    Değişikliğin gerekçesi, hiçbir konfigürasyonu tercih etmeyen doküman içi rastgele tabandır. Ancak smoke
    testte 3 chunking için 100 soruluk BM25 sonuçları B=1024'te görülmüştü; bu not şeffaflık için burada.
  - Her tabloda **doküman içi rastgele taban** da raporlanır.
- **RQ1'in ana metriği, cevap-bağlamda@B (`answer_in_context`):** Cevap metninin gold içindeki bir geçişi
  bütçeli bağlama **tamamen** giriyor mu?
  - Uygun sorular: cevap (boşluklar ve sondaki `.`/`!` atılarak) gold içinde birebir geçiyorsa. Bunlar neredeyse
    hepsi factual sorular; interpretation cevapları uzun açıklamalar. Sayılar M0 raporunda.
  - Sağlamlık kontrolü: cevabı gold içinde tek bir kez geçen alt küme ayrıca raporlanır. Böylece "2008" gibi
    tekrar eden bir cevabın tesadüfi bir geçişi isabet sayılmamış olur (Review 2, bulgu 3).
  - Gerekçe (M0 review bulgusu 1): Gold, RAGTurk'ün chunk'ı kadar geniş (p50 ~314 token). Hit, bu bölgenin
    yarısını istediği için tek bir doğru küçük chunk yetmiyor, büyük chunk yetiyor. Sonuç olarak hit, chunk
    boyutları arasında aynı zorlukta bir ölçü değil. Tek chunk tavanları M0 raporunda.
  - RQ2–RQ5'te karşılaştırılan sistemler aynı chunk'ları kullanır, bu yüzden bu bias onları etkilemez ve onlar
    için ana metrik hit olarak kalır.
- **Yardımcı metrikler:** hit_all ve hit_any (bölge bazında ≥%50), span recall@B (sürekli değer). Chunking'in sabit olduğu RQ'larda (RQ2, RQ3, RQ5)
  standart nDCG@10 ve MRR.
- **Her sonuç ayrıca kategoriye göre raporlanır.** Factual sorular (makalenin 1. sorusu) tek chunk'a,
  interpretation soruları (2. soru) 2–3 ardışık chunk'a dayanıyor; yapısal olarak farklılar.

**İstatistik**
- Ikili metriklerde McNemar testi, sürekli metriklerde eşleştirilmiş bootstrap ile %95 güven aralığı.
- Aynı RQ içindeki karşılaştırmalara Holm düzeltmesi uygulanır.

**Karar kuralı (önceden kayıtlı).** Bir teknik ancak şu durumda **önerilir**: test setinde Hit@512'yi ≥2 puan
artırıyor ve Holm düzeltmeli p<0.05. Her iki korpusta da sağlanırsa "genel", tek korpusta sağlanırsa
"alana özgü" olarak raporlanır.
- **RQ1 kuralı (seçenek a, Review 2'den sonra):** RQ1'de karar kuralı, uygun sorulardaki
  **cevap-bağlamda@512** ile uygulanır. Hit@512 yardımcı metrik olarak raporlanır ama **veto hakkı yoktur**.
  - Gerekçe: Hit küçük chunk'ları yapısal olarak cezalandırıyor. İki metrikte birden kazanma şartı, "küçük
    chunk daha iyi" sonucunu hiçbir zaman üretemezdi.
  - Interpretation sorularında yalnızca hit ölçülebildiği için o kategorideki RQ1 sonuçları ayrıca, boyut
    bağımlılığı uyarısıyla verilir ve öneriye temel olmaz.

**Geçerlilik tehditleri (raporda açıkça yer alacak)**
- LLM ile üretilmiş sorular, kaynak metinle kelime örtüşmesi yüksek olduğu için BM25'i kayırabilir. Soru ile
  gold arasındaki leksikal örtüşmeyi ölçüp raporlayacağız. Sonuçları düşük ve yüksek örtüşmeli sorular için ayrı ayrı da vereceğiz.
- D1'in gold'u RAGTurk'ün kendi 1000 karakterlik chunk'larından geliyor. Bu kendi chunker'larını kayırabilir.
  RAGTurk'ün chunker'ını da bir koşul olarak dahil ediyoruz.
- Gold chunk boyutunda olduğu için hit, büyük chunk'ları yapısal olarak kayırıyor (M0 review bulgusu 1).
  Önlem: RQ1'de ana metrik cevap-bağlamda (yukarıda).
- Cevap-bağlamda metriği de hafifçe büyük chunk'lara kayık: tek chunk ile 64 token'da ~%89, 1024 token'da
  ~%100, çünkü küçük chunk'larda cevap chunk sınırında bölünebiliyor. Bu gerçek bir maliyet, metrik hatası değil.
- Cevap-bağlamda metriği yalnızca cevabı gold içinde birebir geçen sorulara uygulanabiliyor. Bu sorular kısa
  ve kolay cevaplara doğru kayık olabilir. Dev seti bu metrik için küçük (M0 raporunda).

## 5. Hesaplama ve LLM'ler (karma)

- **Yerel (RTX 3070 Ti, 8 GB):** Tüm embedding, BM25, reranker işleri. D1 için ~45k chunk × 6 model; her model
  için dakikalar ile yaklaşık bir saat arası sürer.
- **Contextual retrieval:** Chunk başına bir LLM çağrısı demek, bu en pahalı adım. Bu yüzden RQ4'ü **alt korpusta**
  koşuyoruz: D1'den ~1.000 doküman, D2'den ~150 kanun. Karşılaştırma tabanları da aynı alt korpusta yeniden koşulur.
  Bağlam özetini yerel model yazar (Qwen3-4B, vLLM/WSL üzerinde, dokümanlar arası prefix cache ile). M4 başında
  hız ve maliyet ölçülür, sonra devam kararı verilir.
- **Late chunking:** Mevzuattaki uzun kanunlar 8k token'ı aşıyor. Bunlar 8k'lık pencerelerle işlenecek.
- **API (Claude): şimdilik beklemede** (2026-11-25 kararı). Planlanan kullanımlar D2 soru üretimi ve doğrulaması
  ile Faz 2'deki LLM-judge. API'ye ihtiyaç duyan ilk adım M1. O noktada iki seçenekten biri seçilecek: API'yi açmak
  ya da soruları yerel modelle üretmek. Yerel modelin Türkçe soru kalitesi daha zayıf olacağı için elle doğrulama
  yükü artar. API ya da LLM gerektirmeyen işler (M0, M2 ve M3'ün D1 kısmı) bu kararı beklemeden yürür.
- **Faz 2'de cevap üreteci:** yerel Qwen3-4B (veya sığarsa 8B Q4). Değerlendirme ~500 test sorusunda yapılır.

## 6. Kapsam dışı

Sorgu tarafı teknikleri (RAGTurk zaten kapsadı), embedder fine-tuning, GraphRAG, cevaplanamaz sorular, demo,
veri setinin HF'te yayınlanması. Bunlar ileride ayrı adımlar olarak eklenebilir.

## 7. Kilometre taşları (tahmini)

| # | İş | Bitti sayılır, eğer |
|---|---|---|
| M0 | Repo, ortam (uv/WSL), veri indirme, span-gold eşleme | RAGTurk'ün kendi chunker'ı ile gold coverage %100 çıkıyor (sağlama testi) |
| M1 | Mevzuat madde parser'ı, soru üretimi, 300 soruluk elle doğrulama, dev/test dondurma (soru üretimi API kararını bekliyor; parser beklemez) | Hata oranı ölçülmüş ve ≤%10; set donmuş |
| M2 | RQ1–RQ3 retrieval ızgarası | Dev sonuçları ve seçilen konfigürasyonlar yazılı |
| M3 | RQ5 reranker | Aynı |
| M4 | RQ4 contextual retrieval ve late chunking (maliyet kapısından sonra) | Aynı |
| M5 | Test seti üzerinde tek seferlik koşu ve Faz 2 uçtan uca | Karar kuralına göre sonuç tablosu |
| M6 | README/rapor ve blog yazısı, sayıların script ile kontrolü | Tüm sayılar sonuç dosyalarıyla eşleşiyor |

Kabaca bir takvim: M0–M1 1. hafta, M2–M3 2. hafta, M4 3. hafta, M5–M6 4. hafta.

**Durum (2026-12-02):** D2 bekletiliyor (§9 karar 5). M1 ve D2'nin test koşusu (M5b) yapılmadı. M5 ve M6
yalnızca D1 için tamamlandı. "Genel / alana özgü" ayrımı (§4 karar kuralı) bu yüzden şimdilik yapılamıyor; M6
raporu ve blog yazısı yalnızca D1'i anlatır. Blog yazısı M6'dan ayrı bir adım.

## 8. Sonraki proje: avukatlar için hukuk asistanı (future work)

Bu projeden sonra yapılacak. Gerçek kullanıcı ve alan uzmanı olarak bir avukat (Alper'in ablası) yer alacak.

- **Aday kullanımlar:** İçtihat arama (Yargıtay/Danıştay/AYM), maddeye bağlı mevzuat soru-cevap (yürürlük
  takibiyle), avukatın kendi dosyalarında arama (yalnızca yerelde).
- **Bu projeden devralınanlar:** D2 mevzuat madde parser'ı, hukuk metninde hangi embedder / stemmer / reranker'ın
  işe yaradığına dair bulgular, değerlendirme altyapısı ve metrikler.
- **Değişmez kurallar:** Her iddia bir künye ya da madde numarasına bağlanır, kaynak yoksa "bulamadım". Müvekkil
  verisi hiçbir API'ye gitmez.
- **İlk adım:** Avukatla ihtiyaç görüşmesi: çalışma alanı, en çok vakit alan araştırma işi, kullandığı araçlar ve
  eksikleri, 10–20 gerçek soru örneği.

## 9. Kararlar (2026-11-25)

1. Proje adı `tr-rag-index`, klasör `Desktop/tr-rag-index`.
2. D2 ~1200 soru, bunların 300'ü elle doğrulanacak (tahminen ~4 saat).
3. Claude API şimdilik beklemede. Ayrıntı §5'te, M1'deki karar noktasında.
4. Hukuk asistanı bir sonraki proje olarak yapılacak (§8).
5. **2026-12-02: D2 bekletiliyor** (Alper'in kararı). D2 soru üretimi için Claude API maliyeti yüksek bulundu.
   M1 (mevzuat seti) ve M5b (D2 test koşusu) ileride yapılırsa rapora ek bölüm olarak eklenir.
