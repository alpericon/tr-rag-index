# M2 planı: RQ1–RQ3 retrieval ızgarası (D1, yalnızca dev)

**Durum: ONAYLANDI 2026-11-25; TAMAMLANDI 2026-11-26 (T9 review APPROVE, bulgular düzeltildi).** embeddinggemma çıkarıldı, RQ3'te 5 model var.
Tasarım: [docs/design.md](docs/design.md); metrikler dondurulmuş (§4).

## Neden

İlk gerçek deneyler bu aşamada başlıyor. Chunking (RQ1), Türkçe sparse arama (RQ2) ve embedding modeli (RQ3)
karşılaştırmaları D1 dev setinde (558 makale, 1.116 soru) yapılır. Her RQ'da dev'de bir konfigürasyon seçilir;
bu seçimler M3 (reranker) ve M4'ün tabanını oluşturur.

**Test setine dokunulmaz.** İddialar, tasarımdaki karar kuralına göre M5'teki tek seferlik test koşusunda kurulur.
M2'de dev sonuçları "seçim" olarak raporlanır, "bulgu" olarak değil.

## Yazmadan önce kontrol edilen gerçekler (2026-11-25)

- **Modeller (HF):**

  | Model | Revizyon | Lisans | Notlar |
  |---|---|---|---|
  | `BAAI/bge-m3` | `5617a9f6` | MIT | 8k bağlam |
  | `intfloat/multilingual-e5-large` | `3d7cfbda` | MIT | 560M parametre, **512 token sınırı**, `query:`/`passage:` önekleri |
  | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614` | Apache-2.0 | |
  | `newmindai/Mursit-Large-TR-Retrieval` | `eb97c09f` | Apache-2.0 | 404M parametre |
  | `trmteb/turkish-embedding-model` | — | — | TR-MTEB'in modeli, organizasyonun en çok indirilen modeli (84k) |

- **Paketler (PyPI):** `bm25s` 0.3.16, `PyStemmer` 3.1.0 (Snowball Türkçe), `zeyrek` 0.1.3 (Zemberek'in Python
  portu, saf Python, yavaş olabilir), `sentence-transformers` 6.3.0.
- **WSL:** uv 0.13.8, Python 3.12, GPU boşta (8 GB), disk 919 GB boş. sql-rl'in venv'inde torch 2.14+cu130
  çalışıyor. Bu proje için ayrı bir venv kurulacak: `~/venvs/trrag`.
- **Metin biçimi:** Hiçbir dokümanda satır sonu yok (2.790/2.790). Başlıklar satır içinde `== X ==` biçiminde
  (2.773 dokümanda var). Yapıya duyarlı chunker buna göre yazılacak.
- **Ders (wiki, 2026-11-18):** WSL GPU işleri arka plan Bash görevi olarak başlatılınca sessizce hiçbir şey
  yapmadan çıkıyor. Bu yüzden uzun işler Terminal panelinde bir sekmede (`run_in_terminal`), `/mnt/c` altındaki
  self-contained bir scriptle çalıştırılır.
- **İstatistik:** sql-rl'deki `mcnemar_exact` (`src/tinysql/stats.py`) bu projeye taşınır. Testleriyle
  birlikte, aynı yazarın kodu.

## Sabit kararlar (önceden kayıtlı)

- **Retrieval kapsamı:** Her zaman 2.790 makalelik korpusun tamamı. Her sorgu için top-100 chunk alınır; bu,
  en küçük chunk boyutunda (128 token) bile en büyük ikincil bütçeyi (2048 token) doldurmaya yetiyor.
- **Türkçe küçük harf (`tr_lower`):** Önce `I→ı` ve `İ→i`, sonra `.lower()`. Python'un kendi `.lower()`'ı
  Türkçede yanlış sonuç veriyor (`İ` → `i̇`). BM25 tokenizasyonu: `tr_lower` uygulanıp `\w+` ile bölünür.
- **Sıralama metrikleri (RQ2/RQ3, chunking sabit):**
  - nDCG@10: kazanç = chunk'ın kapsadığı gold karakter / toplam gold karakter; ideal sıralama aynı chunking
    içinden hesaplanır.
  - MRR: gold ile örtüşen ilk chunk'ın sırası.
- **Seçim kuralları (dev):**
  - **RQ1:** Uygun sorulardaki (dev 332) cevap-bağlamda@512 ortalaması en yüksek chunking seçilir; ortalama
    BM25 ve bge-m3 üzerinden alınır. Eşitlikte Hit@512'ye bakılır.
  - **RQ2:** Sparse varyantlar arasından Hit@512'yi (tüm dev, 1.116 soru) en yüksek olan seçilir.
  - **RQ3:** Embedder'lar arasından Hit@512'yi en yüksek olan seçilir.
  - **M2 sonu:** En iyi sparse ile en iyi dense RRF ile birleştirilir (k=60). Bu ya da tek başına en iyisi,
    M3'ün tabanı olur.
- Her karşılaştırmada referansa göre McNemar (exact) ve Holm düzeltmesi **betimsel** olarak raporlanır.
  Dev'deki p-değerleri karar kuralı değil, yalnızca bilgi amaçlı.

## Görevler

### T1: WSL ortamı
- `scripts/setup_wsl.sh` (sql-rl'deki gibi): `~/venvs/trrag`, `uv pip install -e .[gpu] pytest`, sürüm raporu ve
  `requirements-gpu.lock.txt`.
- `pyproject.toml`'a `[project.optional-dependencies] gpu = ["torch", "sentence-transformers>=6", "bm25s", "PyStemmer", "zeyrek", "numpy", "scipy"]` eklenir.
  - Windows'taki `.venv` yalnızca CPU testleri içindir. Dense kod `sentence_transformers`'ı lazy import eder.
  - `bm25s`, `PyStemmer` ve `zeyrek` ayrıca `dev` grubuna da eklenir, testler Windows'ta da koşsun diye.
- **Doğrulama:** WSL'de `pytest` geçiyor; `torch.cuda.is_available()` True.

### T2: Türkçe metin yardımcıları (`src/trrag/text.py`)
- `tr_lower`.
- `bm25_tokens(text, analyzer)`; analyzer `raw`, `stem` (PyStemmer turkish) ya da `lemma` (zeyrek; her
  kelime biçimi için bir kez analiz, cache'li).
- **Testler:**
  1. `tr_lower("İSTANBUL ILIK")` → `"istanbul ılık"`;
  2. noktalama ayrılıyor;
  3. stem: "kitaplarımızdan" ile "kitap" aynı köke iniyor (Snowball'un çıktısı neyse testte o sabitlenir);
  4. lemma cache: aynı kelime biçimi analizöre bir kez gidiyor (sahte analizörle).
- **Zeyrek hız kapısı:** 1.000 chunk üzerinde ölçülür. Benzersiz kelime biçimleri cache'lenince tüm korpus
  için tahmini süre 3 saati aşıyorsa, lemma varyantı RQ2'den çıkarılır ve bu not edilir.

### T3: Chunker'lar (`src/trrag/chunking.py`)
Bütün chunker'lar `Span` listesi döndürür ve yalnızca karakter offset'leriyle çalışır.

| Ad | Tanım |
|---|---|
| `ragturk` | RAGTurk'ün kendi chunk'ları (1000 karakter, 200 overlap, header-aware); M0 yükleyicisinden |
| `fixed-{128,256,512,1024}` | Qwen3 token'ı cinsinden ardışık pencereler, overlap yok |
| `fixed-256-o64` | 256 token, 64 token overlap (overlap'in etkisi için) |
| `struct-{256,512}` | Önce `== X ==` başlıklarında bölünür, başlık bir sonraki bölümün başına eklenir; sonra bölüm içinde cümleler N token'a kadar paketlenir. Tek başına N'yi aşan cümle, fixed pencerelerle bölünür. |

- Cümle sınırı: `[.!?]` sonrası boşluk ve büyük harf/rakam (Türkçe harfler dahil).
- **Testler:**
  1. pencereler dokümanı boşluksuz ve örtüşmesiz kaplıyor (overlap'sizde);
  2. overlap'te ardışık pencereler tam 64 token örtüşüyor;
  3. `struct` hiçbir chunk'ta başlık ortasından bölmüyor;
  4. `struct` chunk'ları N token'ı aşmıyor (N'yi aşan tek cümle hariç);
  5. her chunker'ın çıktısı sıralı, boş span yok, dokümanın dışına taşmıyor;
  6. gerçek korpusta (veri varsa): her chunker'ın chunk'larının birleşimi, `ragturk` dışında, dokümanın tüm
     boşluk-dışı karakterlerini kapsıyor.

### T4: Retriever'lar
- `src/trrag/retrieval/bm25.py`: `bm25s` sarmalayıcısı, analyzer parametreli, `search(queries, k) -> list[list[int]]`.
- `src/trrag/retrieval/dense.py`:
  - sentence-transformers ile encode; her modelin önek/prompt'ları (e5: `query:`/`passage:`; Qwen3:
    modelin tanımlı prompt'ları) bir tabloda tutulur.
  - Embedding'ler fp16 olarak `data/cache/emb/{model}/{chunking}.npy`'ye yazılır (git'e girmez). Anahtar:
    chunk span'larının sha256'sı.
  - Arama: torch matmul ile brute force cosine. 60k × 1024 fp16 ≈ 120 MB, FAISS gerekmiyor.
  - Max uzunluk: modelin kendi sınırı; aşan chunk'lar kesilir ve **kesilen chunk sayısı raporlanır** (e5'te
    1024 token'lık chunk'lar için önemli).
- `src/trrag/retrieval/fusion.py`: RRF.
- **Testler:**
  1. BM25 küçük bir korpusta beklenen dokümanı ilk sıraya koyuyor;
  2. stem analyzer çekimli sorguyu eşleştiriyor, raw eşleştirmiyor;
  3. dense sahte encoder ile doğru sıralıyor;
  4. cache anahtarı span değişince değişiyor;
  5. RRF bilinen bir örnekte elle hesaplanan sırayı veriyor.

### T5: Değerlendirme koşucusu ve istatistik
- `src/trrag/eval/stats.py`: `mcnemar_exact` (sql-rl'den, testleriyle), `holm`, `paired_bootstrap_ci`.
- `src/trrag/eval/ranking.py`: `ndcg_at_k` ve `mrr`, §"Sabit kararlar"daki tanımlarla.
- `src/trrag/eval/run.py`: (sorular, chunk span'ları, sıralamalar) alır ve soru başına JSONL yazar: qid,
  category, hit, answer_in_context (uygunsa), span_recall, ndcg10, mrr, tokens_used. Ayrıca özet çıkarır.
- **Testler:**
  1. `mcnemar_exact` bilinen değerler (sql-rl'deki testler);
  2. Holm bilinen bir örnek;
  3. nDCG: mükemmel sıralama 1.0, ters sıralama <1.0;
  4. koşucu, uygun olmayan sorularda answer_in_context alanını boş bırakıyor.

### T6: RQ1 koşusu
- `scripts/run_m2.py --rq 1`: 8 chunking × {BM25-raw, bge-m3} = 16 koşu, dev'de. Ayrıca iki taban:
  - doküman içi rastgele: gold dokümanın chunk'ları rastgele sıralanır (Review 1 bulgu 4);
  - korpus rastgele.
- Çıktı: `results/m2/rq1/{chunking}__{retriever}.jsonl` ve `results/m2_rq1_dev.md`. Rapor, iki metriği
  kategoriye göre ve tek geçişli alt kümeyle birlikte veriyor.
- **Seçim:** §"Sabit kararlar"daki kural. Seçilen chunking T7 ve T8'de sabit kalır.

### T7: RQ2 koşusu
- Seçilen chunking üzerinde BM25 `raw`, `stem` ve `lemma` (hız kapısını geçerse) koşulur; ayrıca her biri
  bge-m3 ile hybrid.
- **Geçerlilik tehdidi ölçümü (tasarım §4):** Soru ile gold arasındaki leksikal örtüşme (tr_lower token
  Jaccard) hesaplanır. Sonuçlar düşük ve yüksek örtüşmeli yarılar için ayrı ayrı da verilir.

### T8: RQ3 koşusu ve M2 özeti
- Seçilen chunking üzerinde 5 embedder koşulur. Her model için encode
  süresi ve kesilen chunk sayısı raporlanır.
- En iyi sparse ile en iyi dense birleştirilir (RRF).
- `results/m2_dev_report.md`: üç RQ'nun dev tabloları, seçimler ve M3 tabanı.

### T9: Review
- `ren-reviewer` tüm M2 için çalıştırılır. Özellikle bakılacaklar: chunker'ların doğruluğu, önek/prompt
  kullanımı, cache anahtarları ve test setine sızıntı olmaması. Çözülmemiş CRITICAL/HIGH bulgu varsa M3'e
  geçilmez.

## Kurallar

- Test-first, `(red)`/`(green)` commit'leri, `m2` dalında. **Commit yalnızca pytest'in kendi çıkış kodu 0
  ise atılır** (M0'daki süreç notu).
- GPU koşuları WSL'de, Terminal panelindeki bir sekmede yapılır.
- Test seti soruları hiçbir script'e verilmez. `run_m2.py`, split dosyasından yalnızca `dev`'i okur ve test
  qid'i görürse hata verir.

## Kapsam dışı

Reranker (M3), contextual retrieval ve late chunking (M4), D2/mevzuat (M1), test koşusu (M5).

## Tahmini süre

- Kod (T1–T5): ~1 gün.
- Koşular (T6–T8): toplam GPU süresi tahminen 2–4 saat; en büyük kalem 8 chunking × bge-m3 encode.
- Review: yarım gün.

## Plandan sapmalar

- **Ana bütçe 1024'ten 512'ye indirildi (2026-11-26, Alper onayladı, seçenek A).** T6 smoke testinde doküman içi
  rastgele taban çok yüksek çıktı. Tüm dev setinde ölçüldü: soruların %49.8'inde doküman 1024 token'a tamamen
  sığıyor; rastgele taban Hit@1024 %80–85, B=512'de ise %53–61 (fixed-1024'te %71; tüm dev setinde, M2 sonuçlarından). Gerekçe ve şeffaflık notu tasarım §4'te. Seçim
  kuralları buna göre güncellendi; 1024 ve 2048 ikincil metrik olarak kaydediliyor.

- **Birleşik `results/m2_dev_report.md` üretilmedi.** Yerine RQ başına üç rapor yazıldı ve özet aşağıdaki "Sonuç"
  bölümünde. answer@512 kategoriye göre ayrı sütun olarak raporlanmadı, çünkü uygun soruların hemen hepsi factual.
- **M3 tabanı seçim kuralı önceden kayıtlı değildi.** Plan "bu ya da tek başına en iyisi" diyordu ama metrik
  belirtmemişti. Uygulamada hit@512 kullanıldı (eşitlikte sırası: sparse, dense, hybrid). answer@512'ye
  bakılsaydı hybrid seçilirdi. Bu karar M3 planında açıkça yeniden ele alınmalı.
- **Rastgele tabanlar yeniden koşuldu (M2 review, MEDIUM).** Soru sırası Windows ve WSL'de farklıydı ve tabanlar tek
  bir RNG'yi bu sırayla tüketiyordu. Artık her soru kendi tohumunu kullanıyor ve iki platformda çıktı byte düzeyinde
  aynı. BM25, dense sonuçları ve seçimler değişmedi.
- **RQ1 notu:** struct-512 + bge-m3 hit@512'de %88.1 ile struct-256 üzerindeki bütün konfigürasyonları geçiyor.
  Önceden kayıtlı kural answer@512'ye baktığı için seçim struct-256 oldu.

## Sonuç (dev, 2026-11-26)

Aşağıdakiler dev gözlemleridir, bulgu değil.
Raporlar: [RQ1](results/m2_rq1_dev.md), [RQ2](results/m2_rq2_dev.md), [RQ3](results/m2_rq3_dev.md). Seçimler:
`results/m2/selection.json`. Bunlar dev'deki seçimlerdir; iddialar M5'te test setinde kurulacak.

- **RQ1, chunking (ana metrik answer@512, 332 uygun soru):** Kural `struct-256`'yı seçti. Ancak fark çok küçük:
  iki retriever ortalamasında struct-256 %91.7, RAGTurk'ün kendi chunk'ları %91.6; eşleştirilmiş testte fark
  anlamlı değil.
  - Dev'de büyük sabit pencereler cevap metriğinde belirgin biçimde geride kaldı. fixed-1024'te bge-m3 ile 3 kazanç, 64 kayıp var.
    Sebep: 512 token'lık bütçeye chunk'ın yalnızca ilk yarısı sığıyor.
  - Hit metriği beklendiği gibi büyük chunk'lara yatkın (Review 1, bulgu 1 doğrulandı).
  - Aynı boyutta yapıya duyarlı bölme sabit pencereden daha iyi: bge-m3 ile struct-256 %93.4, fixed-256 %86.8.
  - Overlap sabit pencereye yardım ediyor: fixed-256 %86.8, overlap'li sürüm %90.4.
- **RQ2, sparse (struct-256, ana metrik hit@512):**
  - Kök bulma (%70.1) ve lemma (%70.3), ham BM25'e (%67.0) göre +3 puan; ikisi de Holm p=0.004. Kural lemma'yı
    seçti; kök ile arasında fark yok denecek kadar az (0.3 puan).
  - Kelime örtüşmesi tehdidi dev'de gözlendi: BM25 yüksek örtüşmeli yarıda %80, düşük yarıda %54. Ama kök ve lemma iki
    yarıda da kazandırıyor.
- **RQ3, embedding (struct-256, ana metrik hit@512):**
  - multilingual-e5-large %84.7 ve bge-m3 %83.6; aralarındaki fark anlamlı değil (48 kazanç, 36 kayıp).
  - Qwen3-Embedding-0.6B %79.1.
  - **Dev'de Türkçeye özel modeller daha zayıf çıktı:** Mursit %73.4, trmteb %64.7; ikisi de bge-m3'e göre p<0.0001.
  - Kesilen chunk yok: struct-256 chunk'ları bütün modellerin sınırına sığıyor.
- **M2 sonu, hybrid:** BM25'i dense ile birleştirmek dev'de **hit@512'yi düşürdü**: lemma+e5 %81.8, e5 tek başına
  %84.7 (47 kazanç, 79 kayıp, p=0.006). RQ2'deki bütün hybrid'ler de bge-m3'ün tek başına aldığı %83.6'nın
  altında. answer@512'de ise hybrid nominal olarak daha yüksek (%93.7'ye karşı %91.9; 11 kazanç, 5 kayıp,
  p=0.21, anlamlı değil). **M3 tabanı: e5 tek başına** (seçim metriği için aşağıdaki sapma notuna bakın).
- **Süreç notları:**
  - Ana bütçe 512'ye indi (yukarıda "Plandan sapmalar").
  - T1–T5 review'ı (APPROVE, 4 MEDIUM) GPU koşularından önce düzeltildi; Mursit'in bağlam sınırının 8192 değil
    2048 olduğu da bu review sayesinde yakalandı.
  - Sonuç dosyası adlandırma hatası düzeltildi (Qwen dosyaları, sonuçlar değişmedi).
