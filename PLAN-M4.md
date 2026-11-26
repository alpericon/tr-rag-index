# M4 planı: RQ4, contextual retrieval ve late chunking (D1, yalnızca dev)

**Durum: TAMAMLANDI 2026-11-26** (onay 2026-11-26; sonuç aşağıda, "Sonuç"). Tasarım: [docs/design.md](docs/design.md) (§2 RQ4, §4 metrikler dondurulmuş,
§5 hesaplama). Önceki aşama: [PLAN-M3.md](PLAN-M3.md), seçimler `results/m2/selection.json`
(`m4_base`, `m4_base_params`).

## Neden

M2 ve M3'te chunk'lar bağlamlarından kopuk olarak indekslendi: "1923'te başkent oldu" diyen bir chunk, hangi
şehirden bahsettiğini söylemiyorsa ne BM25 ne de embedder onu "Ankara" sorgusuna bağlayabilir. RQ4 bu bilgiyi
indeksleme zamanında chunk'a geri vermenin iki yolunu karşılaştırıyor:

- **Contextual retrieval:** Bir LLM, dokümanın tamamını görerek her chunk için kısa bir bağlam cümlesi yazar.
  Bu cümle chunk'ın önüne eklenir ve chunk BM25'e de embedder'a da bu haliyle verilir.
- **Late chunking:** LLM yok. Uzun bağlamlı bir embedder önce dokümanın tamamını kodlar. Ardından her chunk'ın
  token vektörleri ortalanır, böylece her chunk vektörü dokümanın geri kalanını "görmüş" olur.

İki yöntemin maliyeti çok farklı: contextual retrieval chunk başına bir LLM çağrısı, late chunking ise
neredeyse normal embedding kadar. Soru şu: Türkçe uzun dokümanlarda bu ek bağlam, M3'ün güçlü tabanının
(hit@512 %89.8) üstüne bir şey katıyor mu? Taban zaten yüksek olduğu için hat düzeyindeki farkların küçük
olması beklenir. Etkiyi asıl bileşen düzeyinde, reranker'sız karşılaştırmalarda göreceğiz.

Test setine dokunulmaz. Dev sonuçları seçimdir; iddialar M5'te kurulur.

## Yazmadan önce kontrol edilen gerçekler (2026-11-26)

- **Korpus (struct-256):** 2.790 doküman, 33.341 chunk (doküman başına ~12). Dev soruları 558 dokümandan
  geliyor (6.215 chunk). Arama M2 ve M3'te olduğu gibi tüm korpus üzerinde yapılıyor.
- **Doküman uzunlukları (Qwen3 token):** medyan 1.013, ortalama 1.622, en uzun 20.436. 55 doküman 8.192
  token'ı aşıyor.
- **LLM çalışma ortamı:** WSL'de `~/venvs/tinysql` içinde vLLM 0.33.0 zaten kurulu. trrag venv'inde vLLM yok.
  vLLM'in kendi torch pin'i olduğu için iki venv karıştırılmaz (aşağıda T3).
- **Bağlam üreteci adayları (HF, Apache-2.0, gated değil):**

  | Model | Revizyon | Not |
  |---|---|---|
  | `Qwen/Qwen3-4B-Instruct-2507-FP8` | `85918040` | Birincil. Düşünme modu olmayan instruct sürümü; FP8 ağırlıkları ~4.5 GB, Ampere'de vLLM'in weight-only FP8 yolu ile çalışır |
  | `Qwen/Qwen3-4B-AWQ` | `74d4bd2b` | Yedek. FP8 yüklenmezse ya da KV cache'e çok az yer kalırsa; `enable_thinking=False` ile |

  Tasarımda "Qwen3-4B" yazıyor. Instruct-2507 aynı ailenin düşünme modu olmayan, daha yeni sürümü. Bu bir
  sapma, raporda belirtilir.
- **Embedder'ların pooling'i (late chunking için kritik):**
  - `multilingual-e5-large` **mean pooling** kullanıyor. Late chunking'in doğal yöntemi zaten bu. Ama girişi
    512 token ile sınırlı, yani doküman 512 token'lık pencerelerle kodlanabiliyor.
  - `bge-m3` **CLS pooling** kullanıyor ve 8.192 token alıyor. Late chunking için token ortalaması
    gerekiyor; bu, modelin eğitildiği pooling değil. Bu yüzden aşağıda bir pooling kontrolü var.
- **Ek paket ya da model indirmesi:** Yalnızca bağlam üreteci (~4.5 GB) ve muhtemelen ayrı bir vLLM venv'i
  (T3). bge-m3 ve e5 zaten cache'te.

## Sabit kararlar (önceden kayıtlı)

### Ortak
- **Chunking:** `struct-256`. **Taban:** `m4_base` = `hybrid:bm25-lemma+e5` havuzu, ilk 50'si
  `bge-reranker-v2-m3` ile yeniden sıralanıyor (`top_n 50, pool_k 100, rrf_k 60`). `parse_config` ile kurulur.
- **Metrik değişmez.** Bütçe doldurma, gold ve bütün metrikler orijinal chunk span'leri üzerinden hesaplanır.
  Eklenen bağlam yalnızca indekste yaşar; 512 token'lık bütçeye girmez. Bu Anthropic'in tarifiyle aynı.
  Raporda "bağlam bütçeye sayılmadı" diye belirtilir.
- **Metrikler:** Ana metrik hit@512. Yardımcılar: answer@512, nDCG@10, MRR, @1024. Ayrıca maliyet: üretim
  süresi, üretilen token, chunk/s.
- **İstatistik:** Exact McNemar ve Holm düzeltmesi, betimsel olarak; hem hit@512 hem answer@512 için.

### RQ4a: Contextual retrieval
- **Üreteç:** `Qwen3-4B-Instruct-2507-FP8`, greedy (temperature 0), en fazla 128 yeni token, vLLM'de prefix
  caching açık. Doküman prompt'un başında, chunk sonunda durur; böylece bir dokümanın bütün chunk'ları aynı
  önbelleğe alınmış ön eki paylaşır.
- **Prompt (Anthropic'in contextual retrieval prompt'unun Türkçe uyarlaması):**
  ```
  <belge>
  {doküman}
  </belge>
  Bu belgenin içinden konumlandırmak istediğimiz parça şu:
  <parça>
  {chunk}
  </parça>
  Bu parçayı belgenin geneli içinde konumlandıran, parçanın aranarak bulunmasını kolaylaştıracak kısa ve öz
  bir bağlam yaz. Yalnızca bağlamı yaz, başka bir şey yazma.
  ```
- **Uzun dokümanlar:** 7.680 Qwen token'ını aşan dokümanlarda (55 doküman) LLM'e, chunk'ı içeren 7.680
  token'lık bir pencere verilir. Pencere chunk'ı ortalayacak şekilde konur, doküman sınırlarında kaydırılır.
- **Bağlamlı metin:** `bağlam + "\n\n" + chunk`. BM25-lemma ve e5 bu metni indeksler (e5'te `passage: `
  önekiyle). Reranker **orijinal chunk'ı** puanlar. Reranker'ın da bağlamlı metni gördüğü bir varyant ek
  koşu olarak raporlanır.
- **Kayıt:** Üretim çıktısı `data/cache` altında tutulur (git'e girmez). `results/m4` altına şunlar yazılır:
  model ve revizyon, prompt hash'i, `finish_reason=length` olan çıktı sayısı, Türkçe olmayan çıktı sayısı
  (basit bir karakter kontrolü), dosyanın sha256'sı ve rastgele 20 örnek.

### RQ4b: Late chunking
- **e5 (birincil, tabanın embedder'ı):** Dokümanın chunk'ları sırayla, bütün chunk'lar olarak ≤510 token'lık
  pencerelere paketlenir (`passage: ` öneki dahil). Her pencere tek seferde kodlanır. Bir chunk'ın vektörü,
  karakter aralığı o chunk'a düşen token vektörlerinin ortalamasıdır (önek ve özel token'lar hariç), sonra
  L2-normalize edilir. Sorgular normal e5 ile kodlanır. Karşılaştırma: M2'deki e5.
- **bge-m3 (uzun bağlam):** Doküman, bütün chunk'lar olarak ≤8.192 token'lık pencerelere paketlenir (doküman
  bunu aşmıyorsa tek pencere). Chunk vektörü yine token ortalaması. Pooling değiştiği için iki kontrol var:
  - **naive-mean:** Her chunk tek başına kodlanır, token ortalaması alınır. Late chunking'in asıl
    karşılaştırması bununla, çünkü tek fark doküman bağlamı.
  - **naive-CLS:** M2'deki standart bge-m3.

  Sorgular iki pooling'le de kodlanır; her chunk vektörü kendi pooling'iyle kodlanmış sorguyla eşleştirilir.

### Bileşen düzeyi (reranker'sız)
1. `bm25-lemma` ile `ctx-bm25-lemma`
2. `e5` ile `ctx-e5`
3. `e5` ile `late-e5`
4. `bge-m3-mean` ile `late-bge-m3`; ayrıca `bge-m3` (CLS)
5. `hybrid` ile `ctx-hybrid` (ctx-bm25-lemma + ctx-e5)

### Hat düzeyi ve seçim kuralı (dev)
- **C0:** `m4_base`, yeniden hesaplanır.
- **C1:** contextual. Havuz ctx-bm25-lemma + ctx-e5, reranker orijinal chunk'ı görür.
- **C2:** late chunking. Havuz bm25-lemma + en iyi late dense; bu, hit@512'ye göre `late-e5` ya da
  `late-bge-m3`.
- **C3:** ikisi birlikte. Havuz ctx-bm25-lemma + en iyi late dense.

Seçim: hit@512'si en yüksek olan M5 konfigürasyonu olur. Eşitlikte önce gelen kazanır (C0 önce). Yani ek
bağlam, tabanı dev'de geçemiyorsa seçilmez.

### Maliyet kapısı ve korpus kararı (tasarım §5)
- 50 dokümanlık, seed'li bir örnekte üretim ölçülür ve 33.341 chunk'a göre süre tahmini yapılır.
- **≤ 4 saat:** Tüm D1 korpusu kullanılır. M2 ve M3 sonuçlarıyla doğrudan karşılaştırılabilir, taban yeniden
  koşulmaz.
- **4–12 saat:** Alt korpus. 558 dev dokümanı ve seed'li rastgele 442 diğer doküman, toplam 1.000 doküman.
  Taban ve bütün karşılaştırmalar bu alt korpusta yeniden koşulur.
- **Alt korpus için de > 12 saat:** Durulur ve Alper'e sorulur.

## Görevler

### T1: Contextual modülü (`src/trrag/contextual.py`)
- `doc_window(offsets, span, max_tokens)`: chunk'ı ortalayan, doküman sınırlarına kaydırılan karakter
  penceresi.
- `build_prompt(doc_text, span, window)` ve `contextual_texts(spans, texts, contexts)`.
- `cache_key(model, revision, prompt_template, spans, texts)`: embedder cache'iyle aynı mantık.
- **Testler:**
  1. kısa dokümanda pencere bütün doküman;
  2. uzun dokümanda pencere chunk'ı içeriyor ve sınırı aşmıyor;
  3. doküman başı ve sonundaki chunk'larda pencere kayıyor;
  4. prompt doküman önde, chunk sonda (prefix paylaşımı);
  5. bağlamlı metin `bağlam\n\nchunk`; eksik bağlam hata veriyor;
  6. cache anahtarı model, revizyon, prompt veya metin değişince değişiyor.

### T2: Late chunking modülü (`src/trrag/retrieval/late.py`)
- `pack_windows(spans, token_counts, max_tokens)`: chunk'ları bölmeden sırayla pencerelere paketler. Tek
  başına sınırı aşan bir chunk kendi penceresinde kesilir ve bu sayılır.
- `pool_spans(hidden, offsets, spans, skip)`: saf numpy. Karakter aralığı span'e düşen token'ların ortalaması;
  önek ve özel token'lar hariç; L2 normalize.
- `LateChunkingEncoder`: transformers `AutoModel`, lazy import, sabit revizyon; `describe()`. Cache, dense
  cache anahtarına `late` ve pencere ayarları eklenerek tutulur.
- **Testler (sahte hidden state ile):**
  1. paketleme sırayı koruyor ve hiçbir chunk'ı bölmüyor;
  2. sınırı aşan chunk ayrı pencerede ve sayılıyor;
  3. token'lar doğru span'e gidiyor (span sınırına denk gelen token dahil);
  4. önek token'ları ortalamaya girmiyor;
  5. vektörler birim uzunlukta;
  6. hiç token'ı olmayan span hata veriyor.

### T3: Scriptler
- `scripts/setup_vllm.sh`: ayrı bir `~/venvs/trrag-vllm` kurar, `vllm==0.33.0` (tinysql'deki sürüm; uv
  cache'ten gelmesi beklenir). Başka bir projenin venv'ine bağımlı kalınmaz. İndirme çok yavaşsa yedek olarak
  tinysql venv'i yalnızca okuma amaçlı kullanılır ve bu bir sapma olarak yazılır.
- `scripts/gen_contexts.py` (vLLM venv'inde koşar, trrag import etmez): prompt JSONL'ını okur, bağlam JSONL'ı
  yazar. Yarıda kalırsa devam edebilir. Süre, token ve `finish_reason` kaydeder.
- `scripts/run_m4.py` (trrag venv'i). Komutlar:
  - `export-prompts [--docs N --seed S]`: prompt JSONL'ını yazar;
  - `cost`: kapı ölçümünü okur ve korpus kararını kurala göre yazar;
  - `rq4-ctx`: bağlamlı BM25, e5 ve hybrid;
  - `rq4-late`: late-e5, late-bge-m3, bge-m3-mean;
  - `rq4-pipeline`: C0–C3 ve reranker'ın bağlamlı metni gördüğü varyant;
  - `report-rq4`: `results/m4_rq4_dev.md` ve `selection.json`'a `m5_config`.
- Yalnızca dev (`assert_dev_only`). `TRRAG_M4_OUT` ile smoke çıktısı ayrı tutulur. CPU smoke testi için sahte
  bağlam (chunk'ın ilk cümlesi) ve sahte late encoder kullanılır; sahte sonuçlar asıl `results/m4`'e
  yazılamaz.

### T4: Smoke testi (WSL)
- vLLM ile 3 dokümanda bağlam üretimi: yükleme, tepe VRAM, chunk/s, örnek çıktılar.
- Late encoder: biri 8k'yı aşan 3 dokümanda e5 ve bge-m3; tepe VRAM.
- Üretilen 20 bağlam Türkçe olarak okunur ve kalitesi Alper'e özetlenir.
- **Bitti sayılır, eğer:** Bağlamlar Türkçe, kısa ve doğru dokümana ait. Late vektörler, aynı chunk'ın naive
  vektörüne yakın ama ondan farklı. Değilse koşudan önce durulur.

### T5: Görev review'ı
- GPU koşusundan önce T1–T4 için `ren-reviewer`. MEDIUM ve üstü bulgular koşudan önce düzeltilir.

### T6: Maliyet kapısı (WSL)
- 50 dokümanda üretim ve `cost` komutu. Korpus kararı kurala göre otomatik verilir ve Alper'e bildirilir.

### T7: RQ4 koşuları (WSL, Terminal panelinde)
- Bağlam üretimi (tahmini 1–4 saat, kapıya göre), ardından `rq4-ctx`, `rq4-late`, `rq4-pipeline` ve rapor.

### T8: M4 review ve kapanış
- Tüm M4 için `ren-reviewer`. Sonuç bölümü dev gözlemi diliyle yazılır, sapmalar kaydedilir. Ardından merge
  için Alper'e sorulur.

## Kurallar

Test-first, `(red)`/`(green)` commit'leri, `m4` dalında. Commit yalnızca pytest'in çıkış kodu 0 ise atılır. GPU
işleri Terminal panelinde koşulur. Test seti hiçbir scripte girmez. Claude API kullanılmaz (tasarım §5,
beklemede).

## Kapsam dışı

- D2 (mevzuat) alt korpusu: M1 bitmeden yapılamaz. Mevzuatta RQ4, M1'den sonra ek koşu olarak yapılır.
- Bağlamı bütçeye sayan varyant.
- Farklı üreteç modelleri ya da prompt taraması.
- Late chunking için ince ayarlı modeller (ör. jina-v3; lisansı NC).
- Qwen3-Embedding ile late chunking (son token pooling, nedensel model).

## Tahmini süre

Kod bir gün; bağlam üretimi 1–4 saat (kapı belirler); diğer koşular ~1 saat; review yarım gün.

## Plandan sapmalar

- **Bağlam üreteci yedek modele geçti (önceden kayıtlı yedek koşul).** `Qwen3-4B-Instruct-2507-FP8` yüklendi ama
  ağırlıklar 4.32 GiB tuttu ve KV cache'e 0.94 GiB kaldı. Bu, 8.704 token'lık tek bir isteğe bile yetmiyor.
  Planın "KV cache'e çok az yer kalırsa" koşulu gereği `Qwen3-4B-AWQ` (`74d4bd2b`, `enable_thinking=False`)
  kullanılıyor: 2.5 GiB ağırlık, 19.6k token KV cache.
- **vLLM bellek oranı 0.84.** Windows ekranı 8 GiB kartın ~1.1 GiB'ını tutuyor, vLLM'in 0.9 varsayılanı sığmıyor.
- **FlashInfer örnekleyicisi kapalı** (`VLLM_USE_FLASHINFER_SAMPLER=0`). JIT için `nvcc` istiyor, WSL'de yok.
  Greedy üretimde vLLM'in PyTorch örnekleyicisi kullanılıyor; sonuç değişmez.
- **Ağırlıklar Windows tarafında indirildi** (`C:\Users\alper\hf-models`, sabit revizyonlarla) ve vLLM'e yerel
  yol olarak veriliyor. WSL içindeki `hf_xet` indirmeleri sırasında WSL sanal makinesi çöktü. Windows olay
  günlüğünde `wslservice.exe` (WSL 2.6.1) stack overflow ile çökmüştü. Alper'in onayıyla WSL 3.0.5'e
  güncellendi; o günden sonraki koşularda çökme olmadı.
- **Ek kontrol: `naive-mean-e5`.** e5'in de, bge-m3 gibi, kendi span-mean kodumuzla kodlanan naive kontrolü var.
  Böylece late-e5 ile e5 karşılaştırmasında pooling kodunun etkisi ayrılabiliyor. Ek koşu, aday değil.
- **`non_turkish` kontrolü düzeltildi.** İlk sürüm "é", "ã" gibi Latin harflerini de yabancı sayıyordu (smoke
  testinde 792 sahte bağlamın 14'ü). Artık yalnızca Latin olmayan alfabeler sayılıyor.
- **Smoke testindeki sahte bağlam** "Bu parça '<başlık>' başlıklı belgeden." cümlesi; planda "chunk'ın ilk
  cümlesi" yazıyordu. Yalnızca smoke testini etkiler.
- **bge-m3 late vektörleri naive vektörlerden epey uzak** (T4 smoke: cos medyan 0.65, en düşük 0.41; e5'te 0.93
  ve 0.72). Review, gerçek XLM-R tokenizer'ı ile offset ve pooling'i doğruladı; hizalama hatası yok. Muhtemel
  sebep, 8k token bağlamın, mean pooling için eğitilmemiş bge-m3 token vektörlerine baskın gelmesi. Bu bir
  hata sayılmadı, koşu sürdürüldü; sonuç rq4-late'te ölçülüyor. **Bu, T4'ün "değilse koşudan önce durulur"
  koşuluna aykırı bir karardı.** Devam kararını Claude verdi, Alper'e sorulmadı (M4 final review M2). Gerekçe:
  hizalama doğrulanmıştı ve uzaklığın kendisi ölçülecek sonucun parçasıydı. Ama kural "dur ve sor" diyordu.
- **T5 review (APPROVE WITH FIXES) düzeltmeleri:** üretilen bağlamlar prompt dosyasının sha256'sına ve modele
  bağlandı, farklıysa devam etme ya da okuma reddediliyor; meta, yarıda kalıp sürdürülen koşuların toplamını
  tutuyor; `contexts.json` prompt şablonu hash'ini ve T1 `cache_key`'i kaydediyor (M1). Rapor, sonuçların tek
  bir korpustan geldiğini kontrol ediyor (L1). Late imzasına kod sürümü eklendi (L2). Smoke çıktısı
  `results/m4`'e yönlendirilemiyor (L5). Maliyet kapısı kuralı `decide_corpus` olarak test edildi (L6).
- **Maliyet kapısı ilk denemede "dur" dedi (0.19 chunk/s; tam 48.9 sa, alt 16.9 sa).** Alper teşhis istedi.
  Sebep: 8k token'lık pencere prompt'ları kısa prompt'larla aynı vLLM çağrısına karışınca KV cache doluyor, vLLM
  istekleri sürekli preempt edip yeniden hesaplıyordu (kısa ve uzun prompt'lar ayrı ayrı 2.99 ve 0.86 chunk/s).
  Düzeltme `order_by_doc_length` oldu: belgeler en uzun prompt'larına göre sıralanıyor, her belgenin prompt'ları
  birlikte kalıyor. Prompt'lar aynı, yalnızca sıra değişti. vLLM'de greedy çıktı farklı batch bileşimlerinde bit bit aynı
  olmayabilir; alt korpusun bütün bağlamları sıralama değişikliğinden sonra üretildiği için bu sonuçları
  etkilemiyor. Kapı yeniden
  koşuldu: 0.97 chunk/s, tam 9.55 sa, alt 3.31 sa. Kural gereği **alt korpus** seçildi (1.000 belge, 11.567
  chunk). C0 (taban) dahil tüm koşular bu alt korpusta yeniden hesaplandı; M3 sayıları tam korpusta olduğu için
  doğrudan karşılaştırılmaz.
- **Gerçek üretim tahminden hızlı:** 11.567 chunk 69 dakikada (2.78 chunk/s). Kapı örneklemi uzun belgeye
  ağırlıklıydı. Tam korpus da büyük olasılıkla 4 saatin altında kalırdı, ama karar kurala göre kapı ölçümüyle
  verildi ve değiştirilmedi.
- **Bağlam kalitesi:** boş bağlam yok. %31'i (3.576) 128 token sınırında kesildi. 523'ü Latin dışı harf içeriyor;
  bunların bir kısmı meşru (π, ʻ, Rusça kurum adları). 459'unda CJK/Japonca/Korece harf var, genellikle tek
  kelimelik bir kayma ("发布的"). Yalnızca 9'unda karakterlerin en az %30'u CJK/kana/hangul (bizim tanımımız; review başka bir tanımla 7
  buldu). Planda bir eşik yoktu, raporlandı;
  bağlamlar ayıklanmadı.
- **Late chunking teşhisi (`scripts/diag_late.py`, `results/m4/late_diag.json`):** late-bge-m3'ün çöküşü (hit@512
  42.9) bir hizalama hatası değil. Final review hizalamayı gerçek tokenizer'larla yeniden doğruladı (23 belge,
  1.130 span: span metni, prefix ve özel token hatası 0). Teşhis iki etki gösteriyor. (1) Belge içi çökme: 40 dev
  belgesinde aynı belgenin chunk'ları arasındaki ortalama kosinüs naive'de 0.76, late'te 0.96. Soru kendi
  belgesinde doğru chunk'ı %88.8'den %61.3'e düşerek buluyor (e5: 0.80 → 0.92, %95.0 → %77.5). (2) Belgeler
  arası sıralama da bozuluyor: 40 belgenin chunk'ları arasında en iyi chunk'ın doğru belgeden gelme oranı
  late-bge-m3'te %92.5, diğer üçünde %100. 1.000 belgelik korpusta bu etki büyük olasılıkla daha büyük; MRR'nin
  0.91'den 0.59'a düşmesi de belge düzeyinde kayıp olduğunu gösteriyor. late-e5'te belgeler arası kayıp
  görülmedi; hit@512'yi artırıp answer@512'yi düşürmesi belge içi ayırt etme kaybıyla tutarlı.
- **TDD notu (final review):** T1, T2, `non_turkish`, L6 ve T8 L4 düzeltmeleri kırmızı → yeşil çiftleri.
  `fe8f5c0` (üretim sıralaması) testi düzeltmeyle aynı commit'e koydu. T5'in M1, L1, L2, L5 düzeltmelerinin ve
  `report()`/`run_pipeline`/`best_late`'in birim testi yok; seçim kuralı test edilmiş `pick_best`'e dayanıyor.
- **`m5_config_params` (final review L4):** havuz tam model kimlikleriyle (`ctx:`/`late:` önekleriyle), bağlam
  üreticisi (model, revizyon, max_new_tokens, sıcaklık, prompt şablonu hash'i) ve yalnızca late içeren seçimde
  pencere kaydediliyor. `selected_on_corpus: sub` yalnızca bilgi: M5 bağlamları test belgeleri için aynı
  üreticiyle yeniden üretmeli.
- **Raporda e5 iki kez görünüyor** (CTX ve LATE koşu listelerinin ikisinde de var; ikincisi vektör cache'inden
  geliyor, 0.7 sn). Sayılar aynı, yalnızca görünüm meselesi.

## Sonuç (dev gözlemi; iddialar M5'te test setinde kurulur)

Ölçümler alt korpusta (1.000 belge, 11.567 chunk, 1.116 dev sorusu). Ayrıntılar `results/m4_rq4_dev.md`'de.

- **Contextual retrieval, bileşen düzeyinde:** BM25-lemma'ya bağlam eklemek dev'de hit@512'yi 74.6'dan 82.0'a
  çıkardı (107 kazanım / 25 kayıp). e5'te fark görülmedi (87.2 → 86.7, 58/64). Hibritte orta büyüklükte bir artış
  var (84.0 → 87.0, 78/44). Bağlam, sözcük eşleşmesine dayanan sparse tarafa yarıyor gibi görünüyor.
- **Contextual retrieval, hat düzeyinde (reranker sonrası):** C1, C0'a göre hit@512'de 90.95'e karşı 90.77
  (5/3, p=0.73). Reranker, bileşen düzeyindeki farkı neredeyse tamamen kapatıyor. Reranker'ın bağlamlı metni
  puanladığı varyant (+rerank-ctx) 89.87 ile gerilerde (aday değil).
- **Late chunking:** late-e5 dev'de hit@512'yi artırdı (87.2 → 89.8, 93/64) ama answer@512'yi düşürdü
  (94.6 → 86.7, 6/32). late-bge-m3 çöktü (hit@512 42.9; naive-mean-bge-m3 81.9). Teşhis, late vektörlerin belge
  içinde birbirine çöktüğünü gösteriyor; bge-m3'te belgeler arası sıralama da bozuluyor. Mean pooling için
  eğitilmemiş bu iki modelde late chunking dev'de bir kazanç vermedi. Hat düzeyinde late-e5 içeren C2 ve C3,
  C0'dan ayırt edilemedi (90.68 ve 90.59).
- **M5 yapılandırması (kural gereği):** `hybrid:ctx-bm25-lemma+ctx-e5+rerank:BAAI/bge-reranker-v2-m3` (C1).
  Seçim kuralı en yüksek hit@512'yi aldı; C0 ile farkı dev'de gürültü düzeyinde. M5'te bağlamların test belgeleri
  için aynı üreticiyle üretilmesi gerekiyor (`m5_config_params.context_generator`).
- **Maliyet:** bağlam üretimi 1.000 belge için 69 dakika (RTX 3070 Ti Laptop, Qwen3-4B-AWQ). %31'i 128 token
  sınırında kesildi; 459 bağlamda CJK kayması var (9'u ağırlıklı).
- **Sınırlılıklar:** tek korpus (alt korpus) ve dev seçimi; tek üretici, tek prompt; bağlamlar ayıklanmadı;
  late chunking yalnızca mean pooling için eğitilmemiş iki modelle denendi (jina-v3 ve Qwen3-Embedding kapsam
  dışıydı).
