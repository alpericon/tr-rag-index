# M5 planı: D1 test koşusu (tek seferlik) ve Faz 2 uçtan uca

**Durum: TAMAMLANDI 2026-12-02** (onay 2026-11-26; test koşusu 2026-11-29, `m5-prereg` = `9ce5118`). Tasarım: [docs/design.md](docs/design.md) (§2 Faz 2, §3 ayırım,
§4 metrikler ve karar kuralı dondurulmuş, §7 M5). Önceki aşamalar: [PLAN-M2.md](PLAN-M2.md),
[PLAN-M3.md](PLAN-M3.md), [PLAN-M4.md](PLAN-M4.md); seçimler `results/m2/selection.json`.

## Neden

M2–M4 yalnızca dev'de çalıştı ve her aşama bir **seçim** yaptı, bir **iddia** değil. Tasarımın karar kuralı
iddiaları test setine bağlıyor: bir teknik ancak test setinde Hit@512'yi en az 2 puan artırıyor ve Holm
düzeltmeli p<0.05 ise önerilir. M5 bu testi **bir kez** koşar. Ardından Faz 2 şu soruyu sorar: retrieval'daki
bu farklar, bir LLM'in ürettiği cevabın doğruluğuna yansıyor mu, yoksa basit bir taban yeterli mi?

Bu plandaki her karşılaştırma, kural ve eşik **test sonuçları görülmeden** yazılıyor ve plan onaylanıp kod
dondurulduktan sonra değiştirilmiyor. Test koşusundan sonra yapılan her ek analiz "keşif amaçlı" diye ayrıca
etiketlenir.

## Alper'in kararları (2026-11-26)

1. **Şimdi D1, D2 sonra.** D2 (mevzuat) seti henüz yok (M1 API kararını bekliyor). M5 yalnızca D1 testini
   koşar; sonuçlar "yalnızca D1" diye etiketlenir. D2 testi M1'den sonra, bu plandaki aynı kurallarla ayrı bir
   adımda (M5b) koşulur. Tasarımdaki "genel" ve "alana özgü" ayrımı D2 gelince yapılır; o zamana kadar her öneri
   "D1'de" diye sınırlanır.
2. **RQ4 testte tam korpusta.** Dev'de maliyet yüzünden 1.000 belgelik alt korpus kullanıldı. Gerçek üretim
   hızıyla (2.78 chunk/s) tam korpusun bağlamları ~3.3 saat sürüyor; bu, M4'ün kendi kapısındaki "≤4 saat ise
   tam korpus" sınırının içinde. Böylece bütün RQ'lar ve Faz 2 aynı tam korpusta ve 4.463 test sorusunun
   hepsiyle ölçülür. Tasarım §5'ten sapma olarak kaydedilir.
3. **Faz 2 judge'ı yerel bir model, elle kontrollü.** Claude API beklemede. Judge, üreteçten farklı bir yerel
   model olacak; Alper 100 cevabı elle etiketleyecek ve judge'ın insanla uyumu raporlanacak.

## Yazmadan önce kontrol edilen gerçekler (2026-11-26)

- **Test seti:** 2.232 belge, 4.463 soru (dev 558 belge, 1.116 soru; ayırım `data/splits/ragturk_wiki.json`,
  seed 20261125). answer@512'ye uygun test soruları 1.275 (1.273 factual, 2 interpretation); cevabı gold'da
  tek kez geçen alt küme 1.173 (M0 raporu).
- **Korpus:** Arama M2'den beri tüm D1 korpusunda (2.790 belge) yapılıyor; ayırım yalnızca hangi soruların
  sorulacağını seçiyor. Bu yüzden M2/M3'ün embedding cache'leri (`data/cache/emb`, 5 model) testte de geçerli;
  RQ1–RQ3 ve RQ5 için yeni olan yalnızca test sorularının kodlanması ve puanlanması.
- **Bağlamlar:** M4'te yalnızca alt korpusun 11.567 chunk'ı için üretildi. Tam korpus 33.341 chunk.
- **Test koruması:** Bugün her script `load_dev` → `assert_dev_only` ile yalnızca dev sorularını okuyor. Test
  sorularını okuyan bir yol henüz yok; M5 bunu bilinçli olarak ekliyor (T1).
- **Faz 2 modelleri (HF, Apache-2.0, gated değil):**

  | Rol | Model | Revizyon | Not |
  |---|---|---|---|
  | Cevap üreteci | `Qwen/Qwen3-4B-AWQ` | `74d4bd2b` | M4'teki bağlam üreteciyle aynı ağırlıklar, zaten yerelde; `enable_thinking=False` |
  | Judge (birincil) | `Qwen/Qwen3-8B-AWQ` | `4da05a8e` | Ağırlıklar 5.68 GiB; vLLM bütçesi 0.84 × 8 GiB ≈ 6.7 GiB. Sığması sıkışık, T5'te ölçülür |
  | Judge (yedek) | `Qwen/Qwen3-4B-Instruct-2507-FP8` | `85918040` | 8B sığmazsa. Üreteçle aynı aile ama farklı ağırlıklar; bu kayırma riski raporda yazılır |

  Tasarımda "Qwen3-4B (veya sığarsa 8B Q4)" üreteç için yazıyor. 8B'yi üreteç yerine judge olarak kullanmak,
  üreteç ile judge'ın aynı model olmasını önlüyor. Bu bir sapma, raporda belirtilir.

## Sabit kararlar (önceden kayıtlı)

### Ortak
- **Korpus:** D1 tam korpus, `struct-256` (RQ1 hariç; RQ1 kendi chunking'lerini karşılaştırır). Sorular: test
  setinin tamamı, 4.463 soru (answer@512 için 1.275).
- **Metrikler:** dondurulmuş tanımlar (tasarım §4). Ana metrik hit@512, RQ1'de answer@512. Yardımcılar:
  answer@512, answer (tek geçiş), nDCG@10, MRR, @1024, kategoriye göre, düşük ve yüksek kelime örtüşmesi
  yarıları. Doküman içi rastgele taban her tabloda.
- **İstatistik:** Exact McNemar; Holm düzeltmesi her tablonun kendi ailesi içinde (aşağıda). Ayrıca hit@512
  farkları için eşleştirilmiş bootstrap %95 güven aralığı (10.000 örnek, seed sabit).
- **Karar kuralı (tasarım §4):** "önerilir" ⇔ test setinde fark ≥ +2 puan **ve** Holm p<0.05. Fark ≥2 ama p
  büyükse "anlamlı değil"; p<0.05 ama fark <2 ise "anlamlı ama kural eşiğinin altında"; zarar veriyorsa
  (≤ −2 ve p<0.05) "zarar veriyor". Bütün sonuçlar "D1'de" diye sınırlanır.

### Retrieval karşılaştırmaları (dev tablolarının aynısı; aile = tablo)

| RQ | Metrik | Aday → referans | Aile |
|---|---|---|---|
| RQ1 | answer@512 | Her chunking (fixed-128/256/512/1024, fixed-256-o64, struct-256, struct-512) → `ragturk` | bm25-raw ile 7 çift; bge-m3 ile 7 çift (iki ayrı aile) |
| RQ2 | hit@512 | bm25-stem, bm25-lemma, hybrid:{raw,stem,lemma}+bge-m3 → bm25-raw | 5 çift |
| RQ3 | hit@512 | e5, Qwen3-Emb-0.6B, Mursit, trmteb → bge-m3 | 4 çift |
| RQ3 ek | hit@512, answer@512 | hybrid:bm25-lemma+e5 → e5 | 1 çift |
| RQ5 | hit@512, answer@512 | e5 + {MiniLM, bge-reranker, Qwen3-Reranker, seroe-bge, seroe-Qwen3} ve hybrid+bge-reranker → e5 | 6 çift |
| RQ4 bileşen | hit@512, answer@512 | ctx-bm25-lemma → bm25-lemma; ctx-e5 → e5; ctx-hybrid → hybrid; late-e5 → e5; late-e5 → naive-mean-e5; late-bge-m3 → naive-mean-bge-m3; late-bge-m3 → bge-m3; naive-mean-bge-m3 → bge-m3 | M4 raporundaki gibi 8 çift |
| RQ4 hat | hit@512, answer@512 | C1, C2, C3 ve +rerank-ctx → C0 | 4 çift |

- RQ4 hat tanımları M4'tekiyle aynı: C0 = `m4_base`; C1 = `hybrid:ctx-bm25-lemma+ctx-e5` + bge-reranker
  (M5 yapılandırması); C2 = `hybrid:bm25-lemma+late-e5` + bge-reranker; C3 = `hybrid:ctx-bm25-lemma+late-e5` +
  bge-reranker. Hepsi `top_n 50, pool_k 100, rrf_k 60`.
- Dev'deki "en iyi late dense" seçimi (late-e5) testte yeniden seçilmez; dev seçimi kullanılır.
- **Ana iddialar** (raporun başında): RQ1 struct-256 → ragturk (iki retriever), RQ2 bm25-lemma → bm25-raw,
  RQ3 e5 → bge-m3, RQ5 e5+bge-reranker → e5, RQ4 C1 → C0 ve ctx-bm25-lemma → bm25-lemma. Bunlar dev seçimlerinin
  test karşılığı. Tablodaki diğer çiftler aynı kuralla raporlanır ama raporda "ikincil" diye ayrılır.

### Faz 2: uçtan uca cevap doğruluğu
- **Sorular:** 500 test sorusu, seed sabit, kategoriye göre tabakalı (250 factual, 250 interpretation).
- **Hatlar:**

  | Ad | Hat | Neden |
  |---|---|---|
  | B0 (taban) | `fixed-512` + e5, reranker yok | Tasarımdaki "basit taban": sabit chunk, tek embedder. Embedder seçilenle aynı tutulur, böylece fark yalnızca indeksleme kararlarından gelir |
  | P1 | `struct-256` + e5 + bge-reranker | En basit güçlü hat (M3) |
  | P2 | C0, `m4_base` | Bağlamsız en iyi hat |
  | P3 | C1, M5 yapılandırması | Bağlamlı en iyi hat |

- **Üretim:** Her soru için retrieval'ın bütçeli 512 token'lık bağlamı (metriğin gördüğü metnin aynısı, sıra
  korunur) üretece verilir. Türkçe prompt: "Yalnızca bağlamı kullanarak cevapla; bağlamda yoksa
  'Bağlamda bulunamadı' yaz." Greedy, en fazla 256 yeni token, `enable_thinking=False`.
- **Judge:** Soru, referans cevap ve model cevabını görür; "DOĞRU" ya da "YANLIŞ" der (kısmen doğru = YANLIŞ;
  referansla çelişmeyen ve sorunun istediğini veren cevap = DOĞRU). Hat adını görmez. Greedy.
- **Elle kontrol:** Alper, dört hattın cevaplarından seed'li rastgele 100 tanesini (her hattan 25) hat adını
  ve judge kararını görmeden etiketler. Judge ile insan arasındaki uyum (yüzde ve Cohen's kappa) raporlanır.
  **Eşik:** uyum <%80 ise judge sonuçları "güvenilmez" diye işaretlenir ve Faz 2 yorumu otomatik metriklere
  ve elle etiketlenen alt kümeye dayanır.
- **Otomatik metrikler:** cevap metnini içeriyor mu (uygun sorular; tasarım §4'teki normalizasyonla) ve
  token-F1 (referans cevaba karşı). "Bağlamda bulunamadı" oranı ayrıca.
- **Faz 2 karar kuralı:** Ana metrik judge doğruluğu. P1–P3 → B0 (3 çift, Holm); P3 → P2 (1 çift, ayrı aile:
  bağlam uçtan uca bir şey katıyor mu). Aynı ≥2 puan ve Holm p<0.05 eşiği. Kategoriye göre de raporlanır.

## Görevler

Her kod görevi test önce (kırmızı → yeşil commit'ler). GPU işleri WSL'de, Terminal panelinde.

### T1: Test yükleyicisi ve tek sefer koruması (`src/trrag/eval/run.py`, `scripts/run_m2.py`)
- `load_split(name)`: `dev` için bugünkü `assert_dev_only`; `test` için `assert_test_run(...)`.
- Test koruması:
  - Test sorularını yalnızca `TRRAG_TEST_RUN=1` ortam değişkeni ve temiz bir çalışma ağacı (git'te
    commit'lenmemiş değişiklik yok) ile okur.
  - İlk test okumasında `results/m5/TEST_RUN.json`'a commit hash'i, zaman ve plan dosyasının sha256'sı yazılır.
  - Sonraki okumalar aynı commit'te olmalı. Kod değiştiyse reddeder; bu, test sonuçlarından sonra kodu
    "düzeltip" yeniden koşmayı engeller.
  - Tamamlanmış bir koşunun sonuç dosyası varsa üzerine yazmaz. Yarıda kalan koşu, aynı commit'te sürdürülebilir.
- Testler: koruma ortam değişkeni olmadan ve kirli ağaçta reddediyor; commit değişince reddediyor; tamamlanmış
  çıktıyı ezmiyor; dev yolu değişmedi.

### T2: Retrieval test koşusu (`scripts/run_m5.py`)
- M2/M3/M4 koşu fonksiyonları bir `split` parametresi alacak şekilde genişletilir; dev davranışı birebir aynı
  kalır (dev'de bir koşunun yeniden üretimi, mevcut sonuç dosyasıyla soru bazında aynı çıkmalı).
- Komutlar: `rq1`, `rq2`, `rq3`, `rq5`, `rq4-ctx`, `rq4-late`, `rq4-pipeline`, `report`. Çıktı
  `results/m5/<rq>/`, rapor `results/m5_test_d1.md`.
- Rapor: yukarıdaki tablolar, karar kuralının her çift için sonucu, bootstrap aralıkları, ana iddialar önde.
- Testler: karar kuralı etiketleri (sınır değerleri dahil), bootstrap aralığının seed ile sabitliği,
  rapor tablosunun çift listesi önceden kayıtlı listeyle aynı.

### T3: Tam korpus bağlamları
- `run_m4.py export-prompts --corpus full` ve `gen_contexts.py` (M4'teki aynı model, ayarlar ve şablon).
  ~3.3 saat. Bu adım soru okumaz, yalnızca belgeleri okur; test korumasından önce koşulabilir.
- Alt korpusun mevcut bağlamları yeniden kullanılmaz: tek bir dosya, tek bir parmak izi.
- `contexts.json` istatistikleri (kesilen, boş, Latin dışı, CJK) M4'tekiyle aynı biçimde.

### T4: Faz 2 modülü (`src/trrag/answer.py`, `scripts/gen_answers.py`, `scripts/judge_answers.py`)
- `answer.py` (CPU, test edilebilir): bütçeli bağlamı metinlere çevirme, üreteç ve judge prompt'ları, judge
  çıktısını ayrıştırma (DOĞRU/YANLIŞ dışı çıktı = ayrıştırılamadı, ayrıca sayılır), içerme ve token-F1,
  tabakalı örneklem, elle etiketleme dosyasının (hat adı ve judge kararı gizli) üretimi ve okunması, kappa.
- `gen_answers.py` ve `judge_answers.py`: vLLM venv'inde, `gen_contexts.py` gibi devam edebilir ve parmak
  izli.
- Testler: bağlam metni metriğin span'leriyle aynı; judge ayrıştırma; F1 ve içerme; örneklemin tabakaları ve
  seed sabitliği; etiketleme dosyasında hat adı yok.

### T5: Smoke testi (yalnızca dev soruları)
- Faz 2 hattı 20 dev sorusunda uçtan uca: üretim, judge, metrikler.
- Judge sığma ölçümü: Qwen3-8B-AWQ'nun yüklenmesi, KV cache ve 20 judge çağrısı. KV cache tek bir judge
  isteğine (~1.500 token) yetmiyorsa yedek judge'a geçilir ve sapma kaydedilir.
- Judge'ın 20 dev cevabındaki kararları Alper'e örnek olarak gösterilir.
- Retrieval tarafı: test yolunu dev bölümüyle çağırarak `run_m5.py`'nin bir dev koşusunu M2/M3 sonuçlarıyla
  karşılaştırma (soru bazında aynı olmalı).

### T6: Görev review'ı
- T1–T5 için `ren-reviewer`, test koşusundan **önce**. MEDIUM ve üstü bulgular koşudan önce düzeltilir. Özellikle:
  test sızıntısı, tek sefer korumasının atlatılabilirliği, dev ile test yollarının aynı kodu kullanması.

### T7: Dondurma
- Plan ve kod commit'lenir, `m5-prereg` etiketi atılır. Bu commit'ten sonra test sonuçlarını etkileyecek kod
  değişikliği yapılmaz. Hata çıkarsa (çökme gibi) düzeltme ayrı bir commit'tir, sapmalara yazılır ve koruma
  yeni commit'i ancak Alper'in onayıyla kabul eder (`TEST_RUN.json`'a gerekçeli ek kayıt).

### T8: Test koşuları (WSL, Terminal panelinde)
- Retrieval: RQ1, RQ2, RQ3, RQ5, RQ4 (tahmini 4–6 saat; çoğu reranker süresi). Ardından Faz 2 üretimi
  (500 × 4 = 2.000 cevap) ve judge (2.000 karar), tahmini 30–60 dakika.

### T9: Elle etiketleme (Alper)
- 100 cevaplık dosya (`results/m5/phase2_labels.md` ya da CSV), tahmini ~1 saat. Ardından uyum hesabı ve
  Faz 2 raporu.

### T10: Rapor, review ve kapanış
- `results/m5_test_d1.md` (retrieval) ve `results/m5_phase2.md` (uçtan uca).
- Tüm M5 için `ren-reviewer`. Sonuç bölümü karar kuralı diliyle yazılır, sapmalar kaydedilir. Ardından merge
  için Alper'e sorulur.

## Kurallar

- Test setine yalnızca T8'de ve yalnızca dondurulmuş commit'ten dokunulur. Smoke ve geliştirme yalnızca dev ile.
- Test sonuçları görüldükten sonra bu plandaki çift listesi, metrik, eşik ya da Faz 2 hatları değiştirilmez.
  Ek analizler "keşif amaçlı" diye ayrı başlık altında.
- Bir commit yalnızca pytest'in çıkış kodu 0 ise atılır. GPU işleri Terminal panelinde koşulur.
- Claude API kullanılmaz.

## Kapsam dışı

- D2 testi (M5b, M1'den sonra).
- Dev'de seçilmeyen yeni yapılandırmalar, yeni modeller, yeni prompt'lar.
- Faz 2'de RQ'ların tek tek uçtan uca karşılaştırması (yalnızca dört hat).
- Faz 2'nin 500'den fazla soruya genişletilmesi.

## Tahmini süre

Kod (T1, T2, T4) ~1 gün; tam korpus bağlamları ~3.3 saat; smoke ve review ~2 saat; test koşuları ~5–7 saat
(gece koşusu olabilir); elle etiketleme ~1 saat (Alper); rapor ~2 saat.

## Plandan sapmalar ve uygulama netleştirmeleri (test koşusundan önce)

- **Ayrıştırılamayan judge kararı YANLIŞ sayılır** ve ayrıca raporlanır. Planda "ayrıca sayılır" yazıyordu ama
  doğruluğa nasıl gireceği yazmıyordu; test sonuçları görülmeden bu şekilde sabitlendi (`phase2_records`).
- **Faz 2 üretim ayarları:** cevap üreteci `max_model_len` 4.096 (512 token bağlam + talimat + soru + 256
  çıktı), judge `max_model_len` 2.048 ve en fazla 8 yeni token. Hepsi `gen_contexts.py` ile, M4'teki gibi
  devam edebilir ve parmak izli; betiğin varsayılanları M4 bağlam ayarlarıyla aynı kaldı.
- **Etiketleme anahtarı** (hangi satır hangi hattan) `data/cache/m5/` altında, git dışında tutuluyor; böylece
  etiketlerken yanlışlıkla görülmüyor. Etiket dosyası `results/m5/phase2/labels.csv` (UTF-8 BOM, Excel için).
- **Faz 2 örneklemi** `stratified_sample(test, 500, seed 20261125)`; dört hat aynı 500 soruyu görür.
- **Dev koşu yolunun aynılığı (T5, CPU kısmı):** değiştirilmiş `run_m2.py` ile dev'de yeniden koşulan
  `bm25-lemma` ve `random-doc`, M2 sonuçlarıyla soru bazında birebir aynı (1.116 kaydın 0'ı farklı). M2'deki
  `bm25-lemma` dosyasında yalnızca satır sırası farklı.
- **TDD notu:** `planned_runs` kapsama testi `run_m5.py`'den sonra yazıldı (kırmızı aşaması yok). Faz 2
  düzenleme kodu (`run_m5.py phase2-*`) birim testsiz; test edilmiş `trrag.answer` yardımcılarını çağıran
  yapıştırıcı kod, T5 dev smoke ile uçtan uca çalıştırılıyor.
- **Judge yedeğe geçti (T5, 2026-11-26):** `Qwen3-8B-AWQ` gpu_memory_utilization 0,84 ve `max_model_len`
  2.048 ile yüklendi ama KV cache'e yer kalmadı ("No available memory for the cache blocks"). Planda önceden
  kayıtlı yedek `Qwen/Qwen3-4B-Instruct-2507-FP8` (`85918040`) judge oldu; `m5_phase2.sh` varsayılanı buna
  çevrildi. Üreteçle aynı aile olduğu için kayırma riski raporda yazılacak; elle etiket uyumu (%80 eşiği) bu
  riski ölçüyor. Dev smoke: 80 kararın 80'i ayrıştırıldı (40 DOĞRU, 40 YANLIŞ).
- **Etiket örneklemi düzeltmesi (T5):** `label_sheet`, hat başına 25'ten az cevap varsa (20 soruluk dev smoke)
  hata veriyordu; artık mevcut cevap sayısıyla sınırlanıyor. Test koşusunda (500 soru) etkisi yok.
- **T6 review düzeltmeleri (ren-reviewer: APPROVE WITH FIXES, CRITICAL/HIGH yok):**
  - Koruma artık ilk test okumasında HEAD'in `m5-prereg` etiketi olmasını şart koşuyor. İzlenmeyen
    (untracked) dosyaları da kirli sayıyor; yalnızca `results/m5/`, `results/m5_test_d1.md` ve
    `results/m5_phase2.md` serbest. Git dışı `contexts_full.jsonl` ile meta dosyasının sha256'sı
    `TEST_RUN.json`'a yazılıyor ve sonraki her okumada yeniden kontrol ediliyor.
  - Karar etiketi yuvarlanmamış farka göre veriliyor (gösterilen değer 2 ondalık). Pratikte etkisi yok.
  - `m5_phase2.sh`: `JUDGE` verilirse `JUDGE_PATH` de verilmek zorunda (meta ile ağırlıkların ayrışmaması için).
  - **T8 sırasında commit yapılmaz.** Koruma kayıtlı commit dışındaki HEAD'i reddeder; sonuçlar T8 bitince,
    T10'da commit'lenir.
  - Belge içi rastgele taban çizgisi (`random-doc`) RQ1 ve RQ2 koşularında var; retriever'dan bağımsız olduğu
    için RQ2'deki değeri tüm tablolar için geçerli, raporda öyle belirtilir.
  - Ertelenen (LOW): `phase2_report` test'te 500/4×500 sayım kontrolü yapmıyor; eksik kayıt KeyError ile
    yüksek sesle düşüyor.

## Test koşusu sırasında ve sonrasında (T8–T10)

- **Başlatma:** İlk iki başlatma denemesi PowerShell/`wsl --` tırnak sorunu yüzünden hiçbir şey çalıştırmadan
  düştü (koruma kaydı oluşmadı, test okunmadı). Üçüncü deneme `wsl -e` ile başladı. Alper'in isteğiyle koşu
  2 dakika sonra durduruldu (RQ1'in 2 koşusu bitmişti) ve 2026-11-29 gecesi aynı commit'ten kaldığı yerden
  devam etti (00:20–06:50). Bitmiş koşular atlandı; ara sonuçlara bakılmadı.
- **Etiketler:** Alper doldurulmuş dosyayı `labels_filled.csv` adıyla koydu; satırlar, kimlikler ve metinler
  orijinalle birebir aynı, 100/100 etiket geçerli. Boş orijinal `labels_blank.csv` olarak saklandı, doldurulmuş
  dosya `labels.csv` yapıldı. Etiketleme bittiği için anahtar `results/m5/phase2/label_key.json`'a kopyalandı.
- **Aynı yapılandırmanın iki koşusu:** `bm25-lemma` RQ2'de ve RQ4'te ayrı ayrı koşuldu; 4.463 sorunun 1'inde
  hit farklı (eşit BM25 puanlarında farklı sıralama). Tablolar arası farklar ≤ 0,05 puan; hiçbir kararı
  etkilemiyor.
- **Sonuçtan sonra plan dosyası değişti** (bu bölüm ve Sonuç). Koruma bundan sonraki test okumalarını reddeder;
  bu bilerek böyle: test koşusu bitti.

## Sonuç (test, D1, tek seferlik)

Test: 4.463 soru (answer@512 için uygun 1.275), tam korpus (2.790 belge, 33.341 struct-256 chunk). Ayrıntılar
`results/m5_test_d1.md` ve `results/m5_phase2.md`. Karar kuralı: Δ ≥ +2 puan ve Holm p < 0,05 ise "önerilir".

**Ana iddialar (dev seçimleri testte):**

| RQ | Karşılaştırma | Metrik | Δ (puan) | Karar |
|---|---|---|---|---|
| RQ1 | struct-256 vs ragturk, BM25-raw | answer@512 | +0,94 | anlamlı değil |
| RQ1 | struct-256 vs ragturk, bge-m3 | answer@512 | +0,71 | anlamlı değil |
| RQ2 | bm25-lemma vs bm25-raw | hit@512 | +4,37 | **önerilir** |
| RQ3 | e5 vs bge-m3 | hit@512 | +1,23 | anlamlı, eşiğin altında |
| RQ5 | e5 + bge-reranker-v2-m3 vs e5 | hit@512 | +3,52 | **önerilir** |
| RQ4 | ctx-bm25-lemma vs bm25-lemma | hit@512 | +8,20 | **önerilir** |
| RQ4 | C1 (bağlamlı hibrit + reranker) vs C0 | hit@512 | +0,43 | anlamlı, eşiğin altında |

- **RQ1 parçalama:** Yapısal parçalama (struct-256/512) korpusun kendi parçalarıyla (ragturk) aynı düzeyde; hiçbir
  sabit boyutun ragturk'a karşı Holm sonrası anlamlı bir üstünlüğü yok (en yakını fixed-256-o64, BM25'te +1,9,
  Holm p 0,11). Büyük sabit parçalar zarar veriyor: fixed-1024 BM25'te −7,3, bge-m3'te −19,8 puan (answer@512);
  bge-m3'te fixed-512 de −15,1. Muhtemel sebep, uzun parçanın cevabı 512 token bütçesinin dışında bırakması:
  bütçe 1.024'e çıkınca bu hatların answer oranı büyük ölçüde toparlanıyor (ör. fixed-1024/bm25-raw 80,9 → 92,1).
- **RQ2 sparse:** Türkçe biçimbilim önemli: lemma +4,4, stem +2,8 puan (hit@512). Hibrit (BM25 + bge-m3) ham
  BM25'e göre +11,8 ile +13,7.
- **RQ3 dense:** e5 ve bge-m3 başta; e5 farkı eşiğin altında (+1,2). Diğer üç model bge-m3'ün gerisinde:
  Qwen3-Embedding-0.6B −5,6; Türkçe'ye özel iki model, Mursit-Large-TR −9,2 ve trmteb −19,2. e5 tek başına, BM25-lemma ile hibritinden daha iyi (−3,0, zarar veriyor): güçlü bir
  dense modele zayıf bir sparse eklemek hit@512'yi düşürüyor.
- **RQ5 reranker:** bge-reranker-v2-m3 +3,5 (hit) ve +4,2 (answer); Türkçe ince ayarlı sürümü (seroe, bge)
  aynı düzeyde (+3,3). İngilizce MiniLM (−15,1) ve Türkçe ince ayarlı Qwen3 reranker (−45,0) zarar veriyor.
- **RQ4 contextual / late:** Bağlam BM25'e büyük katkı yapıyor (+8,2 hit, +3,0 answer), e5'e yapmıyor
  (−0,1 hit, −1,9 answer). Reranker sonrası C1, C0'dan yalnızca +0,43 iyi: reranker bileşen farkının çoğunu
  kapatıyor. late-e5 hit@512'yi artırıp (+2,9) answer@512'yi düşürüyor (−12,1); late-bge-m3 çöküyor (−45,2).
  Bu etkilerin yönleri dev'dekiyle aynı. Hat ailesinin diğer üyeleri de C0'ın üstünde ama eşiğin altında: en
  yüksek hit@512'yi reranker'ın bağlamlı metni puanladığı varyant aldı (88,8, +1,30, Holm p 0,009); late-e5'li
  hatlar +0,45 ve +0,49. answer@512'de hiçbir hat C0'dan farklı değil.
- **Seçilen hat:** `struct-256 + hybrid:bm25-lemma+e5 + bge-reranker-v2-m3` (C0) ve bağlamlı sürümü (C1),
  hit@512 87,5 ve 88,0, answer@512 97,7 ve 97,5. Aradaki fark pratikte önemsiz; bağlam üretiminin maliyeti
  (33.341 chunk için ~3,7 saat GPU) C1'i ancak sparse ağırlıklı bir hatta haklı çıkarır.

**Faz 2 (500 soru, üreteç Qwen3-4B-AWQ, judge Qwen3-4B-Instruct-2507-FP8):**

| Hat | Judge doğru % | B0'a göre | Karar |
|---|---|---|---|
| B0: fixed-512 + e5 | 50,6 | | |
| P1: struct-256 + e5 + reranker | 55,0 | +4,4 | anlamlı değil (Holm p 0,067) |
| P2: C0 | 56,2 | +5,6 | **önerilir** |
| P3: C1 | 57,2 | +6,6 | **önerilir** |

- P3 vs P2 +1,0, anlamlı değil. Retrieval tarafındaki sıralama uçtan uca doğrulukta da korunuyor, ama fark
  retrieval metriklerinden küçük: 4B üreteç, iyi bağlamı her zaman doğru cevaba çeviremiyor. INTERPRETATION
  sorularında tüm hatlar %35–38'de kalıyor; bu sorularda retrieval da daha zayıf (hit@512 ~%84 vs FACT ~%91),
  ama aradaki büyük fark muhtemelen üreteçten kaynaklanıyor.
- **Judge güvenilirliği:** 100 elle etiketle uyum %87,0, Cohen's kappa 0,729; önceden kayıtlı %80 eşiğinin
  üstünde. Judge, Alper'den biraz katı (toplam %58 vs %63 doğru); üreteçle aynı aileden olmasına rağmen kayırma
  yönünde bir sapma görülmedi. Hat başına 25 etiket hatları sıralamak için yeterli değil.

**Sınırlılıklar:** Tek korpus (D1, Wikipedia kaynaklı); D2 (mevzuat) M5b'de. Sorular otomatik üretilmiş
RAGTurk soruları. Tek üreteç ve tek judge, ikisi de 4B; 8B judge 8 GB GPU'ya sığmadı. Faz 2 500 soruyla
sınırlı. answer@512 yalnızca kısa cevaplı 1.275 soruda ölçülebiliyor. Judge kararı alt dize eşleşmesiyle
okunuyor (dondurulmuş `parse_judge`): judge'ın ~6 "KISMEN/KISMALI DOĞRU" çıktısı, talimat "kısmen doğru ise
YANLIŞ" dediği hâlde doğru sayıldı; etkisi 2.000 kararda 1 puandan az.
