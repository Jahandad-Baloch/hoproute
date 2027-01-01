# HopRoute Failure Analysis (`test`, `n = 450`)

Generated via `scripts/export_failures.py` over the `learned_router` (@champion v2, v2.1) pipeline.

## 1. Failure Taxonomy Distribution

| Failure Category | Count | Share of Split | Root Cause & Mitigation |
| :--- | :---: | :---: | :--- |
| **Retrieval Gap (Multi-Hop / Bridge)** | 165 | 36.7% | Even `always-hybrid_rerank` missed >=1 gold paragraph (predominantly 3-4 hop `MuSiQue` chains). Mitigation: iterative hop expansion / query decomposition for 3+ hop queries. |
| **Abstention / Synthesis Miss** | 67 | 14.9% | All gold chunks present in top-10, yet generator abstained or scored `Token F1 < 0.50`. |
| **Strict EM / Formatting Mismatch** | 45 | 10.0% | Semantic match (`F1 >= 0.50`, `faithful=1`), differing only in punctuation/aliases vs. gold span. |
| **Citation Violation** | 24 | 5.3% | Answer omitted brackets or cited an ID outside the retrieved context pool. |
| **Router Misroute** | 13 | 2.9% | Surface query features routed to `vector_hybrid`/`graph`, missing bridges `hybrid_rerank` recovered. Mitigation: replace `graph_only` branch with unreranked `hybrid` (`205 ms`) or add score-margin cascade. |
| **Faithfulness / Hallucination** | 9 | 2.0% | All gold chunks retrieved, but Decision Judge flagged unsupported claim (`faithful=0`). Mitigation: tighten abstention threshold or cross-check against `human_faithful` calibration. |

## 2. Sample Failure Cases (48 Stratified Cases — 8 per Category)

### Retrieval Gap (Multi-Hop / Bridge)

- **`musique::3hop1__831162_831637_91775`** (`musique`, `3-hop`, route=`hybrid` p=0.833, F1=1.0, faith_p=1.0, cite_ok=True)
  - **Q:** What does SEAL stand for in the military group that is part of the military branch that operates USS Dour?
  - **Gold:** `Sea, Air, and Land` | **Pred:** `Sea, Air, and Land [b239e31b39b7cafb]`
  - **Missing Gold Chunks:** `['65c9788d789ec657']`
- **`musique::4hop3__630723_88460_30152_20999`** (`musique`, `4-hop`, route=`hybrid` p=0.477, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** How were people from whom new coins were a proclamation of independence by the Somali Muslim Ajuran Empire expelled from the natural boundary between Thailand and Phommathat's country of citizenship?
  - **Gold:** `The dynasty regrouped and defeated the Portuguese` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['47df8e0db4dc690b', '639450905f6d9eea', 'af2a05657ec57ce5']`
- **`musique::4hop2__567956_14670_8987_8974`** (`musique`, `4-hop`, route=`hybrid` p=0.796, F1=0.5, faith_p=0.997, cite_ok=True)
  - **Q:** A country's military branch, which in the US contains the Air Defense Artillery, was unprepared for the invasion of the country that experienced a normalization period. The unprepared country was the only communist country to have an embassy where?
  - **Gold:** `Alfredo Stroessner's Paraguay` | **Pred:** `Paraguay [9cda711665c21133]`
  - **Missing Gold Chunks:** `['164c58a602aaad8e', '87250155b839b9f7']`
- **`musique::4hop1__152562_5274_458768_33637`** (`musique`, `4-hop`, route=`hybrid` p=0.874, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** How many ethnic minorities were looked at differently in the city where the headquarters of the only group larger than Vilaiyaadu Mankatha's record label is located?
  - **Gold:** `two` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['54bb8cfff569dcc7', 'e3d76765fa45c676', 'fc9aeeea188d445a']`
- **`musique::3hop1__506062_792411_51423`** (`musique`, `3-hop`, route=`hybrid` p=0.777, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** What is the name of the castle in the place of birth of the performer of When I Was a Boy?
  - **Gold:** `Casa Loma` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['67ad15049de1d345', '8cb823654d227dd9']`
- **`musique::2hop__256778_131879`** (`musique`, `2-hop`, route=`hybrid_fast` p=0.648, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Which is the body of water by the birthplace of Christopher Harris?
  - **Gold:** `River Great Ouse` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['13b4fedb6ddb7e81']`
- **`musique::4hop1__166471_49925_13759_736921`** (`musique`, `4-hop`, route=`hybrid` p=0.494, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** In what state is the district where the one who wanted to reform and address the institution behind the religion of Egidio Vagnozzi preached a sermon?
  - **Gold:** `Saxony-Anhalt` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['64456e3d963131ef', '8861e2235ed71af5', '9cfdfc6646ac6542']`
- **`musique::4hop1__93661_59747_211319_557671`** (`musique`, `4-hop`, route=`hybrid` p=0.945, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Which county shares a border with the county where the most populous city in the state where season 8 of The Walking Dead was filmed is located?
  - **Gold:** `Presque Isle County` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['069bd6ff8966891a', 'dae3bc4884c612e2', 'f63f1467ec4d1933']`

### Abstention / Synthesis Miss

- **`musique::2hop__145220_58439`** (`musique`, `2-hop`, route=`hybrid_fast` p=0.66, F1=0.0, faith_p=0.94, cite_ok=True)
  - **Q:** Notre Dame is located is what section of Camille Cottin's birthplace?
  - **Gold:** `The Île de la Cité` | **Pred:** `Paris [2f5c742a48142383]`
  - **Missing Gold Chunks:** `[]`
- **`musique::4hop3__673447_132409_223216_35031`** (`musique`, `4-hop`, route=`hybrid` p=0.857, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Among the top five largest urban areas in the state Infest's performers were formed, what is the ranking of the city Pathology was formed in?
  - **Gold:** `third-largest` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop1__144439_443779_52195`** (`musique`, `3-hop`, route=`hybrid` p=0.765, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** who is the president of newly declared independent country of the country of the birthplace of Mulham Arufin–Timor Leste Commission of Truth and Friendship?
  - **Gold:** `Francisco Guterres` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop2__326964_7861_7713`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.522, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** How long had the city containing some of the finest and oldest museums in China been the capitol city of Yaxing Coach's headquarters location?
  - **Gold:** `about 400 years` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop1__68732_39743_24526`** (`musique`, `3-hop`, route=`hybrid` p=0.911, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** What is the average winter daytime temperature in the region where Richmond is found, in the state where the Battle of Fredericksburg was fought?
  - **Gold:** `upper 40s–lower 50s °F` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__80_59409`** (`musique`, `2-hop`, route=`hybrid` p=0.652, F1=0.0, faith_p=0.996, cite_ok=True)
  - **Q:** Who was the artist who did a duet with Beyonce in the single "Deja Vu" talking about in the song "Cry"?
  - **Gold:** `three different relationships he had in the past` | **Pred:** `Jay Z [292195d9e4442e40]`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop1__558449_503371_21711`** (`musique`, `3-hop`, route=`hybrid` p=0.848, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** When was the Palau de la Generalitat built in the city in which died the man called Martin of the region of Spain where Malanquilla is located?
  - **Gold:** `built in the 15th century` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__36269_63853`** (`musique`, `2-hop`, route=`vector_hybrid` p=0.525, F1=0.0, faith_p=0.998, cite_ok=True)
  - **Q:** What is the source of the river Orlam clans crossed to migrate to Namibia?
  - **Gold:** `Thaba Putsoa` | **Pred:** `Orange River [bfe3e913aec176a9]`
  - **Missing Gold Chunks:** `[]`

### Strict EM / Formatting Mismatch

- **`musique::2hop__35137_22940`** (`musique`, `2-hop`, route=`hybrid` p=0.432, F1=0.5, faith_p=0.766, cite_ok=True)
  - **Q:** What is the Book of Healing by the writer of The Canon of Medicine referred to in Arabic?
  - **Gold:** `Kitab al-shifa` | **Pred:** `Kitab al‑Shifa [e279665b0cb38623]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__153573_109006`** (`musique`, `2-hop`, route=`hybrid_fast` p=0.656, F1=0.571, faith_p=0.998, cite_ok=True)
  - **Q:** Who developed the eponymous character from the series that contains Mickey's Safari in Letterland?
  - **Gold:** `Walt Disney` | **Pred:** `Walt Disney and Ub Iwerks [3815aff2c2817a5e][b0c43e89da32ae51]`
  - **Missing Gold Chunks:** `[]`
- **`musique::4hop2__105527_39078_8987_8974`** (`musique`, `4-hop`, route=`vector_hybrid` p=0.491, F1=0.5, faith_p=0.999, cite_ok=True)
  - **Q:** A country's military branch, the equivalent of which in the US helped the Old West's local police, was unprepared for the invasion of the country that developed the ZH-29. The unprepared country was the only communist country to have an embassy where?
  - **Gold:** `Alfredo Stroessner's Paraguay` | **Pred:** `Paraguay [9cda711665c21133]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__17827_54024`** (`musique`, `2-hop`, route=`hybrid` p=0.627, F1=0.75, faith_p=0.999, cite_ok=True)
  - **Q:** Which king sold part of the Crown Freehold and commissioned a bible translation?
  - **Gold:** `King James I of England` | **Pred:** `King James I [368a24ee443a9d40][25664b14a6b1f343]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::3844bfc4089611ebbd76ac1f6bf848b6`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.973, F1=0.667, faith_p=1.0, cite_ok=True)
  - **Q:** Who died first, Robert Penn or Marino Capicchioni?
  - **Gold:** `Robert Penn` | **Pred:** `Robert Penn died first. [8b8c88948595afcf]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::6f192b14092111ebbdaeac1f6bf848b6`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.849, F1=0.571, faith_p=1.0, cite_ok=True)
  - **Q:** Which film came out first, Unthinkable or The Priest'S Secret?
  - **Gold:** `The Priest'S Secret` | **Pred:** `The Priest's Secret came out first. [d374dd6a121a4a93]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::655987360bdb11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`hybrid_fast` p=0.674, F1=0.667, faith_p=1.0, cite_ok=True)
  - **Q:** Where was the father of Ferdinand Zvonimir Von Habsburg born?
  - **Gold:** `Starnberg` | **Pred:** `Starnberg, Germany [844b5f8941531ba7]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::08a0a8ee0bdb11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`hybrid_fast` p=0.532, F1=0.667, faith_p=1.0, cite_ok=True)
  - **Q:** What is the place of birth of Jorge Sapag's father?
  - **Gold:** `Mayrouba` | **Pred:** `Mayrouba, Lebanon [4e1f3bc141cb34e3]`
  - **Missing Gold Chunks:** `[]`

### Citation Violation

- **`musique::2hop__501624_181960`** (`musique`, `2-hop`, route=`hybrid_fast` p=0.731, F1=0.75, faith_p=0.999, cite_ok=False)
  - **Q:** Where did the painter of The Mud Bath study?
  - **Gold:** `Slade School of Art` | **Pred:** `Slade School of Art【f8c768b62da5673d】`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop2__36852_326964_7713`** (`musique`, `3-hop`, route=`hybrid_fast` p=0.389, F1=0.4, faith_p=0.893, cite_ok=False)
  - **Q:** How long had the city the Qing lost in 1853 been the capitol city of Yaxing Coach's headquarters location?
  - **Gold:** `about 400 years` | **Pred:** `About 53 years (from 1368 to 1421)【bf7bc36888a20e2a】【d7bd7a5147927e62】`
  - **Missing Gold Chunks:** `['df7423fc5f8b9e4c']`
- **`musique::3hop1__24980_42197_18397`** (`musique`, `3-hop`, route=`hybrid` p=0.933, F1=0.0, faith_p=0.998, cite_ok=False)
  - **Q:** Where did the leader, who claimed that the republic that was coming to an end had become an imperialist power, declare that he would intervene in the Korean conflict?
  - **Gold:** `the Politburo` | **Pred:** `Mao Zedong declared he would intervene in the Korean conflict【aedd596fd599242e】`
  - **Missing Gold Chunks:** `['12a57cfd8c5a3fd4', 'f83ed2849fd5a903']`
- **`musique::3hop2__222979_840908_40768`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.566, F1=0.0, faith_p=0.998, cite_ok=False)
  - **Q:** When did the manufacturer of VTEC, the owner of Scion, and Nissan open US assembly plants?
  - **Gold:** `1981` | **Pred:** `Early 1980s【e82b8258bfd9c7d4】【2e2b0b093721a57a】`
  - **Missing Gold Chunks:** `['928b8b80d9cee7b8']`
- **`musique::3hop2__132957_76377_40768`** (`musique`, `3-hop`, route=`hybrid` p=0.553, F1=0.0, faith_p=0.999, cite_ok=False)
  - **Q:** When did Nissan, the Acura Legend maker and the top selling car brand open US assembly plants?
  - **Gold:** `1981` | **Pred:** `Early 1980s【e82b8258bfd9c7d4】`
  - **Missing Gold Chunks:** `['b839febc70c29253']`
- **`musique::2hop__81379_84616`** (`musique`, `2-hop`, route=`hybrid` p=0.489, F1=0.706, faith_p=0.999, cite_ok=False)
  - **Q:** For what did the singer of the original version of Moon River win a Tony award?
  - **Gold:** `for Best Performance by a Leading Actress in a Play in Ondine` | **Pred:** `Best Performance by a Leading Actress in a Play【0c0a97c949e0e711】`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__82713_84616`** (`musique`, `2-hop`, route=`hybrid_fast` p=0.489, F1=0.706, faith_p=0.999, cite_ok=False)
  - **Q:** What did the actress in My Fair Lady win a Tony for?
  - **Gold:** `for Best Performance by a Leading Actress in a Play in Ondine` | **Pred:** `Best Performance by a Leading Actress in a Play【0c0a97c949e0e711】`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::d1bd3c36095f11ebbdafac1f6bf848b6`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.931, F1=0.182, faith_p=1.0, cite_ok=False)
  - **Q:** Which one was established first, Hammarplast or British Motor Corporation?
  - **Gold:** `Hammarplast` | **Pred:** `Hammarplast was established first (1947)【99a6e95794e88712】, before the British Motor Corporation (1952)【d708c93021b3e8f1】.`
  - **Missing Gold Chunks:** `[]`

### Router Misroute

- **`musique::3hop1__106313_443779_52195`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.497, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Who is president of the newly declared independent country that is part of the Commission of Truth and Friendship with the country where Opor originated?
  - **Gold:** `Francisco Guterres` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['6ad5076e4308d5a0']`
- **`musique::2hop__864101_135373`** (`musique`, `2-hop`, route=`vector_hybrid` p=0.577, F1=0.5, faith_p=0.99, cite_ok=True)
  - **Q:** What is the body of water that St. Matthew Island located in named after?
  - **Gold:** `Vitus Bering` | **Pred:** `Bering Sea [4af7c7a7ce4525b6]`
  - **Missing Gold Chunks:** `['75aa628caa43b28c']`
- **`2wiki::aef8b45408af11ebbd83ac1f6bf848b6`** (`2wiki`, `4-hop`, route=`vector_hybrid` p=0.48, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Are both directors of films Naane Ennul Illai and Smart City (Film) from the same country?
  - **Gold:** `yes` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['4beacb2496bded1f']`
- **`2wiki::6c14c5ca0bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.813, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Who is the paternal grandmother of Princess Elisabeth Of Waldeck And Pyrmont?
  - **Gold:** `Princess Emma of Anhalt-Bernburg-Schaumburg-Hoym` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['856bc93aa2548953']`
- **`2wiki::7b35fc6e087611ebbd67ac1f6bf848b6`** (`2wiki`, `4-hop`, route=`vector_hybrid` p=0.448, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Are both directors of films Tarzan And The Slave Girl and Sweet Crude from the same country?
  - **Gold:** `yes` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['f68ac0d46d55fae8', 'f6b709f0533a6c0f']`
- **`2wiki::70ef2e500bdd11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.501, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Which country the director of film The Yellow Handkerchief (2008 Film) is from?
  - **Gold:** `British` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['8d706fa85b2b2edc']`
- **`2wiki::c226acb1087e11ebbd6bac1f6bf848b6`** (`2wiki`, `4-hop`, route=`vector_hybrid` p=0.686, F1=1.0, faith_p=0.996, cite_ok=True)
  - **Q:** Do both films: Black Forest Children and Sometime In August have the directors from the same country?
  - **Gold:** `yes` | **Pred:** `Yes [931bd5284c1ad64a][e6d441a28a45598a]`
  - **Missing Gold Chunks:** `['084598ebd4fae394', '5ad761f27801aeda']`
- **`hotpotqa::5adebc51554299728e26c799`** (`hotpotqa`, `2-hop`, route=`vector_hybrid` p=0.428, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** What band did both Delores Holmes and an inductee to the Rock and Roll Hall of Fame sing in?
  - **Gold:** `E Street Band` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['a6469df75cc90dd2']`

### Faithfulness / Hallucination

- **`2wiki::77fc4f840bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`hybrid_fast` p=0.584, F1=0.222, faith_p=0.281, cite_ok=True)
  - **Q:** Who is the paternal grandmother of Archduke Ferdinand Karl Joseph Of Austria-Este?
  - **Gold:** `Maria Theresa of Austria` | **Pred:** `Princess Maria Beatrice Ricciarda d'Este [c5dea4d42c53f292]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::565785740bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`hybrid_fast` p=0.499, F1=0.0, faith_p=0.085, cite_ok=True)
  - **Q:** Who is Fíachu Finnolach's paternal grandfather?
  - **Gold:** `Crimthann Nia Náir` | **Pred:** `Feradach Finnfechtnach [eeb9e3117a15a5fc]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::61e5f936086d11ebbd62ac1f6bf848b6`** (`2wiki`, `4-hop`, route=`hybrid_fast` p=0.534, F1=0.0, faith_p=0.0, cite_ok=True)
  - **Q:** Which film has the director who was born first, Wild Harvest or Thunder In The Night?
  - **Gold:** `Thunder In The Night` | **Pred:** `Wild Harvest [c0ec071a69d55276]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::7729acf00bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.512, F1=0.25, faith_p=0.037, cite_ok=True)
  - **Q:** Who is the paternal grandmother of Christine Juliane Of Baden-Durlach?
  - **Gold:** `Christina Magdalena of the Palatinate-Zweibrücken` | **Pred:** `Anna Sophia of Brunswick‑Wolfenbüttel [31cdb59e746bcf0a]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::094dfa56086311ebbd5eac1f6bf848b6`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.782, F1=0.0, faith_p=0.001, cite_ok=True)
  - **Q:** Did the movies When Do You Commit Suicide? (1932 Film) and The Chaperone (2011 Film), originate from the same country?
  - **Gold:** `yes` | **Pred:** `No [8d04a6336f349e44][24303541417d78b4]`
  - **Missing Gold Chunks:** `[]`
- **`hotpotqa::5ae3fd2c5542995dadf2428f`** (`hotpotqa`, `2-hop`, route=`vector_hybrid` p=0.708, F1=1.0, faith_p=0.018, cite_ok=True)
  - **Q:** Are Ian Brown and Dee Snider both actors?
  - **Gold:** `no` | **Pred:** `No [58aeb6c3f9c9f60c]`
  - **Missing Gold Chunks:** `[]`
- **`hotpotqa::5ab3bb7b55429969a97a8198`** (`hotpotqa`, `2-hop`, route=`hybrid` p=0.63, F1=1.0, faith_p=0.234, cite_ok=True)
  - **Q:** The actor that plays Joe MacMillan in "Halt and Catch Fire" also starred with Carrie Coon in what 2017 horror film?
  - **Gold:** `The Keeping Hours` | **Pred:** `The Keeping Hours [5953de94f425b49b]`
  - **Missing Gold Chunks:** `[]`
- **`hotpotqa::5adc7f4a5542994650320d28`** (`hotpotqa`, `2-hop`, route=`hybrid` p=0.844, F1=0.0, faith_p=0.003, cite_ok=True)
  - **Q:** How many cards can a player choose from to be part of their hand in the card game that was the culmination game of the United States Poker Championship?
  - **Gold:** `seven` | **Pred:** `2 [f59ccc9a65d8bd80]`
  - **Missing Gold Chunks:** `[]`

## 3. Diagnostic Takeaways (`v2.0` $\rightarrow$ `v2.1` Delta & `v2.2` Fixes)

1. **Router Misroutes Halved (`27` $\rightarrow$ `13`, `6.0%` $\rightarrow$ `2.9%`):** Replacing `graph_only` with `hybrid_fast` (`259 ms` unreranked hybrid) recovered multi-hop recall while bypassing cross-encoder reranking on `60.4%` (`272 / 450`) of queries.
2. **Hallucinations Cut by `71.9%` (`32` $\rightarrow$ `9`, `7.1%` $\rightarrow$ `2.0%`):** Aligning `max_context_chunks=10` with `top_k=10` retrieval and enforcing missing-hop abstention pushed faithfulness from `0.7311` to `0.9667` (trading conservative abstentions on `67` queries).
3. **`【...】` Unicode Bracket Bug (`24` Citation Violations):** All 8 sampled `Citation Violation` cases emitted genuine 16-hex `chunk_id`s inside full-width brackets `【...】` (`U+3010`/`U+3011`). Normalizing `【`/`】` $\rightarrow$ `[`/`]` in `citations.py` resolves this cleanly in `v2.2`.
