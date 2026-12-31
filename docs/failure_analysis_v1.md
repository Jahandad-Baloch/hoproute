# HopRoute Failure Analysis (`test`, `n = 450`)

Generated via `scripts/export_failures.py` over the `learned_router` (`@champion` v1) pipeline.

## 1. Failure Taxonomy Distribution

| Failure Category | Count | Share of Split | Root Cause & Mitigation |
| :--- | :---: | :---: | :--- |
| **Retrieval Gap (Multi-Hop / Bridge)** | 146 | 32.4% | Even `always-hybrid_rerank` missed >=1 gold paragraph (predominantly 3-4 hop `MuSiQue` chains). Mitigation: iterative hop expansion / query decomposition for 3+ hop queries. |
| **Strict EM / Formatting Mismatch** | 41 | 9.1% | Semantic match (`F1 >= 0.50`, `faithful=1`), differing only in punctuation/aliases vs. gold span. |
| **Abstention / Synthesis Miss** | 35 | 7.8% | All gold chunks present in top-10, yet generator abstained or scored `Token F1 < 0.50`. |
| **Faithfulness / Hallucination** | 32 | 7.1% | All gold chunks retrieved, but Decision Judge flagged unsupported claim (`faithful=0`). Mitigation: tighten abstention threshold or cross-check against `human_faithful` calibration. |
| **Router Misroute** | 27 | 6.0% | Surface query features routed to `vector_hybrid`/`graph`, missing bridges `hybrid_rerank` recovered. Mitigation: replace `graph_only` branch with unreranked `hybrid` (`205 ms`) or add score-margin cascade. |
| **Citation Violation** | 16 | 3.6% | Answer omitted brackets or cited an ID outside the retrieved context pool. |

## 2. Sample Failure Cases (Up to 50 Annotated Rows)

### Retrieval Gap (Multi-Hop / Bridge)

- **`musique::3hop1__831162_831637_91775`** (`musique`, `3-hop`, route=`hybrid` p=0.852, F1=1.0, faith_p=0.148, cite_ok=True)
  - **Q:** What does SEAL stand for in the military group that is part of the military branch that operates USS Dour?
  - **Gold:** `Sea, Air, and Land` | **Pred:** `SEA, Air, and Land [1e0c4ceb4f27e737]`
  - **Missing Gold Chunks:** `['65c9788d789ec657']`
- **`musique::4hop3__630723_88460_30152_20999`** (`musique`, `4-hop`, route=`hybrid` p=0.56, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** How were people from whom new coins were a proclamation of independence by the Somali Muslim Ajuran Empire expelled from the natural boundary between Thailand and Phommathat's country of citizenship?
  - **Gold:** `The dynasty regrouped and defeated the Portuguese` | **Pred:** `ABSTAIN: insufficient evidence`
  - **Missing Gold Chunks:** `['47df8e0db4dc690b', '639450905f6d9eea', 'af2a05657ec57ce5']`
- **`musique::4hop2__567956_14670_8987_8974`** (`musique`, `4-hop`, route=`hybrid` p=0.831, F1=1.0, faith_p=0.997, cite_ok=True)
  - **Q:** A country's military branch, which in the US contains the Air Defense Artillery, was unprepared for the invasion of the country that experienced a normalization period. The unprepared country was the only communist country to have an embassy where?
  - **Gold:** `Alfredo Stroessner's Paraguay` | **Pred:** `Alfredo Stroessner's Paraguay [9cda711665c21133]`
  - **Missing Gold Chunks:** `['164c58a602aaad8e', '87250155b839b9f7']`
- **`musique::4hop1__152562_5274_458768_33637`** (`musique`, `4-hop`, route=`hybrid` p=0.854, F1=0.0, faith_p=0.516, cite_ok=True)
  - **Q:** How many ethnic minorities were looked at differently in the city where the headquarters of the only group larger than Vilaiyaadu Mankatha's record label is located?
  - **Gold:** `two` | **Pred:** `Han Chinese [2e665cb5c3cb915d]`
  - **Missing Gold Chunks:** `['54bb8cfff569dcc7', 'e3d76765fa45c676', 'fc9aeeea188d445a']`
- **`musique::3hop1__506062_792411_51423`** (`musique`, `3-hop`, route=`hybrid` p=0.854, F1=0.0, faith_p=0.035, cite_ok=True)
  - **Q:** What is the name of the castle in the place of birth of the performer of When I Was a Boy?
  - **Gold:** `Casa Loma` | **Pred:** `Roy Castle [33599857074b50fb]`
  - **Missing Gold Chunks:** `['67ad15049de1d345', '8cb823654d227dd9']`
- **`musique::2hop__256778_131879`** (`musique`, `2-hop`, route=`graph` p=0.565, F1=0.0, faith_p=0.423, cite_ok=True)
  - **Q:** Which is the body of water by the birthplace of Christopher Harris?
  - **Gold:** `River Great Ouse` | **Pred:** `Galveston Bay [8662fa738495fdc8]`
  - **Missing Gold Chunks:** `['13b4fedb6ddb7e81', '90517367fe42c1e1']`
- **`musique::4hop1__166471_49925_13759_736921`** (`musique`, `4-hop`, route=`hybrid` p=0.591, F1=0.0, faith_p=0.192, cite_ok=True)
  - **Q:** In what state is the district where the one who wanted to reform and address the institution behind the religion of Egidio Vagnozzi preached a sermon?
  - **Gold:** `Saxony-Anhalt` | **Pred:** `Pennsylvania [4c0024ffabe3e37c]`
  - **Missing Gold Chunks:** `['64456e3d963131ef', '8861e2235ed71af5', '9cfdfc6646ac6542']`
- **`musique::4hop1__93661_59747_211319_557671`** (`musique`, `4-hop`, route=`hybrid` p=0.915, F1=0.4, faith_p=0.045, cite_ok=True)
  - **Q:** Which county shares a border with the county where the most populous city in the state where season 8 of The Walking Dead was filmed is located?
  - **Gold:** `Presque Isle County` | **Pred:** `Allen County [b2e6ae7b7d0a83a1]`
  - **Missing Gold Chunks:** `['069bd6ff8966891a', 'dae3bc4884c612e2', 'f63f1467ec4d1933']`

### Strict EM / Formatting Mismatch

- **`musique::3hop2__326964_7861_7713`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.536, F1=0.8, faith_p=0.996, cite_ok=True)
  - **Q:** How long had the city containing some of the finest and oldest museums in China been the capitol city of Yaxing Coach's headquarters location?
  - **Gold:** `about 400 years` | **Pred:** `400 years [df7423fc5f8b9e4c]`
  - **Missing Gold Chunks:** `[]`
- **`musique::3hop1__68732_39743_24526`** (`musique`, `3-hop`, route=`hybrid` p=0.635, F1=0.8, faith_p=0.622, cite_ok=True)
  - **Q:** What is the average winter daytime temperature in the region where Richmond is found, in the state where the Battle of Fredericksburg was fought?
  - **Gold:** `upper 40s–lower 50s °F` | **Pred:** `upper 40s–lower 50s °F (8–12 °C) [89104695e2931c7e]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__734057_88628`** (`musique`, `2-hop`, route=`graph` p=0.531, F1=0.8, faith_p=0.999, cite_ok=True)
  - **Q:** Who did the cast member of Rooster Cogburn play in True Grit?
  - **Gold:** `U.S. Marshal Rooster Cogburn` | **Pred:** `U.S. Marshal Reuben J. "Rooster" Cogburn [48e980c5a9d8b9db]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__81379_84616`** (`musique`, `2-hop`, route=`hybrid` p=0.619, F1=0.87, faith_p=0.999, cite_ok=True)
  - **Q:** For what did the singer of the original version of Moon River win a Tony award?
  - **Gold:** `for Best Performance by a Leading Actress in a Play in Ondine` | **Pred:** `1954 Tony Award for Best Performance by a Leading Actress in a Play in Ondine [0c0a97c949e0e711]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__17827_54024`** (`musique`, `2-hop`, route=`hybrid` p=0.554, F1=0.571, faith_p=0.999, cite_ok=True)
  - **Q:** Which king sold part of the Crown Freehold and commissioned a bible translation?
  - **Gold:** `King James I of England` | **Pred:** `James I [25664b14a6b1f343], [368a24ee443a9d40]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::1a3535d20bdd11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.635, F1=0.5, faith_p=0.999, cite_ok=True)
  - **Q:** Which award the composer of film Howrah Bridge (Film) earned?
  - **Gold:** `Filmfare Award` | **Pred:** `Filmfare Award for Best Music Director [cf1f7ea41c8cec30]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::3581ccec0bdd11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.767, F1=0.5, faith_p=1.0, cite_ok=True)
  - **Q:** Which country the director of film Thundering Mountains is from?
  - **Gold:** `Serbian` | **Pred:** `Serbian and Yugoslav [928956d1561e976b]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::27ded5940bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.443, F1=0.5, faith_p=0.547, cite_ok=True)
  - **Q:** Who is Henry Raspe, Landgrave Of Thuringia's paternal grandfather?
  - **Gold:** `Louis II` | **Pred:** `Louis IV [a3f9b4d7c8e36043]`
  - **Missing Gold Chunks:** `[]`

### Abstention / Synthesis Miss

- **`musique::2hop__145220_58439`** (`musique`, `2-hop`, route=`hybrid` p=0.581, F1=0.2, faith_p=0.874, cite_ok=True)
  - **Q:** Notre Dame is located is what section of Camille Cottin's birthplace?
  - **Gold:** `The Île de la Cité` | **Pred:** `Place du Parvis de Notre - Dame [7896b956473f5107]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__198650_84856`** (`musique`, `2-hop`, route=`hybrid` p=0.649, F1=0.286, faith_p=0.887, cite_ok=True)
  - **Q:** When does the new season start for the show starring the author of True Story: A Novel?
  - **Gold:** `January 20, 2017` | **Pred:** `20 February 21, 2003 [bf911afda82a88b4]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__80_59409`** (`musique`, `2-hop`, route=`hybrid` p=0.784, F1=0.0, faith_p=0.992, cite_ok=True)
  - **Q:** Who was the artist who did a duet with Beyonce in the single "Deja Vu" talking about in the song "Cry"?
  - **Gold:** `three different relationships he had in the past` | **Pred:** `Jay - Z [292195d9e4442e40]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__249867_557232`** (`musique`, `2-hop`, route=`graph` p=0.549, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** Which country is the Desert Forest Golf Club located in?
  - **Gold:** `Maricopa County` | **Pred:** `United States [6fbd094f8ae0854f]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::6faa79ee0bda11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`hybrid` p=0.491, F1=0.154, faith_p=0.999, cite_ok=True)
  - **Q:** What is the award that the performer of song The Hardest Part Is The Night received?
  - **Gold:** `Rock and Roll Hall of Fame` | **Pred:** `Award of Merit at the American Music Awards [bc9b523cff9e0ef5]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::08a0a8ee0bdb11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.728, F1=0.333, faith_p=0.999, cite_ok=True)
  - **Q:** What is the place of birth of Jorge Sapag's father?
  - **Gold:** `Mayrouba` | **Pred:** `Mayrouba, in the Keserwan District, Lebanon [4e1f3bc141cb34e3]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::7a93fcee0bdb11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.419, F1=0.0, faith_p=0.982, cite_ok=True)
  - **Q:** Where did the composer of film Edavazhiyile Poocha Minda Poocha graduate from?
  - **Gold:** `Presidency College` | **Pred:** `He had his schooling at P.S. High School, Chennai. [a342bef5dce74b13]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::b3f0c5ce0bdd11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.565, F1=0.0, faith_p=1.0, cite_ok=True)
  - **Q:** What nationality is Florent Of Hainaut's mother?
  - **Gold:** `Germany` | **Pred:** `Dutch [e8dfb7e59da25f3c]`
  - **Missing Gold Chunks:** `[]`

### Faithfulness / Hallucination

- **`musique::3hop1__558449_503371_21711`** (`musique`, `3-hop`, route=`hybrid` p=0.786, F1=1.0, faith_p=0.05, cite_ok=True)
  - **Q:** When was the Palau de la Generalitat built in the city in which died the man called Martin of the region of Spain where Malanquilla is located?
  - **Gold:** `built in the 15th century` | **Pred:** `built in the 15th century [c9525d877802b857]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__128342_375952`** (`musique`, `2-hop`, route=`graph` p=0.505, F1=1.0, faith_p=0.281, cite_ok=True)
  - **Q:** In which county is the city of KABG located?
  - **Gold:** `Santa Barbara County` | **Pred:** `Santa Barbara County [d87733bfdb9fa76e]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__28287_89399`** (`musique`, `2-hop`, route=`hybrid` p=0.382, F1=0.0, faith_p=0.013, cite_ok=True)
  - **Q:** Who is the voice of the character in Spongebob Squarepants with the same name as the creature that annelid larvae live like?
  - **Gold:** `Mr. Lawrence` | **Pred:** `Perch Perkins [9322bfb2d93e7e0c]`
  - **Missing Gold Chunks:** `[]`
- **`musique::2hop__58168_1783`** (`musique`, `2-hop`, route=`hybrid` p=0.706, F1=0.0, faith_p=0.016, cite_ok=True)
  - **Q:** Who was the mayor of New York during the time when the US had its highest unemployment rate?
  - **Gold:** `Fiorello La Guardia` | **Pred:** `Bill de Blasio [96d362f67f24a566]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::aef8b45408af11ebbd83ac1f6bf848b6`** (`2wiki`, `4-hop`, route=`graph` p=0.515, F1=0.0, faith_p=0.006, cite_ok=True)
  - **Q:** Are both directors of films Naane Ennul Illai and Smart City (Film) from the same country?
  - **Gold:** `yes` | **Pred:** `no [4beacb2496bded1f] [4d25131315451e33]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::0535ede408b211ebbd85ac1f6bf848b6`** (`2wiki`, `4-hop`, route=`graph` p=0.688, F1=0.0, faith_p=0.003, cite_ok=True)
  - **Q:** Which film has the director who is older than the other, Silver Skates or Ginevra Degli Almieri?
  - **Gold:** `Ginevra Degli Almieri` | **Pred:** `Silver Skates [230aaa57dd1d42b4]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::ec9995820bdc11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.747, F1=0.0, faith_p=0.006, cite_ok=True)
  - **Q:** Which country Meketaten's mother is from?
  - **Gold:** `Ancient Egypt` | **Pred:** `Egyptian [c9f1a2804c0a66dc]`
  - **Missing Gold Chunks:** `[]`
- **`2wiki::8d62000a08ea11ebbda7ac1f6bf848b6`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.917, F1=0.0, faith_p=0.007, cite_ok=True)
  - **Q:** Who is younger, Sarah Long or Luigi Ruspoli?
  - **Gold:** `Sarah Long` | **Pred:** `Luigi Ruspoli [233f5730259bbbd0]`
  - **Missing Gold Chunks:** `[]`

### Router Misroute

- **`musique::2hop__501624_181960`** (`musique`, `2-hop`, route=`graph` p=0.775, F1=0.0, faith_p=0.349, cite_ok=True)
  - **Q:** Where did the painter of The Mud Bath study?
  - **Gold:** `Slade School of Art` | **Pred:** `London Group [2104f8dea969204a]`
  - **Missing Gold Chunks:** `['f8c768b62da5673d']`
- **`musique::3hop1__106313_443779_52195`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.526, F1=0.0, faith_p=0.011, cite_ok=True)
  - **Q:** Who is president of the newly declared independent country that is part of the Commission of Truth and Friendship with the country where Opor originated?
  - **Gold:** `Francisco Guterres` | **Pred:** `Xanana Gusmão [57a2bd46e2823aee]`
  - **Missing Gold Chunks:** `['6ad5076e4308d5a0']`
- **`musique::2hop__132469_533882`** (`musique`, `2-hop`, route=`graph` p=0.573, F1=0.0, faith_p=0.981, cite_ok=True)
  - **Q:** Which company followed the company that made AAM-N-4 Oriole?
  - **Gold:** `Martin Marietta` | **Pred:** `Bell Aircraft [19bfeef0fd48b451]`
  - **Missing Gold Chunks:** `['2b04a8c459f883a2']`
- **`musique::2hop__864101_135373`** (`musique`, `2-hop`, route=`vector_hybrid` p=0.393, F1=0.0, faith_p=0.852, cite_ok=True)
  - **Q:** What is the body of water that St. Matthew Island located in named after?
  - **Gold:** `Vitus Bering` | **Pred:** `Sarichef Strait [4af7c7a7ce4525b6]`
  - **Missing Gold Chunks:** `['75aa628caa43b28c']`
- **`musique::2hop__13592_85544`** (`musique`, `2-hop`, route=`graph` p=0.422, F1=0.0, faith_p=0.002, cite_ok=True)
  - **Q:** How many games do team in the league where Barcelona won titles in 1948 and 1949 play?
  - **Gold:** `38` | **Pred:** `62 teams have competed in La Liga since its inception [ecc79a5dd0ee9c12].`
  - **Missing Gold Chunks:** `['51f8d01c68e8c3f8', '82a49b688e679821']`
- **`2wiki::77fc4f840bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.425, F1=0.25, faith_p=0.045, cite_ok=True)
  - **Q:** Who is the paternal grandmother of Archduke Ferdinand Karl Joseph Of Austria-Este?
  - **Gold:** `Maria Theresa of Austria` | **Pred:** `Infanta Blanca of Spain [760e7481890a7081]`
  - **Missing Gold Chunks:** `['8cb518927853034b', 'c5dea4d42c53f292']`
- **`2wiki::655987360bdb11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`graph` p=0.764, F1=0.0, faith_p=0.165, cite_ok=True)
  - **Q:** Where was the father of Ferdinand Zvonimir Von Habsburg born?
  - **Gold:** `Starnberg` | **Pred:** `Würzburg, Bavaria [9861dc4eee1b735c]`
  - **Missing Gold Chunks:** `['844b5f8941531ba7', 'ce6adb7bdbecd251']`
- **`2wiki::6c14c5ca0bb011ebab90acde48001122`** (`2wiki`, `2-hop`, route=`vector_hybrid` p=0.751, F1=0.182, faith_p=0.06, cite_ok=True)
  - **Q:** Who is the paternal grandmother of Princess Elisabeth Of Waldeck And Pyrmont?
  - **Gold:** `Princess Emma of Anhalt-Bernburg-Schaumburg-Hoym` | **Pred:** `George Victor, Prince of Waldeck and Pyrmont [e92031bb042eca77]`
  - **Missing Gold Chunks:** `['856bc93aa2548953']`

### Citation Violation

- **`musique::4hop3__519729_88460_30152_20999`** (`musique`, `4-hop`, route=`hybrid` p=0.556, F1=0.333, faith_p=0.423, cite_ok=False)
  - **Q:** How were the people from whom the new coins were a proclamation of independence by the Somali Muslim Ajuran Empire expelled from the country between Thailand and Tham Non's country?
  - **Gold:** `The dynasty regrouped and defeated the Portuguese` | **Pred:** `The Portuguese`
  - **Missing Gold Chunks:** `['2aba4a929bdd097a', 'af2a05657ec57ce5']`
- **`musique::3hop1__6362_14336_21111`** (`musique`, `3-hop`, route=`vector_hybrid` p=0.511, F1=0.0, faith_p=0.148, cite_ok=False)
  - **Q:** The population of the country that worked with the outfit behind Man in Space Soonest numbers how much?
  - **Gold:** `6 million` | **Pred:** `248,532 [c5c47ec689ebfed0f]`
  - **Missing Gold Chunks:** `['2307d9142a05130e', '750888afb51beaa0']`
- **`musique::2hop__123509_5385`** (`musique`, `2-hop`, route=`hybrid` p=0.428, F1=0.0, faith_p=0.998, cite_ok=False)
  - **Q:** How many people work in the university that is related with Mark F. Green?
  - **Gold:** `11,900` | **Pred:** `The context does not contain enough evidence to answer.`
  - **Missing Gold Chunks:** `['b83184b2a4aa0a6f']`
- **`musique::4hop1__343844_17130_70784_79935`** (`musique`, `4-hop`, route=`hybrid` p=0.489, F1=0.0, faith_p=0.234, cite_ok=False)
  - **Q:** When was the region immediately north of the region where Urim's country is located and the Persian Gulf created?
  - **Gold:** `1930` | **Pred:** `2 August 199028`
  - **Missing Gold Chunks:** `['03be3ee954ba35fb', '1c40f6a73d0890c9', '615217045e78acde', 'b83f8ffb3c3277e8']`
- **`musique::2hop__510860_22402`** (`musique`, `2-hop`, route=`hybrid` p=0.393, F1=0.429, faith_p=0.999, cite_ok=False)
  - **Q:** How many students attend the school that employs Roberto Andorno?
  - **Gold:** `nearly 25,000` | **Pred:** `University of Zurich (Switzerland) - no student enrollment number provided in the context.`
  - **Missing Gold Chunks:** `['5517a5bedc2b6323']`
- **`musique::2hop__36269_63853`** (`musique`, `2-hop`, route=`vector_hybrid` p=0.458, F1=0.0, faith_p=0.001, cite_ok=False)
  - **Q:** What is the source of the river Orlam clans crossed to migrate to Namibia?
  - **Gold:** `Thaba Putsoa` | **Pred:** `Orange River [e838c198a4b1ff06]`
  - **Missing Gold Chunks:** `[]`
- **`musique::4hop1__567737_141375_458768_33637`** (`musique`, `4-hop`, route=`hybrid` p=0.852, F1=0.0, faith_p=0.022, cite_ok=False)
  - **Q:** How many ethnic minorities were looked at differently in the city where the headquarters of the company that Study in Brown's record label is a part of?
  - **Gold:** `two` | **Pred:** `Zomba Records`
  - **Missing Gold Chunks:** `['54bb8cfff569dcc7', '689697d1224e3be8', 'e3d76765fa45c676']`
- **`2wiki::f05f4efc0bda11eba7f7acde48001122`** (`2wiki`, `2-hop`, route=`hybrid` p=0.556, F1=0.0, faith_p=0.001, cite_ok=False)
  - **Q:** What is the place of birth of Carolyn Wright's husband?
  - **Gold:** `Victoria` | **Pred:** `Perth [c4b4683a968dd016]`
  - **Missing Gold Chunks:** `['0d83968ad2778a34']`

---

## 3. Diagnostic Takeaways & `v2.1` Remediation Roadmap

1. **Retrieval Gaps (`32.4%`) Dominate Multi-Hop Errors:** Nearly all `Retrieval Gap` errors occur on 3–4 hop `MuSiQue` bridge chains (`4hop1__152562...`, `4hop3__630723...`) where single-shot retrieval cannot surface intermediate entities absent from the query text. *Mitigation:* add iterative query decomposition for `hop_count >= 3` queries.
2. **Replace `graph_only` Branch with Unreranked `hybrid` (`205.4 ms`):** Most `Router Misroute` (`6.0%`) failures occur when `learned_router` routes 2-hop queries to standalone `graph` (`501624_181960`, `13592_85544`, `2wiki::65598736`). Routing those queries to unreranked `hybrid` (`205.4 ms` p95, `0.6044` Full-Support@10) recovers recall without paying cross-encoder rerank latency.
3. **Align `max_context_chunks` with `eval_k=10` & Tighten Abstention Parsing:** Aligning generator/judge context from `8` $\rightarrow$ `10` chunks eliminates rank 9–10 false hallucinations (`558449_503371_21711`), while matching prose abstention phrases (*"does not contain enough evidence"*) in `is_abstention()` prevents truthful abstentions (`123509_5385`, `510860_22402`) from counting as citation violations.
4. **Normalize Post-Synthesis Conciseness:** `9.1%` of queries (`41` cases) are semantically right (`F1 >= 0.50`, `faithful=1`) and fail strict `EM` solely due to parenthetical context (`Mayrouba, in the Keserwan District, Lebanon` vs. `Mayrouba`) or unit variants.