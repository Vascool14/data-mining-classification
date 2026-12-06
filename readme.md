# Ghid de pregatire: Uber Ride Cancellation Prediction

Prezentarea e notebook-ul [uber_cancellation_presentation.ipynb](uber_cancellation_presentation.ipynb). Fiecare are **1–2 minute** si prezinta o sectiune (1–5). Regula: **o idee principala + un rezultat concret + o concluzie**. Nu cititi codul. Aratati graficul sau tabelul si explicati ce inseamna.

| Persoana | Sectiunea din notebook | Model |
|---|---|---|
| Persoana 1 | 1. Problem & Data (+ slide-ul de titlu) | Logistic Regression |
| Persoana 2 | 2. EDA, Feature Engineering & Preprocessing | kNN |
| Persoana 3 | 3. Decision Tree & Interpretability | Decision Tree |
| Persoana 4 | 4. Random Forest, Hyperparameter Tuning & Feature Importance | Random Forest |
| Persoana 5 | 5. XGBoost, Model Comparison & Conclusions | XGBoost |

Primele doua celule de cod (setup: imports, load, target, features, split) nu se prezinta. Persoana 2 trebuie insa sa stie ce face, pentru ca acolo e feature engineering-ul.

---

## 0 · Ce trebuie sa stie TOATA echipa

### Dataset
- **Uber Ride Analytics**: 150.000 bookings din regiunea NCR (Delhi), ian–dec 2024, 21 de coloane, fisierul `ncr_ride_bookings.csv`.
- **Booking Status**: Completed 62% · Cancelled by Driver 18% · No Driver Found 7% · Cancelled by Customer 7% · Incomplete 6%.
- Coloane importante: `Date`, `Time`, `Vehicle Type` (7 tipuri), `Pickup/Drop Location` (176 de zone), **`Avg VTAT`** (*Vehicle Time To Arrive*: minutele pana ajunge driverul la customer), `Avg CTAT` (*Customer Time To Arrive*: durata cursei), `Booking Value`, `Ride Distance`, `Payment Method`, ratings si motivele de anulare.

### Problema
- **Binary classification**: target `cancelled = 1` daca booking-ul e anulat de customer sau de driver, `0` daca e completed sau incomplete.
- Am scos *No Driver Found*. Acolo nu exista driver, deci nici VTAT: e o problema de **supply**, nu o anulare.
- Raman 139.500 rows, din care **26,9% cancelled**. Avem **class imbalance** (73/27).
- **Stratified train/test split 80/20**: 111.600 train / 27.900 test. *Stratified* = ambele seturi pastreaza proportia 73/27.

### Rezultatele finale (pe test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.512 | 0.337 | **0.838** | **0.480** | **0.668** |
| Decision Tree | 0.537 | 0.342 | 0.783 | 0.476 | 0.666 |
| Random Forest | 0.513 | 0.336 | 0.829 | 0.478 | 0.665 |
| kNN (k=51) | 0.553 | 0.316 | 0.572 | 0.407 | 0.584 |
| Logistic Regression | 0.519 | 0.276 | 0.484 | 0.351 | 0.532 |
| Dummy (majority class) | **0.731** | 0 | 0 | 0 | 0.500 |

### Metrici (definitii)
- **Confusion matrix**: TP (anulare prezisa corect), FP (false alarm), FN (anulare ratata), TN.
- **Accuracy** = (TP+TN) / total. La class imbalance **insala**: Dummy are 73% fara sa prinda nicio anulare.
- **Precision** = TP / (TP+FP): din ce am marcat „cancelled”, cat chiar a fost anulat.
- **Recall** = TP / (TP+FN): din anularile reale, cate am prins.
- **F1** = media armonica dintre precision si recall: 2·P·R / (P+R).
- **ROC-AUC**: aria de sub curba TPR vs FPR, calculata pentru toate threshold-urile. 0.5 = random guess, 1 = perfect. E metrica principala pentru ca **nu depinde de threshold**.

### Cele 3 mesaje-cheie ale proiectului
1. **Data leakage**: multe coloane lipsesc *exact* la anulari, deci „ghicesc” rezultatul. Folosite ca features, dau 100% accuracy, ceea ce e fals.
2. **VTAT e singurul feature cu semnal real.** Ora, ziua, vehiculul si zona dau un cancellation rate constant (~27%).
3. **Relatia cu VTAT are praguri (e non-liniara)**, asa ca tree-based models (~0.67 ROC-AUC) bat Logistic Regression (0.53) si kNN (0.58).

---

## Persoana 1: Problem & Data, data leakage · Logistic Regression

**Ce prezinti (≈ 1,5 min):** slide-ul de titlu (pe scurt) si sectiunea 1.

### Ce sa inveti
- **Supervised learning / classification**: inveti o functie `f(features) → clasa` din exemple etichetate (labeled data).
- **Target**: variabila pe care o prezicem (`cancelled`).
- **Data leakage**: modelul foloseste informatii care **nu ar fi disponibile in momentul predictiei**. Scorul arata excelent la testare si nu valoreaza nimic in productie.
  - La noi: `Booking Value`, `Ride Distance`, `Payment Method`, `Avg CTAT` si ratings sunt NaN **100%** pentru anulari. Motivele de anulare exista *doar* la anulari.
  - Demo din notebook: un Decision Tree care primeste doar „lipseste / nu lipseste” pentru 3 coloane obtine **100% accuracy**.
- **Logistic Regression**
  - Calculeaza o combinatie liniara `z = w·x + b` si o trece prin **sigmoid** `σ(z) = 1 / (1 + e^(−z))`, ca sa obtina o probabilitate in [0, 1].
  - Se antreneaza minimizand **log-loss** (cross-entropy), cu gradient descent sau variante ale lui.
  - **Decision boundary**-ul e un **hiperplan** (liniar).
  - `class_weight="balanced"`: erorile pe clasa rara costa mai mult (weights invers proportionale cu frecventa).
  - Avantaje: rapida, interpretabila (coeficienti / odds ratio), un bun **baseline**.
  - Dezavantaje: presupune o relatie **monotona**, deci nu prinde intervale si praguri.

### Puncte importante de spus
- „Am definit problema ca anulare *dupa* alocarea driverului, ca sa folosim doar ce se stie in acel moment.”
- „Heatmap-ul arata leakage-ul: missing values coincid perfect cu statusul.”
- „Baseline-ul are ROC-AUC 0.53, aproape random guess. Nu inseamna ca nu exista semnal, ci ca semnalul **nu e liniar**.” Apoi dai cuvantul Persoanei 2.

### Intrebari posibile
- *De ce nu folositi Booking Value?* Se completeaza doar daca cursa a avut loc, deci e leakage.
- *De ce ati scos No Driver Found?* Nu exista driver, deci nici VTAT. E alta problema (lipsa de supply), nu o decizie de anulare.
- *Ce e un baseline?* Un model simplu cu care comparam. Daca un model complex nu il bate, nu se justifica.

---

## Persoana 2: EDA, Feature Engineering, Preprocessing · kNN

**Ce prezinti (≈ 1,5 min):** sectiunea 2 (cele 3 grafice) si kNN.

### Ce sa inveti
- **EDA (Exploratory Data Analysis)**: analiza vizuala si statistica a datelor inainte de modelare.
- **Feature engineering**: construirea de features noi din coloanele brute (in celula de setup).
  - din `Date` + `Time`: `hour`, `day_of_week`, `month`, `is_weekend`, `is_peak` (8–10, 17–20).
  - `same_zone` = pickup si drop in aceeasi zona.
  - **Frequency encoding** pentru zone: fiecare zona e inlocuita cu frecventa ei. 176 de categorii devin un singur numar, in loc de 176 de coloane one-hot. Frecventele se calculeaza **doar pe train**, ca sa nu apara leakage.
- **One-Hot Encoding** pentru `Vehicle Type`: o coloana 0/1 pentru fiecare categorie.
- **StandardScaler**: `(x − mean) / std`. Features ajung pe aceeasi scara, ceea ce conteaza pentru kNN si Logistic Regression.
- **Class imbalance**: solutii posibile sunt class weights, **undersampling** (reduci clasa majoritara), oversampling si SMOTE.
- **kNN (k-Nearest Neighbors)**
  - Pentru un punct nou cauta cei **k nearest neighbors** (distanta euclidiana) si face **majority vote**.
  - **Lazy learner**: nu invata parametri, memoreaza train set-ul. Predictia e lenta (calculeaza distante catre toate punctele).
  - k mic inseamna overfitting (sensibil la zgomot), k mare inseamna underfitting. Am ales **k = 51** (impar, ca sa nu existe egalitate la vot).
  - Pentru ca **nu are class_weight**, am facut **undersampling** pe train la 50/50.
  - Problema principala: **features irelevante** (ora, zona etc.) conteaza in distanta la fel de mult ca VTAT si dilueaza semnalul. Asa se explica ROC-AUC 0.58 (*curse of dimensionality*).

### Puncte importante de spus
- „Cancellation rate-ul e constant pe ora si pe tip de vehicul, in jur de 27%.”
- „VTAT e singurul feature puternic, dar **non-monoton**: ≤ 3 min ~2% anulari, 3–12 min ~30%, 12–15 min ~9%, peste 15 min **100%**.”
- „kNN depinde total de scaling si de alegerea features. Aici features irelevante il incurca: ROC-AUC 0.58.”

### Intrebari posibile
- *De ce nu one-hot pe zone?* 176 de coloane rare (sparse). Pentru kNN distantele devin aproape egale, iar dimensionalitatea explodeaza.
- *De ce undersampling, nu SMOTE?* E simplu, rapid si face kNN-ul de ~2 ori mai rapid. SMOTE ar genera puncte sintetice.
- *Cum alegi k?* Prin cross-validation. Regula empirica e k ≈ √n, ales impar.

---

## Persoana 3: Decision Tree & Interpretability

**Ce prezinti (≈ 1,5 min):** sectiunea 3: rezultatul si graficul "Decision rules".

### Ce sa inveti
- **Decision Tree**: model de tip if / else. Fiecare nod intern testeaza un feature (`VTAT ≤ 12.05?`), iar fiecare frunza (leaf) da o clasa sau o probabilitate.
- **Constructie (CART)**: greedy, top-down. La fiecare nod alege split-ul care **reduce cel mai mult impurity**.
  - **Gini impurity** = 1 − Σ pᵢ² (0 = nod pur).
  - **Entropy** = −Σ pᵢ log₂ pᵢ. **Information gain** = entropy-ul parintelui − media ponderata a entropy-ului copiilor (ID3 / C4.5).
- **Overfitting**: un tree neconstrans memoreaza datele. Se controleaza prin:
  - **pre-pruning**: `max_depth=5`, `min_samples_leaf=200` (le-am folosit pe acestea);
  - **post-pruning**: cost-complexity pruning (`ccp_alpha`).
- Avantaje: **interpretabil**, nu are nevoie de scaling, prinde **praguri si non-linearitati**, lucreaza cu features mixte.
- Dezavantaje: instabil (o mica schimbare in date poate da alt tree), **variance** mare. Asta duce natural la Random Forest.

### Puncte importante de spus
- „Doar trecand de la un model liniar la un tree, ROC-AUC creste de la 0.53 la **0.67**.”
- Citeste regulile din grafic (`value = [% completed, % cancelled]`):
  - **VTAT > 15 min**: 100% cancelled (2,5% din bookings).
  - **12–15 min**: doar ~9% cancelled.
  - **3–12 min**: ~30%.
  - **≤ 3 min**: ~2%.
- „Asta e valoarea unui tree: regula se poate da direct echipei de business, fara niciun calcul.”

### Intrebari posibile
- *De ce e risc mai mic la 12–15 decat la 10–12?* Din date: anularile driverilor apar doar pentru VTAT ≤ 12, iar ale customerilor pentru 5–20. Datasetul e partial **sintetic**, generat pe intervale.
- *Gini sau entropy?* Dau rezultate foarte apropiate in practica. Gini e mai rapid (nu calculeaza logaritmi).
- *Ce face `class_weight="balanced"` la tree?* Pondereaza exemplele din clasa rara la calculul impurity-ului.
- *De ce graficul e un tree separat, doar pe VTAT?* Ca regulile sa fie citibile direct in minute (modelul evaluat foloseste features scalate).

---

## Persoana 4: Random Forest, Hyperparameter Tuning, Feature Importance

**Ce prezinti (≈ 1,5 min):** sectiunea 4: GridSearch, rezultatul si graficul de feature importance.

### Ce sa inveti
- **Ensemble learning**: combini mai multe modele slabe sau instabile intr-unul mai bun.
- **Bagging (Bootstrap AGGregatING)**: fiecare tree e antrenat pe un **bootstrap sample** (extras cu inlocuire, de aceeasi marime). Predictia finala = **majority vote** sau media probabilitatilor.
- **Random Forest** = bagging + la fiecare split se ia in calcul doar un **subset random de features** (`max_features`, implicit √p). Asta decoreleaza trees.
- Bagging-ul **reduce variance** fara sa creasca bias-ul. Reaminteste **bias–variance tradeoff**.
- **OOB (Out-Of-Bag)**: ~37% din date nu intra in bootstrap sample-ul unui tree si pot fi folosite drept validare „gratuita”.
- **Hyperparameters** = setari alese *inainte* de training (spre deosebire de parameters, care se invata): `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`.
- **GridSearchCV**: incearca toate combinatiile din grid si evalueaza fiecare cu **k-fold cross-validation**.
  - **k-fold CV**: imparti train set-ul in k fold-uri, antrenezi pe k−1, validezi pe cel ramas si repeti de k ori. Media scorurilor e estimarea finala.
  - Grid-ul nostru: `max_depth ∈ {6, 10, 14}` × `min_samples_leaf ∈ {20, 100}`, **5-fold**, scoring ROC-AUC, pe un subsample de 30k rows (pentru viteza).
  - Best: **max_depth = 14, min_samples_leaf = 100** (CV ROC-AUC 0.657). Pe test: ROC-AUC **0.665**, recall **0.83**.
  - Test set-ul nu se foloseste la tuning, altfel ar fi tot un fel de leakage.
- **Feature importance (MDI / Gini importance)**: cat reduce fiecare feature impurity-ul, insumat pe toate trees. Limita: favorizeaza features cu multe valori distincte. Alternativa e **permutation importance**.

### Puncte importante de spus
- „**VTAT are ~0.9 din importanta totala**. Restul features sunt practic zgomot, ceea ce confirma EDA-ul.”
- „Random Forest nu bate semnificativ Decision Tree-ul simplu. Cand avem un singur feature puternic, un tree il prinde deja. **Limita vine din date, nu din algoritm.**”

### Intrebari posibile
- *Diferenta dintre bagging si boosting?* Bagging: trees **in paralel**, independente, reduce variance. Boosting: trees **secventiale**, fiecare corecteaza erorile precedentului, reduce bias.
- *De ce nu GridSearch pe tot setul?* Cost computational: 6 combinatii × 5 folds = 30 de training-uri. Pentru selectie, un subsample e suficient.
- *De ce subset random de features?* Fara el, toate trees ar alege mereu VTAT primul si ar fi corelate. Media unor modele corelate nu reduce variance.

---

## Persoana 5: XGBoost, Model Comparison, Conclusions

**Ce prezinti (≈ 2 min):** sectiunea 5: XGBoost, tabelul comparativ, ROC curves, confusion matrix si concluziile.

### Ce sa inveti
- **Boosting**: weak learners (trees mici) construite **secvential**. Fiecare tree nou invata **reziduurile** (gradientul loss function-ului) ensemble-ului de pana atunci. Predictia = suma ponderata a trees.
- **Gradient Boosting**: optimizeaza loss function-ul prin gradient descent „in spatiul functiilor”.
- **XGBoost (eXtreme Gradient Boosting)**: implementare optimizata, cu:
  - regularizare **L1 / L2** pe leaves (anti-overfitting);
  - `learning_rate` (shrinkage): fiecare tree contribuie putin (0.05 la noi), deci e nevoie de multe trees (300);
  - `subsample` / `colsample_bytree` (0.8): sampling random de rows si coloane, ca la Random Forest;
  - `scale_pos_weight` = #negatives / #positives ≈ 2.7, pentru class imbalance;
  - trateaza nativ missing values si e foarte rapid (paralelizare, histograme).
- **ROC curve**: TPR (recall) vs FPR = FP / (FP+TN), pentru toate threshold-urile. ROC-AUC = probabilitatea ca un booking anulat ales random sa primeasca un scor mai mare decat unul completed ales random.
- **Decision threshold** (0.5 implicit) se poate muta: un threshold mai mare da precision mai mare si recall mai mic. Se alege dupa **costul de business** (cat costa un false positive fata de un false negative).

### Puncte importante de spus
- „Tabelul: **XGBoost e primul** (ROC-AUC 0.668, F1 0.48, recall 0.84), dar foarte aproape de Decision Tree si Random Forest.”
- „**Atentie la accuracy**: Dummy are 73% fara sa prinda nicio anulare. De aceea ne uitam la Recall, F1 si ROC-AUC.”
- „Confusion matrix: prindem **6.284 din 7.500 de anulari** (84%), cu pretul a ~12.400 de false positives. Pentru o actiune ieftina (de exemplu, realocarea driverului) e acceptabil.”
- **Concluzii:**
  1. data leakage e capcana principala;
  2. tree-based models bat modelele liniare si kNN pentru ca relatia e non-liniara;
  3. VTAT e factorul decisiv;
  4. **recomandare de business**: daca ETA > 15 min, realoca alt driver sau ofera un discount (peste 15 min anuleaza 100%; intre 12 si 15 min riscul e mic, ~9%);
  5. next steps: istoricul customer-ului, trafic, vreme, dynamic pricing.

### Intrebari posibile
- *De ce ROC-AUC-ul e doar 0.67?* Singurul semnal e VTAT, iar intervalele se suprapun (booking-urile anulate si cele completed au VTAT in acelasi interval, 3–12 min). Datasetul e partial sintetic. Fara features noi, niciun algoritm nu poate face mult mai bine.
- *Ce ai face ca sa cresti precision?* Ridici threshold-ul (de exemplu 0.6–0.7) sau adaugi features (istoricul de anulari al customer-ului).
- *De ce nu deep learning?* Pe date tabelare mici, boosting-ul e de obicei cel mai bun. O retea neuronala n-ar avea de unde sa extraga semnal care nu exista in date.