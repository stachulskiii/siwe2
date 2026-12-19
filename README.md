# Modułowy model turbiny gazowej

Projekt rozwija `model2_szczegolowy.ipynb` na podstawie danych z `df_tags_anonymized.csv`. Starszy model i interfejs pozostają w `dane_turbina.ipynb` oraz `index2.html`. Nowy model oraz aplikacja są w `modular_model.py` i `app.py`.

## Uruchomienie

Na tym komputerze zainstalowano oficjalnego Pythona 3.14.11. Otwórz nowy terminal w VS Code i uruchom:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

VS Code wskazuje interpreter `.venv\\Scripts\\python.exe`. Instalator dodał oficjalnego Pythona do `PATH` użytkownika; ustawiono też `PYTHONUTF8=1`. Po zmianie `PATH` trzeba otworzyć nowy terminal lub ponownie uruchomić VS Code.

**Stan na tym komputerze:** interpreter, `pip` i środowisko `.venv` działają. Wcześniejsza wersja modelu importowała `scikit-learn`, którego moduł `_openmp_helpers` blokowała polityka Windows Application Control. Model używa teraz własnej regresji wielomianowej opartej na NumPy. Pełne wykonanie aplikacji w teście Streamlit zakończyło się bez wyjątku. Jeśli Windows blokuje inny moduł binarny na danym koncie, zmiana `PATH` ani `PYTHONUTF8` nie usuwa blokady polityki.

Notatnik `model2_szczegolowy.ipynb` należy uruchamiać od pierwszej komórki w tym samym katalogu. Aplikacja przy pierwszym uruchomieniu trenuje modele na lokalnym pliku CSV, a następnie przechowuje je w pamięci sesji Streamlit.

## Dane wejściowe

Jeden plik CSV zawiera kolumny `Godzina`, `Zapotrz_MW`, `Cena_PLN_MWh`, `T_amb_C`. Każdy wiersz odpowiada jednej godzinie. Przykład znajduje się w `profil_dobowy_przyklad.csv`; aplikacja pozwala go pobrać i zastąpić własnym plikiem. Solver interpretuje cenę jako PLN/MWh **według LHV** (dolnej wartości opałowej), bo taka jest podstawa modelowej sprawności. W polskich rozliczeniach gazu MWh może być oparte na **cieple spalania (HHV)**; przed analizą finansową trzeba przeliczyć podstawę ceny według danych dostawcy. [Opis zasady rozliczenia energii gazu](https://www.tauron.pl/-/media/offer-documents/gaz/dokumenty-odnowienia-gaz/gaz_zasady_przeliczania_m3_na_kwh.ashx).

W każdej zakładce znajduje się zsynchronizowany suwak przesunięcia temperatury profilu. Wartość dodaje się do `T_amb_C` w każdej godzinie, zachowując kształt dobowego przebiegu; `0 °C` oznacza oryginalny CSV. Zmiana automatycznie przelicza harmonogram oraz wyniki we wszystkich zakładkach. Zakres suwaka zapewnia temperatury w granicach −40…60 °C.

Zakładka „Przegląd doby” porównuje scenariusz bieżący z bazowym profilem CSV przy tych samych ustawieniach floty i ograniczeniach. Pokazuje różnice w kosztach, sprawności, produkcji i niedoborze oraz godzinowe stany turbin. Godziny, których temperatura wykracza poza zakres danych treningowych modelu, są wskazane w ostrzeżeniu i oznaczone w tabeli wyników oraz eksporcie CSV.

Przykładowy profil jest **scenariuszem demonstracyjnym**:

- 412,11 PLN/MWh to [średnia ważona cena RDNg z raportu TGE za listopad 2026](https://tge.pl/pub/TGE/files/statystyki/raporty_miesieczne/RAPORT_2026_11.pdf). W przykładzie jest stała przez 24 godziny; nie są to rzeczywiste ceny godzinowe ani cena przeliczona na podstawę LHV. Dlatego kwoty w przykładzie mają charakter poglądowy.
- Godzinowy popyt pochodzi z wcześniejszego notatnika i nie reprezentuje konkretnej doby.
- Temperatury tworzą ilustracyjny profil dobowy wokół wrześniowej średniej 14,0°C dla [Warszawy Okęcia, normy 1991–2020](https://warszawa.stat.gov.pl/files/gfx/warszawa/pl/defaultaktualnosci/752/6/21/1/rocznik_statystyczny_warszawy_2024_internet_pop.pdf#page=68). Nie są obserwacjami z konkretnego dnia. Własny CSV pozwala użyć pomiarów albo prognozy. Wrzesień wybrano, bo pomiary użyte do treningu modelu pochodzą z tego miesiąca.

## Model i interpretacja

`modular_model.py` wyprowadza z pomiarów stanów ustalonych parametry sprężarki, komory spalania i turbiny. Trzy grupy modeli regresji wielomianowej są trenowane na pierwszych 80% próbek w kolejności czasu, a ostatnie 20% służy do oceny. Taki podział ogranicza przeciek między sąsiadującymi próbkami minutowymi. Wyniki R² i MAE są wypisywane przy treningu. Na obecnym zbiorze kaskadowa sprawność netto osiąga R² około 0,886; predykcje strumienia powietrza i temperatury spalin mają ujemne R², więc tych dwóch wielkości nie należy interpretować jako wiarygodnych prognoz.

Pomiarami objęta jest tylko turbina referencyjna T1. Krzywe T2–T4 są **hipotetycznymi wariantami** tej turbiny: każdy ma offset i pięć edytowalnych korekt sprawności przy 80, 100, 120, 140 i 160 MW. Korekty zmieniają kształt krzywej, a nie tylko jej położenie. Nie należy traktować ich jako skalibrowanych bliźniaków innych maszyn bez ich własnych danych. Wyliczona sprawność netto steruje kosztem paliwa; przewidywany strumień paliwa z komory służy jako wejście modelu turbiny. Zależność energetyczna jest więc modelem empirycznym, nie pełnym bilansem termodynamicznym niezależnie zweryfikowanym na każdej jednostce.

Optymalizacja łączy godzinowy rozdział mocy (ED) z harmonogramem rozruchów i minimalnymi czasami pracy/postoju (DP). Limit TIT zawęża dostępny zakres mocy. Gdy nie da się pokryć popytu, wynik pokazuje niedobór zamiast udawać rozwiązanie wykonalne. Koszt całkowity pokazuje koszt paliwa i rozruchów; kara za niedobór służy wyłącznie do wyboru harmonogramu i nie jest kosztem księgowym w tabeli.

**Ograniczenia:** trening opiera się na jednym historycznym zakresie pracy (1–20 września 2025, temperatura w surowym CSV około 12,7–32,1°C). Scenariusz zimowy wykracza poza ten zakres; aplikacja ostrzega o tym. Przed użyciem operacyjnym potrzebne są osobne pomiary jednostek, walidacja poza próbą, rzeczywiste ceny gazu, charakterystyki rozruchu oraz przegląd założeń fizycznych i ograniczeń maszyny.
