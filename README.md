## **Dokumentacja**

#### **Cel projektu:**
Zaprojektowanie sprzętowej implementacij autoencodera splotowego do detekcji anomalii w sygnale.

Projekt wykorzystuje Python 3.13.17

#### **Opis plików:**
- *ae_keras_model.py* -- skrypt trenujący model autencodera i eksportujący go do pliku .json
- *autoencoder_export.json* -- wyeksportowany model
- *convert_streaming_ae.py* -- skrypt w MyHDL z układem cyfrowym realizującym autoencoder
- *tb_convert_streaming_ae.py* -- testbench sprawdzający działanie autencodera w MyHDL
- *frames_test.py* -- skrypt pokazujący dane trenujące i testowe na wykresie
- *autoencoder_tests.png* -- wykresy z testów modelu
- ./build/ -- folder z autoencoderem w Verilogu

#### **Opis działania:**
W pliku *ae_keras_model.py* jest trenowany model według przykładu z Keras.io.

Pobierane dane są podzielone na okna po 288 próbek, a trening trwa 1000 epok wedłg parametrów:
- KERNEL_SIZE = 3
- FILTERS = (8, 4, 8, 1)
- Ilość warstw = 4

Po skończonym treningu wagi i parametry modelu są eksportowane do pliku *autoencoder_export.json* oraz wyświetlane są wykresy kontrolne.

W pliku *convert_streaming_ae.py* znajduje się implementacja logiki autoencodera w formacie przyjmowanym przez MyHDL według tych samych parametrów co trenowany model, a wagi zaimportowane są z pliku *autoencoder_export.json*. Okna 288 prónek nachodzą na siebie połową długości (144 próbki). Przetwarzanie jednego zabiera około 50 000 operacji MAC. Następnie obliczana jest różnica MAE okna pobranego i zrekonstruowanego, a wynik porównywany jest z progiem detekcji ustawionym w pliku *autoencoder_export.json* na "threshold"=0.0025.

Tak wygląda sekwencja operacji autoencodera:

|Layer|Operation|Input (length, channels)|Output (length, channels)|
|-----|---------|------------------------|-------------------------|
|0|Conv1D, stride 2, ReLU|(288, 1)|(144, 8)|
|1|Conv1D, stride 2, ReLU|(144, 8)|(72, 4)|
|2|Conv1DTranspose, stride 2, ReLU|(72, 4)|(144, 8)|
|3|Conv1DTranspose, stride 2, linear|(144, 8)|(288, 1)|

Na samym końcu pliku znajduje się komenda konwertjąca MyHDL do Veriloga.

Testbench polega na przetworzeniu wybranych ramek przez autoencoder z pliku *convert_streaming_ae.py*, a następnie wyświetlenie ich oraz wyników błędu MAE na wykresach. Ramki wybiera się w tablicach *NORMAL_WINDOW_INDICES* oraz *ANOMALY_WINDOW_INDICES* numerami  próbek, od których mają zacząć się ramki. Zakres indeksów to <0,3400>. Symulacja przetworzenia jednej bramki trwa kilka minut, a w terminalu wyświetla się wynik właśnie przeprowadzonego testu.

Plik *frames_test.py* służy do wyświetlania danych testowych.

Przebiegi testowe oraz wyniki modelu znajdują się w pliku *autoencoder_tests.png*. Pierwszy przebieg pochodzi z zestawu do nauki modelu i jest poprawnie oznaczony jako normalny. Kolejne trzy okna pokazują ten sam fragment przebiegu z anomalią (2 razy większa amplituda) w kolejnych momentach czasowych. Drugi i czwarty zostały poprawnie oznaczone jako anomalie. Model ma problem z detekcją przebiegów, kiedy w oknie znajduje się tylko jeden skok, dlatego okna nachodzą na siebie, aby zagwarantować detekcję. Ostatnie okno jest normalnym przebiegiem i zostało oznaczone poprawnie.