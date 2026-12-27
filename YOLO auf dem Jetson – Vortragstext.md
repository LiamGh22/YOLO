
## Teil 1 – Einleitung


### Folie 1,2 – Warum Objekterkennung im autonomen Fahren?

Ein autonomes Fahrzeug muss seine Umgebung verstehen. Wo sind andere Autos? Wo sind Fußgänger und Radfahrer? Wo steht ein Verkehrszeichen?
genau deswegen brauchen wir YOLO.
nun zum Bild: 
Für den Computer ist ein Kamerabild nur eine große Menge Zahlen. Wir brauchen also ein Verfahren, das aus diesen Zahlen erkennt: Was für Objekte in diesem Bild ist und wo die sind.

Dieses Verfahren ist Objekterkennung. Für jedes Objekt bekommen wir drei Dinge: eine Klasse, zum Beispiel „Auto“ oder „Person“; einen Rahmen um das Objekt, die sogenannte Bounding Box; und einen Konfidenzwert, also wie sicher sich das Modell ist.

jetzt würde ich ein Beispiel bringen, warum diese Objekterkennung schnell passieren soll.
Bei 50 km/h fährt ein Auto 13,9 Meter pro Sekunde. Bei 30 Bildern pro Sekunde sind das etwa 46 Zentimeter zwischen zwei Bildern. also für 46 Zentimeter ist das Auto blind und bekommet keine neue Informationen. Bei nur 10 Bildern pro Sekunde sind es schon 1,4 Meter. Die Erkennung muss also in Echtzeit laufen.

Genau deswegen kommt YOLO ins Spiel. YOLO steht für „You Only Look Once“, also: Man schaut nur einmal hin. Das Modell betrachtet das Bild ein einziges Mal und findet dabei alle Objekte gleichzeitig. Deshalb ist es so schnell und für Echtzeitanwendungen so beliebt.

## Teil 2 – Faltende neuronale Netze

### Folie 3 – Ein Bild ist eine Zahlentabelle: Filter und Faltung 

Bevor wir zu YOLO kommen, würde ich genauer erklären, wie ein Computer ein Bild sieht:
Ein Bild ist für den Computer eine Tabelle aus Zahlen. Jedes Feld ist ein Pixel, und die Zahl gibt an, wie hell es ist: 0 ist schwarz, 255 ist weiß. Ein Farbbild besteht aus drei solchen Tabellen, für Rot, Grün und Blau.

Die Frage ist also: Wie erkennt man in einer Zahlentabelle ein Auto? Die Antwort ist faltende neuronale Netze, auf Englisch Convolutional Neural Networks, kurz CNN.

Die Grundidee ist ein kleiner Filter, zum Beispiel 3 mal 3 Pixel groß. Man kann ihn sich wie eine Lupe vorstellen, die nach einem einfachen Muster sucht. Zum Beispiel: „Ist es links dunkel und rechts hell?“ Dann ist es eine senkrechte Kante, etwa der Rand einer Tastatur.

Diese Lupe wird Schritt für Schritt über das ganze Bild geschoben. An jeder Position werden die Pixelwerte mit den Werten des Filters multipliziert und aufaddiert. wenn das Muster vorhanden ist kommt ne große Zahl heraus, sonst eine kleine Zahl. Das Ergebnis ist eine neue Tabelle, eine sogenannte Feature Map. Sie zeigt, wo im Bild dieses Muster vorkommt.

### Folie 4 – Schichten wie Lego-Steine

Ein einzelner Filter findet nur ein einfaches Muster. Ein CNN hat aber Hunderte von Filtern, die in vielen Schichten hintereinander liegen. Jede Schicht arbeitet mit dem Ergebnis der vorherigen:

- Die ersten Schichten finden Kanten, Linien und Farbübergänge.
- Die mittleren Schichten setzen daraus Formen zusammen, etwa Ecken und Kreise.
- Tiefere Schichten erkennen Objektteile wie Räder oder Fenster.
- Die letzten Schichten erkennen ganze Objekte: Auto, Person, Fahrrad.

Das ist wie bei Lego: Aus kleinen Steinen entstehen immer größere Bauteile.

### Folie 5 – Woher kennt das Netz die Filter? Training 

Die Werte in den Filtern hat niemand von Hand programmiert. Das Netz lernt sie selbst, und zwar durch überwachtes Lernen.

Man zeigt dem Netz sehr viele Bilder, in denen Menschen vorher alle Objekte markiert und benannt haben. YOLOv8 wird standardmäßig auf dem COCO-Datensatz vortrainiert, mit rund 120.000 Trainingsbildern und 80 Objektklassen.

aber wie läuft das Trainig? Das Netz macht eine Vorhersage, diese wird mit der richtigen Antwort verglichen, und die Filterwerte werden ein kleines Stück so angepasst, dass der Fehler kleiner wird. Das wiederholt sich millionenfach.

Wichtig ist der Unterschied zwischen Training und Anwendung. Das Training braucht große Grafikkarten und viel Zeit. Auf dem Nvidia-Rechner im Fahrzeug läuft nur das fertige Modells, die sogenannte Inferenz.

## Teil 3 – Wie YOLO funktioniert

### Folie 6 – Die YOLO-Idee: das Gitter

Jetzt zu YOLO selbst. Das Bild wird zunächst auf eine feste Größe gebracht, standardmäßig 640 mal 640 Pixel. Dann wird es in ein Gitter eingeteilt, wie ein Schachbrett.

Jede Zelle des Gitters bekommt eine Aufgabe. Sie soll prüfen, ob der Mittelpunkt eines Objekts in sich liegt: Wenn ja, sagt die Zelle drei Dinge voraus: welche Klasse das Objekt hat, wie groß sein Rahmen ist und wie sicher sie sich ist.

Warum gerade der Mittelpunkt? Ein Auto kann über viele Zellen reichen. Würden alle diese Zellen das Auto melden, hätten wir viele Meldungen für ein einziges Objekt. Mit der Mittelpunkt-Regel ist für jedes Objekt genau eine Zelle verantwortlich.

Aber wie kann eine kleine Zelle ein großes Auto beschreiben? Durch die vielen Schichten des CNN hat jede Zelle Informationen aus einem großen Bereich um sich herum gesammelt. Sie ist wie ein Wächter auf einem Turm: Er überblickt ein großes Gebiet, meldet aber nur Objekte, deren Mittelpunkt in seinem eigenen Feld liegt.

Alle Zellen antworten gleichzeitig nur in einem einzigen Durchlauf durch das Netz. Daher kommt der Name „You Only Look Once“.

### Folie 7,8 – Drei Gitter für kleine und große Objekte 

In Wirklichkeit benutzt YOLOv8 nicht ein Gitter, sondern drei gleichzeitig, wie drei Fischernetze mit unterschiedlicher Maschenweite:

- ein feines Gitter mit 80 × 80 Zellen für kleine, weit entfernte Objekte, etwa einen Fußgänger am Ende der Straße,
- ein mittleres Gitter mit 40 × 40 Zellen,
- ein grobes Gitter mit 20 × 20 Zellen für große, nahe Objekte, etwa einen LKW direkt vor uns.

wir haben insgesamt 8.400 Zellen, also 8.400 Vorhersagen pro Bild. Jede Vorhersage besteht aus 84 Zahlen: 4 Zahlen für den Rahmen und 80 Zahlen für die Klassen.
### Folie 9 – Aufräumen

Die meisten der 8.400 Vorhersagen sind leer oder doppelt. Deshalb wird am Ende in zwei Schritten aufgeräumt:

1. Vorhersagen mit geringer Konfidenz, zum Beispiel unter 50 Prozent, werden verworfen.
2. Oft melden mehrere Zellen dasselbe Objekt, zum Beispiel im mittleren und im groben Gitter. Dann wird geprüft, wie stark sich die Rahmen überlappen. Überlappen sich zwei Rahmen stark, bleibt nur der sicherste übrig.
Am Ende bleibt ein Rahmen für jedes Objekt übrig.

## Teil 4 – Hardware

### Folie 10 – NVIDIA Jetson AGX Xavier

Kommen wir zu meiner Umsetzung. Als Hardware verwende ich den NVIDIA Jetson AGX Xavier. Das ist ein eingebetteter Computer, der speziell für KI-Anwendungen in Robotern und Fahrzeugen entwickelt wurde.

Er hat eine Grafikeinheit mit Volta-Architektur, 512 CUDA-Kernen und 64 Tensor-Kernen. Die Tensor-Kerne sind auf die Berechnungen in neuronalen Netzen spezialisiert. Dazu kommt ein 8-Kern-ARM-Prozessor. Insgesamt schafft der Xavier bis zu 32 Billionen Rechenoperationen pro Sekunde, bei nur 10 bis 30 Watt Leistungsaufnahme.

## Teil 5 – Vom Modell zur Engine

### Folie 11, 12 – ONNX und TensorRT 

Die wichtigste Frage bei der Umsetzung war: Wie läuft das Modell auf dem Jetson möglichst schnell? Der Weg dorthin hatte drei Stationen:

PyTorch-Modell → ONNX-Datei → TensorRT-Engine

Station 1: YOLOv8 wird mit der Bibliothek PyTorch trainiert. Die Modelldatei enthält die Struktur des Netzes und die gelernten Filterwerte, die sogenannten Gewichte. PyTorch ist ideal zum Trainieren, aber nicht die schnellste Lösung.

Station 2: ONNX steht für Open Neural Network Exchange. Das ist ein offenes Standardformat für neuronale Netze, unabhängig vom Framework. Man kann es sich wie ein PDF für neuronale Netze vorstellen: Viele Programme können es lesen. Es ist portabel, aber noch nicht für eine bestimmte Hardware optimiert.

Station 3: TensorRT ist eine Bibliothek von NVIDIA, die ein Netz für eine bestimmte NVIDIA-GPU optimiert. Die ONNX-Datei ist wie Quellcode, die Engine ist wie die kompilierte Datei, die wir ausführen können.

Beim Erstellen der Engine passieren vor allem drei Dinge:

1. Mehrere Rechenschritte hintereinander werden zu einem einzigen Schritt verschmolzen. Das spart Speicherzugriffe.
2. Die Rechengenauigkeit wird reduziert, von 32-Bit- auf 16-Bit-Gleitkommazahlen. Das ist deutlich schneller und braucht nur halb so viel Speicher, bei praktisch gleicher Erkennungsqualität.
3. Für jede Schicht probiert TensorRT verschiedene Rechenverfahren direkt auf dieser GPU aus und wählt das schnellste.



## Teil 6 – Das Python-Skript

### Folie 11 – Vom Kamerabild zum Ergebnis

Die Engine allein ist nur ein Rechenbaustein: Zahlen hinein, werden mit einander multipliziert oder addiert und das Ergebnis kommt raus. Damit daraus ein funktionierendes System wird, habe ich ein Python-Skript geschrieben. Es führt für jedes Bild dieselbe Schleife aus:

1. Bild einlesen: ein Frame von der Kamera oder aus einem Video.
2. Vorverarbeitung: das Bild auf 640 × 640 Pixel bringen, die Farbreihenfolge von BGR nach RGB umstellen und die Pixelwerte von 0 bis 255 auf 0 bis 1 skalieren.
3. Die Daten in den Speicher der GPU kopieren.
4. Die Engine ausführen.
5. Nachverarbeitung: die Tabelle mit 84 × 8.400 Zahlen auswerten.
6. Ausgabe: Rahmen, Klassennamen und Konfidenz ins Bild zeichnen und die aktuelle Bildrate anzeigen.


