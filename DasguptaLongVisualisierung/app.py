"""
app.py – Hauptmodul der Flask-basierten Clustering-Visualisierung

Dieses Modul startet einen Flask-Webserver, initialisiert einen ausgewählten Algorithmus
mit einem Beispiel-Datensatz (sofern kein Upload erfolgt ist) und verwaltet die Schritt-für-Schritt-
Visualisierung und Interaktion über HTML-Ausgabe.

Routen:
    - '/'         : Startseite, zeigt aktuellen Schritt mit Visualisierung und Pseudocode.
    - '/next'     : Nächster Schritt im Algorithmus
    - '/previous' : Vorheriger Schritt im Algorithmus
    - '/start'   : Erlaubt das Hochladen eigener CSV-Dateien und das Auswählen eines Algorithmus

Globale Variablen:
    - algorithm        : Instanz des aktuell genutzten Clusteringalgorithmus
    - html_builder     : Instanz zur HTML-Erzeugung
    - current_step     : Aktueller Algorithmus-Schritt
    - max_steps        : Gesamtanzahl der Schritte

Start der Anwendung:
    1. (optional) virtuelle Umgebung erstellen
    2. Alle nötigen Packages installieren: pip install -r requirements.txt
    3. app starten: python3 app.py
"""

from flask import Flask, render_template, request, redirect
import pandas as pd
from algorithms.DasguptaLong import DasguptaLong
from html_builder.HierarchicalHtmlBuilder import HierarchicalHtmlBuilder

app = Flask(__name__)


# ============================================================
# Globale Zustandsvariablen für die Steuerung der Anwendung
# ============================================================

# current_step (int): Der aktuell angezeigte Schritt im Clustering-Prozess.
current_step = 0

# max_steps (int): Die maximale Anzahl an Schritten (n - 1), basierend auf der Anzahl der Datenpunkte.
# Dies gilt allerdings nur für hierarchische Clustering-Algorithmen und müsste für andere Algorithmen geändert werden.
max_steps = 0

# algorithm (DasguptaLong): Instanz des gewählten Clustering-Algorithmus.
algorithm = None

# html_builder (HtmlConstHierarchisch): Hilfsklasse zur HTML-Erzeugung für Visualisierung und Pseudocode.
html_builder = None

@app.route('/')
def startseite():
    """
        Flask-Route für die Startseite der Anwendung.

        Diese Methode initialisiert den Algorithmus (Dasgupta & Long) mit einem
        Beispiel-Datensatz, falls noch keine Daten vorhanden sind.
        Danach wird basierend auf dem aktuellen Schritt (`current_step`) die HTML-Darstellung
        für Plot, Pseudocode und Zusatzinformationen generiert und an das Template `index.html` übergeben.

        Rückgabewert:
            str: gerenderte HTML-Seite mit Plot, Pseudocode und Zusatzinfos zum aktuellen Schritt.
    """

    global current_step, algorithm, html_builder, max_steps

    if algorithm is None:
        choose_algorithm(selected_algorithm=None, df=None)

    # Erzeuge alle HTML-Komponenten für die aktuelle Schritt-Visualisierung
    plot_div = html_builder.construct_html_plot(current_step)
    pseudocode = html_builder.construct_pseudocode(current_step)
    zusatzinfos = html_builder.construct_zusatzinfos(current_step)

    return render_template(
        'index.html',
        plot_div=plot_div,
        step=current_step,
        boxes=pseudocode,
        zusatzinfos=zusatzinfos)


@app.route('/start', methods=['POST'])
def start():
    """
        Verarbeitet den Datei-Upload eines CSV-Datensatzes, initialisiert den ausgewählten Algorithmus
        mit den hochgeladenen Daten und bereitet die HTML-Komponenten für die Visualisierung vor.

        Voraussetzungen an die CSV-Datei:
            - Muss mindestens zwei Spalten enthalten: 'x' und 'y'.
            - Optional: Weitere Spalten werden ignoriert.

        Schritte:
            1. CSV-Datei wird aus dem POST-Request gelesen.
            2. DataFrame wird vorbereitet und Indexspalte ergänzt.
            3. Algorithmus-Instanz wird mittels der Methode choose-algorithm erstellt.
            4. Zur Startseite weitergeleitet.

        Rückgabe:
            - Redirect auf die Startseite ('/').
    """

    global algorithm, current_step, html_builder, max_steps

    current_step = 0

    # Versuche File zu speichern. Falls kein File übergeben wird, setze ein Beispiel-Datensatz.
    file = request.files.get('file')
    if not file:
        df = initialize_example_data()
    else:
        try:
            df = pd.read_csv(file)
        except Exception as e:
            return f"Fehler beim einlesen der CSV-Datei: {e}", 400
        if not {'x', 'y'}.issubset(df.columns):
            return "Fehler: CSV muss 'x' und 'y'-Spalten enthalten", 400

        # Ergänze die Index-Spalte im Dataframe und setze max_steps neu
        df['index'] = df.index
        max_steps = len(df) -1

    # Setze Algorithmus der Ausgeführt werden soll auf den ausgewählten und initialisiere den
    # HTML-Constructor für hierarchisches Clustering. Falls ein Algorithmus ausgewählt wird, welcher
    #nicht vorhanden ist, wirf eine Fehlermeldung.
    selected_algo = request.form.get('algorithm')
    if not choose_algorithm(selected_algo, df):
        return "Fehler: Algorithmus nicht gefunden", 400
    else:
        return redirect('/')


@app.route('/stepForward', methods=['POST'])
def step_forward():
    """
        Erhöht den aktuellen Schritt um eins, um zur nächsten Phase des Clustering-Prozesses
        in der Visualisierung zu gelangen. Überschreitet der Schritt die maximal mögliche Anzahl,
        bleibt er am Maximum stehen.

        Rückgabe:
            - Redirect zur Startseite ('/'), wo der neue Schritt visualisiert wird.
    """

    global current_step, max_steps

    if current_step < max_steps:
        current_step += 1

    return redirect('/')


@app.route('/stepBack', methods=['POST'])
def step_back():
    """
        Verringert den aktuellen Visualisierungsschritt um eins, um zur vorherigen Phase
        des Clustering-Prozesses zurückzukehren. Der Schritt wird nicht unter null gesenkt.

        Rückgabe:
            - Redirect zur Startseite ('/'), wo der neue Schritt visualisiert wird.
    """

    global current_step

    if current_step > 0:
        current_step -= 1

    return redirect('/')


def choose_algorithm(selected_algorithm, df):
    """
    Initialisiert den gewünschten Clustering-Algorithmus und den zugehörigen HTML-Builder.

    Diese Funktion wählt auf Basis des Parameters `selected_algorithm` den passenden
    Clustering-Algorithmus aus, initialisiert diesen mit den gegebenen Daten `df` und
    erstellt ein zugehöriges `HierarchicalHtmlBuilder`-Objekt für die Visualisierung.

    Wenn kein Algorithmus und kein DataFrame übergeben wird (`None`), wird ein
    Beispiel-Datensatz verwendet und standardmäßig der `DasguptaLong`-Algorithmus gewählt.

    Parameter:
    ----------
    selected_algorithm : str or None
        Name des auszuwählenden Algorithmus (z.B. "DasguptaLong") oder None.

    df : pandas.DataFrame or None
        Datensatz, der für den Algorithmus verwendet werden soll. Falls None, wird
        automatisch ein Beispieldatensatz erzeugt.

    Rückgabe:
    ---------
    bool
        True, wenn ein Algorithmus erfolgreich initialisiert wurde, sonst False.
    """
    global algorithm, html_builder, current_step

    # TODO: Falls ein neuer hierarchischer Clustering Algorithmus eingefügt wird muss an dieser Stelle eine elif-Bedingung hinzugefügt werden, in welcher der Algorithmus initialisiert wird und an den html-builder übergebn wird.
    if selected_algorithm is None and df is None:
        df = initialize_example_data()
        algorithm = DasguptaLong(df)
        html_builder = HierarchicalHtmlBuilder(algorithm, df)
        return True
    elif selected_algorithm == "DasguptaLong":
        algorithm = DasguptaLong(df)
        html_builder = HierarchicalHtmlBuilder(algorithm, df)
        return True
    else:
        return False


def initialize_example_data():
    """
        Erstellt und initialisiert ein Beispiel-Dataset zur Visualisierung des Clustering-Algorithmus.

        Das Dataset enthält 6 zweidimensionale Punkte (x, y). Zusätzlich wird eine
        'index'-Spalte hinzugefügt, um jeden Punkt eindeutig zu identifizieren.

        Rückgabe:
            - df (pd.DataFrame): Das vorbereitete DataFrame mit Spalten 'x', 'y' und 'index'.
    """

    global max_steps

    df = pd.DataFrame({
        'x': [3, 3.5, 5, 3.8, 4.5, 5],
        'y': [4, 5, 5, 5.5, 4, 3.5],
    })

    # Füge Index-Spalte zur eindeutigen Identifikation hinzu
    df['index'] = df.index

    # Für n Punkte gibt es n - 1 mögliche Verschmelzungsschritte
    max_steps = len(df) - 1

    return df

if __name__ == '__main__':
    app.run()