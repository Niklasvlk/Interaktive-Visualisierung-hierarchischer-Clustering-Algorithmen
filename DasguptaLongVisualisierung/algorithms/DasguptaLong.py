import matplotlib
matplotlib.use('Agg')
import io
import base64
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from .data_structures.Data_structure_HClustering import Data_structure_HClustering

class DasguptaLong:
    """
    Implementierung des hierarchischen Clustering-Algorithmus von Dasgupta & Long
    zur interaktiven Visualisierung und Analyse von Clusteringprozessen.

    Die Klasse nimmt eine Punktmenge entgegen und führt ein deterministisches Clustering
    mit hierarchischem Aufbau durch. Die Zwischenschritte können für Visualisierungen
    genutzt werden.

    Attribute:
        df (pandas.DataFrame): Enthält die Eingabepunkte mit Spalten "x" und "y".
        centers (List[int]): Indizes der im Gonzales-Verfahren ausgewählten Clusterzentren.
        pind (List[Optional[int]]): Parent-Index-Funktion für jedes Zentrum – verweist auf übergeordnetes Zentrum.
        plot_ylim, plot_xlim (int): Festlegung der Achsen-Limits für die Zusatzinformationen
    """

    def __init__(self, df):
        self.centers = None
        self.pind = None
        self.df = df
        self.plot_xlim = 0
        self.plot_ylim = 0

    def get_clustering(self):
        """
        Führt ein hierarchisches Clustering basierend auf dem Algorithmus von Dasgupta & Long durch.

        Ablauf:
        1. Gonzales-Algorithmus: Es werden sukzessive die weitesten Punkte als neue Zentren ausgewählt.
        2. Bestimmung einer Level-Funktion: Zentren werden anhand ihrer Radien in Ebenen eingeteilt.
        3. Konstruktion einer Parent-Funktion: Jedes Zentrum (außer dem ersten) wird mit einem Zentrum aus einer niedrigeren Ebene verbunden.
        4. Schrittweiser Aufbau der Hierarchie: In jedem Schritt werden zwei Cluster vereinigt und der Schritt gespeichert. Dies tun wir mit der selbst erstellten Datenstruktur
           Datastructure_HierarchicalClustering.

        Voraussetzungen:
        - `self.df`: Ein DataFrame mit Spalten `"x"` und `"y"` (Koordinaten der Punkte).

        Setzt:
        - `self.centers`: Liste der gewählten Zentrumspunkte (Indizes).
        - `self.pind`: Liste mit Indizes der übergeordneten Zentren für jedes Zentrum.
        """

        points = self.df[["x", "y"]].to_numpy()
        n = len(points)

        # Schritt 1: Gonzales-Algorithmus mit k = n ausführen
        centers = [points[0]]
        center_ids = [0]
        radii = [0.0]

        for _ in range(1, n):
            dists = np.min(cdist(points, np.array(centers)), axis=1)
            farthest_idx = np.argmax(dists)
            centers.append(points[farthest_idx])
            center_ids.append(int(farthest_idx))
            radii.append(np.max(dists))
        self.centers = center_ids

        # Schritt 2: Level-Funktion berechnen
        levels = {0: [0]}  # erstes Zentrum hat keinen Radius
        r2 = radii[1]
        for i in range(1, len(radii)):
            ri = radii[i]
            for j in range(1, 100):
                if r2 / (2 ** j) < ri <= r2 / (2 ** (j - 1)):
                    levels.setdefault(j, []).append(i)
                    break

        # Schritt 3: Parent-Funktionen berechnen
        self.pind = [None] * n
        for i in range(1, n):
            ci = centers[i]
            ci_level = next(lvl for lvl, ids_ in levels.items() if i in ids_)
            lower_ids = [idx for l in range(ci_level) for idx in levels.get(l, [])]
            if lower_ids:
                dists = [np.linalg.norm(ci - centers[j]) for j in lower_ids]
                min_idx = lower_ids[np.argmin(dists)]
                self.pind[i] = min_idx

        # Schritt 4: Hierarchie mit korrekten Zentren aufbauen
        d = Data_structure_HClustering(n, True)

        for i in range(n - 1, 0, -1):
            if self.pind[i] is None:
                continue

            idx1 = center_ids[i]
            idx2 = center_ids[self.pind[i]]

            d.merge_clusters(idx1, idx2, idx2)

        return d.get_steps()

    def get_pseudocode(self, step_num):
        """
        Gibt eine Liste von HTML-Fragmenten zurück, die den Pseudocode des Algorithmus schrittweise darstellen.
        Je nach aktuellem Schritt (`step_num`) wird eine Zeile des Codes als "aktuell" hervorgehoben.

        Parameter:
            step_num (int): Der aktuelle Schritt im Clusteringprozess. Dieser Wert bestimmt, welche Zeile im
                            Pseudocode visuell hervorgehoben wird.

        Rückgabe:
            list[tuple[str, str]]: Eine Liste von Tupeln. Jedes Tupel besteht aus:
                - einem Status-String ("normal" oder "current")
                - einem HTML-Fragment zur Darstellung der jeweiligen Zeile im Algorithmus
        """

        if step_num < len(self.df) - 1:
            box_infos = [
                ("normal", "<p>1. Berechne die Reihenfolge der Zentren und Radien mit dem Algorithmus von Gonzales (Abb1)</p>"),
                ("normal", "<p>2. Berechne die Level-Funktion</p>"),
                ("normal", "<p>3. Berechne die parent-Funktion und die parent-index-Funktion (Abb1)</p>"),
                ("active", "<p>4. for i=n-1,...,n:</p> <p style=\"margin-left: 30px;\"> Erzeuge H<sub>i</sub> durch das verschmelzen von C<sub>i</sub> und C<sub>pind(c<sub>i+1</sub>)</sub></p>"),
                ("normal", "<p>5. Return H<sub>1</sub>,...,H<sub>n</sub></p>")]
        else:
            box_infos = [
                ("normal", "<p>1. Berechne die Reihenfolge der Zentren und Radien mit dem Algorithmus von Gonzales</p>"),
                ("normal", "<p>2. Berechne die Level-Funktion</p>"),
                ("normal", "<p>3. Berechne die parent-Funktion und die parent-index-Funktion</p>"),
                ("normal", "<p>4. for i=n-1,...,n:</p> <p style=\"margin-left: 30px;\"> Erzeuge H<sub>i</sub> durch das verschmelzen von C<sub>i</sub> und C<sub>pind(c<sub>i+1</sub>)</sub></p>"),
                ("active", "<p>5. Return H<sub>1</sub>,...,H<sub>n</sub> (Abb1)</p>")]

        return box_infos


    def get_zusatzinfos(self, step_num):
        """
        Erzeugt ein statisches PNG-Diagramm im Base64-Format zur Darstellung der initialen Zentren
        und ihrer hierarchischen Beziehungen in einem bestimmten Clustering-Schritt.

        Die Methode zeigt:
            - Die Positionen der Clusterzentren c₁, ..., cₙ (als blaue Punkte mit Beschriftung).
            - Die parent-Beziehungen zwischen den Zentren in Form von gerichteten Pfeilen.

        Parameter:
            step_num (int): Der aktuelle Schritt im Clustering-Prozess. Beeinflusst, bis zu welchem
                            Index Zentren und Pfeile angezeigt werden. Spätere Schritte blenden ältere
                            Beziehungen ggf. aus, um den Fokus auf neue Entwicklungen zu legen.

        Rückgabe:
            str: Ein HTML-Fragment bestehend aus einem eingebetteten Base64-kodierten PNG-Bild
                 (Diagramm) sowie einer erklärenden Bildunterschrift.
        """

        fig, ax = plt.subplots(figsize=(6, 4))

        # Bis zu welchem Index sollen Zentren und Pfeile angezeigt werden?
        max_index = max(0, len(self.centers) - step_num)

        # Plotbereich initialisieren (einmalig bei step_num = 0)
        if step_num == 0:
            x_values = [self.df.iloc[c]['x'] for c in self.centers]
            y_values = [self.df.iloc[c]['y'] for c in self.centers]
            self.plot_xlim = (min(x_values) - 0.5, max(x_values) + 0.5)
            self.plot_ylim = (min(y_values) - 0.5, max(y_values) + 0.5)

        for i in range(max_index):
            x, y = self.df.iloc[self.centers[i]]['x'], self.df.iloc[self.centers[i]]['y']
            ax.scatter(x, y, color='blue')
            ax.text(x + 0.03, y, f'c{i + 1}', fontsize=12)

        # Parent-Pfeile zeichnen (self.parent_centers ist eine Liste wie [None, 0, ...])
        for child_idx in range(max_index):
            parent_idx = self.pind[child_idx]
            if parent_idx is None or parent_idx >= max_index:
                continue

            # Koordinaten von Kind und Parent
            x_child = self.df.iloc[self.centers[child_idx]]['x']
            y_child = self.df.iloc[self.centers[child_idx]]['y']
            x_parent = self.df.iloc[self.centers[parent_idx]]['x']
            y_parent = self.df.iloc[self.centers[parent_idx]]['y']

            ax.annotate("",
                        xy=(x_parent, y_parent),
                        xytext=(x_child, y_child),
                        arrowprops=dict(arrowstyle="->", color="black"),
                        zorder=2)

        # Fixierten Plotbereich setzen
        ax.set_xlim(*self.plot_xlim)
        ax.set_ylim(*self.plot_ylim)

        plt.title("Initiale Zentren c₁, ..., cₙ und parent-Funktion")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.grid(False)

        # In PNG konvertieren und als Base64-String exportieren
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)

        # HTML-Img-Tag generieren
        html_img_tag = f'''
<div style="text-align: center;">
  <img src="data:image/png;base64,{image_base64}" alt="Zentren-Diagramm"/>
  <p style="font-size: 0.9em; color: #666;">
    Abb1: In diesem Diagramm sind die ausgewählten Zentren von c<sub>1</sub> bis c<sub>n</sub> dargestellt. Des Weiteren ist der parent eines Zentrums mit einem Pfeil zu diesem markiert.
  </p>
</div>
'''
        return html_img_tag

    @staticmethod
    def got_centers():
        """
        Gibt an, ob der jeweilige Algorithmus Clusterzentren berechnet.

        Rückgabe:
            bool: True, wenn der Algorithmus explizit Zentren berechnet
                  (z. B. im Rahmen eines k-Center-Verfahrens); andernfalls False.

        Hinweise:
            - Diese Methode wird vom Framework genutzt, um zu entscheiden, ob
              zusätzliche visuelle Elemente wie Radien-Kreise um die Zentren
              gezeichnet werden sollen.
            - Bei Algorithmen, die keine expliziten Zentren besitzen (z. B.
              Single-Linkage), sollte die Methode auf False gesetzt werden.
        """
        return True