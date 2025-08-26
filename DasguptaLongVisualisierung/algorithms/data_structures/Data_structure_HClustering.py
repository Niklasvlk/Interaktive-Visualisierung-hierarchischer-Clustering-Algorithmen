import seaborn as sns
import matplotlib.colors as mcolors


class Data_structure_HClustering():
    """
    Eine Datenstruktur zur schrittweisen Darstellung hierarchischer Clustering-Prozesse.

    Diese Klasse dient der Verwaltung und Speicherung von Zwischenzuständen bei hierarchischen
    Clustering-Algorithmen. Sie erlaubt es, jeden Schritt der Clusterbildung festzuhalten,
    um eine spätere Visualisierung oder Analyse der Entwicklung der Cluster zu ermöglichen.

    Eigenschaften:
        - n (int): Anzahl der Datenpunkte.
        - centers: True oder False, je nachdem ob Zentren mit verfolgt werden sollen.
        - steps (List[List[Dict]]): Liste aller Clustering-Zustände nach jedem Schritt.
        - current_clustering (List[Dict]): Der aktuelle Zustand der Cluster (vor dem nächsten Merge).

    Beispielanwendung:
        ds = Data_structure_HClustering(n=5, centers=True)
        ds.merge_clusters(0, 1, new_center_from_cluster=0)
        steps = ds.get_steps()

    Wichtig:
        Wenn diese Klasse in hierarchischen Clustering Algorithmen verwendet wird, kann auch der
        bereits implementierte HTML-Builder genutzt werden! Diese Klasse gibt die Steps exakt so zurück,
        wie der HierarchicalHtmlBuilder sie benötigt!
    """

    def __init__(self, n, centers):
        self.centers = centers
        self.n = n
        self.steps = []
        self.current_clustering = []
        self.init_steps()

    def init_steps(self):
        """
        Initialisiert den ersten Schritt des Clustering-Prozesses.

        Für jeden Datenpunkt wird ein individuelles Cluster mit einer eindeutigen Farbe erstellt.
        Die Farbe wird aus einer HLS-Farbpalette generiert. Es wird zwischen zwei Fällen unterschieden:

        1. Wenn `self.centers` gesetzt ist:
            - Jeder Punkt wird als eigenes Cluster betrachtet.
            - Zusätzlich wird der Index des jeweiligen Zentrums (`center_idx`) gespeichert.
            - Diese Struktur ist insbesondere für Algorithmen mit expliziten Clusterzentren relevant
                (z. B. Gonzalez oder Dasgupta-Long).

        2. Wenn `self.centers` nicht gesetzt ist:
            - Jeder Punkt wird ebenfalls als eigenes Cluster betrachtet, aber ohne Angabe eines Zentrums.

        Für beide Fälle wird der initiale Clustering-Zustand im Attribut `self.steps` als erster Schritt gespeichert.
        Dieser dient als Ausgangspunkt für die schrittweise Visualisierung des Clusterbildungsprozesses.
        """
        colors_rgb = sns.color_palette("hls", n_colors=self.n)
        colors_hex = [mcolors.to_hex(c) for c in colors_rgb]

        if self.centers:
            self.current_clustering = [{
                "points": {i},
                "center_idx": i,
                "color": colors_hex[i]
            } for i in range(self.n)]

            self.steps.append([{
                "point_ids": c["points"].copy(),
                "center_ids": c["center_idx"],
                "color": c["color"]
            } for c in self.current_clustering])
        else:
            self.current_clustering = [{
                "points": {i},
                "color": colors_hex[i]
            } for i in range(self.n)]

            self.steps.append([{
                "point_ids": c["points"].copy(),
                "color": c["color"]
            } for c in self.current_clustering])


    def merge_clusters(self, idx1, idx2, new_center_from_cluster):
        """
        Führt zwei Cluster, die die Punkte `idx1` und `idx2` enthalten, zu einem neuen Cluster zusammen.

        Dabei wird der neue Cluster aus der Vereinigungsmenge der Punkte der beiden alten Cluster gebildet.
        Abhängig vom Wert `new_center_from_cluster` wird festgelegt, ob ein Clusterzentrum beibehalten wird
        (falls `self.centers` gesetzt ist). Ansonsten wird nur die Punktmenge und Farbe übernommen.

        Parameter:
            idx1 (int): Index des ersten Punktes (aus dem ersten zu verschmelzenden Cluster).
            idx2 (int): Index des zweiten Punktes (aus dem zweiten zu verschmelzenden Cluster).
            new_center_from_cluster (int): Index des Punktes, dessen ursprüngliches Clusterzentrum
                                            als Zentrum für das neue Cluster verwendet werden soll.
                                            Wird ignoriert, wenn `self.centers` nicht gesetzt ist.

        Ablauf:
            - Identifiziere die beiden zu verschmelzenden Cluster (`c1`, `c2`).
            - Erstelle ein neues Cluster mit der vereinigten Punktmenge beider Cluster.
            - Übernehme Farbe und ggf. Zentrum entsprechend der Vorgabe.
            - Entferne `c1` und `c2` aus `self.current_clustering`.
            - Füge das neue Cluster hinzu.
            - Speichere den neuen Zustand in `self.steps` zur späteren Visualisierung.

        Hinweise:
            - Wenn `self.centers` gesetzt ist, wird zusätzlich `center_idx` im Cluster gespeichert.
            - Der Farbwert wird immer von dem Cluster übernommen, dessen Zentrum übernommen wird
                  (bzw. standardmäßig von `c2`, falls kein Zentrum gesetzt ist).
        """

        c1 = next(c for c in self.current_clustering if idx1 in c["points"])
        c2 = next(c for c in self.current_clustering if idx2 in c["points"])
        new_cluster = None

        if idx1 == new_center_from_cluster:
            new_cluster = {
                "points": c1["points"].union(c2["points"]),
                "center_idx": c1["center_idx"],
                "color": c1["color"]
            }
        elif idx2 == new_center_from_cluster:
            new_cluster = {
                "points": c1["points"].union(c2["points"]),
                "center_idx": c2["center_idx"],
                "color": c2["color"]
            }
        else:
            new_cluster = {
                "points": c1["points"].union(c2["points"]),
                "color": c2["color"]
            }

        self.current_clustering.remove(c1)
        self.current_clustering.remove(c2)
        self.current_clustering.append(new_cluster)

        if self.centers:
            self.steps.append([{
                "point_ids": c["points"].copy(),
                "center_ids": c["center_idx"],
                "color": c["color"]
            } for c in self.current_clustering])
        else:
            self.steps.append([{
                "point_ids": c["points"].copy(),
                "color": c["color"]
            } for c in self.current_clustering])

    def get_steps(self):
        """
        Gibt die Liste aller gespeicherten Clusterzustände im Verlauf des Algorithmus zurück.

        Rückgabe:
            List[List[Dict]]: Eine Liste von Clustering-Schritten. Jeder Eintrag repräsentiert einen
            vollständigen Zustand des Clusterings zu einem bestimmten Zeitpunkt im Algorithmus.
            Die einzelnen Cluster enthalten u.a. die Punkt-IDs, Farbzuweisungen und ggf. Zentrum-IDs.

        Beispielstruktur eines Eintrags:
        [
            {
                "point_ids": {0, 1, 2},
                "center_ids": 0,
                "color": "#aabbcc"
            },
            ...
        ]
        """
        return self.steps