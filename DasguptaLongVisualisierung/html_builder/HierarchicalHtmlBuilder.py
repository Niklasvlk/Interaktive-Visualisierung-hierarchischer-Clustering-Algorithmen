import matplotlib
matplotlib.use('Agg')
import numpy as np
import plotly.express as px
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram
import io
import base64

class HierarchicalHtmlBuilder:
    """
    Diese Klasse dient der Erstellung interaktiver HTML-Darstellungen für die Visualisierung
    hierarchischer Clustering-Algorithmen, insbesondere im Rahmen einer Schritt-für-Schritt-Darstellung.

    Sie kapselt die HTML-Erzeugung für:
    - die Cluster-Visualisierung mit Plotly (inkl. farbiger Punktdarstellung und Clusterkreise),
    - eine dynamische Pseudocode-Ansicht,
    - Zusatzinformationen wie z.B. das finale Dendrogramm.

    Attribute:
        algorithm (object): Eine Instanz eines Clustering-Algorithmus, der die Methoden `get_clustering()`, `get_pseudocode()` und `get_zusatzinfos()` bereitstellt.
        df (pd.DataFrame): Der ursprüngliche Datensatz, der geclustert wurde (enthält 'x', 'y' und ggf. 'index').
        algorithm_steps (list): Liste der Cluster-Zustände für jeden Schritt des Algorithmus.
    """

    def __init__(self, algorithm, df):
        self.algorithm = algorithm
        self.df = df
        self.algorithm_steps = algorithm.get_clustering()

    def construct_html_plot(self, current_step):
        """
        Erzeugt eine HTML-Darstellung eines Plotly-Diagramms für den aktuellen Schritt im
        Clustering-Prozess. Jeder Punkt wird eingefärbt entsprechend seiner Clusterzugehörigkeit.
        Bei zusammengesetzten Clustern wird zusätzlich ein Kreis um das jeweilige Clusterzentrum gezeichnet.

        Parameter:
            current_step (int): Der aktuelle Schritt im Clustering-Prozess.

        Rückgabe:
            str: HTML-Fragment, das den interaktiven Plotly-Plot für die Website-Darstellung enthält.
        """

        current_clustering = self.algorithm_steps[current_step]

        # === Clusterfarben setzen ===
        count = 0
        for cluster in current_clustering:
            current_color = cluster['color']
            for point in cluster['point_ids']:
                self.df.loc[point, 'group'] = current_color
            count += 1

        # === Streudiagramm erzeugen ===
        fig = px.scatter(self.df, x='x', y='y')

        fig.update_traces(
            marker=dict(color=self.df['group']),
            customdata=self.df[['index']].values,
            hovertemplate="Punkt: %{customdata[0]}<br>x: %{x}<br>y: %{y}"
        )

        fig.update_layout(
            autosize=False,
            width=700,
            height=700,
            xaxis=dict(range=[self.df['x'].min() - 1, self.df['x'].max() + 1]),
            yaxis=dict(range=[self.df['y'].min() - 1, self.df['y'].max() + 1]),
            showlegend=False
        )

        # === Kreise um Clusterzentren zeichnen ===
        if current_step != 0 and self.algorithm.got_centers():
            for cluster in current_clustering:
                if len(cluster['point_ids']) > 1:
                    filtered_df = self.df.loc[list(cluster['point_ids'])]
                    center = self.df.loc[cluster['center_ids']]
                    x = center['x']
                    y = center['y']
                    filtered_df['distance'] = np.sqrt(
                        (filtered_df['x'] - x) ** 2 + (filtered_df['y'] - y) ** 2)
                    max_distance = filtered_df['distance'].max()
                    color = center['group']
                    fig.add_shape(type='circle',
                                  xref='x', yref='y',
                                  x0=x - max_distance, y0=y - max_distance,
                                  x1=x + max_distance, y1=y + max_distance,
                                  line=dict(color=color, width=2))

        return fig.to_html(full_html=False)

    def construct_pseudocode(self, current_step):
        """
            Erzeugt HTML-Code zur Darstellung des Pseudocodes des Algorithmus für einen gegebenen Schritt.
            Jeder Schritt bzw. Block wird farblich hervorgehoben, basierend auf einer vom Algorithmus
            gelieferten Farbkodierung.

            Parameter:
                current_step (int): Der aktuelle Schritt im Algorithmusablauf.

            Rückgabe:
                str: HTML-String mit farbigen Boxen, die den Pseudocode visuell darstellen.
        """

        box_infos = self.algorithm.get_pseudocode(current_step)
        html_boxes = '<div class="pseudocode-container">\n'

        if not box_infos:
            return "<p><em>Pseudocode nicht verfügbar.</em></p>"

        for color, label in box_infos:
            html_boxes += (
                    f'<div class="pseudocode-line {color}">{label}</div>\n'
               )
        html_boxes += '</div>'

        return html_boxes

    def construct_zusatzinfos(self, current_step):
        """
            Gibt Zusatzinformationen zum aktuellen Clustering-Schritt zurück.

            Wenn der aktuelle Schritt der letzte Schritt im Clustering-Prozess ist,
            wird das finale Dendrogramm als HTML zurückgegeben. Ansonsten werden die
            Schritt-abhängigen Zusatzinformationen vom Algorithmus bereitgestellt.

        Parameter:
            current_step (int): Der aktuelle Schritt im Clustering-Prozess.

            Rückgabe:
                str: HTML-String mit Zusatzinformationen oder dem vollständigen Dendrogramm.
        """
        self.algorithm.get_zusatzinfos(current_step)
        if current_step == len(self.df)-1:
            return self._build_html_dendogramm()
        else:
            return self.algorithm.get_zusatzinfos(current_step)


    def _build_html_dendogramm(self):
        """
            Erzeugt ein Dendrogramm auf Basis der gespeicherten Clustering-Schritte und gibt es als HTML-Bild zurück.

            Die Methode durchsucht die gespeicherten Schritte des Clustering-Prozesses, rekonstruiert daraus eine
            Linkage-Matrix im Format von SciPy und erstellt mit matplotlib ein Dendrogramm. Dieses wird als PNG-Bild
            in Base64-kodierter Form in ein HTML-Image-Element eingebettet.

            Rückgabe:
                str: HTML-String, der ein eingebettetes PNG-Bild des Dendrogramms enthält.
        """

        # === Initialisierung ===
        linkage = []
        cluster_id_counter = max(point for cluster in self.algorithm_steps[0] for point in cluster['point_ids']) + 1
        cluster_mapping = {}

        # === Startbelegung: Jeder Punkt ist ein eigenes Cluster ===
        for cluster in self.algorithm_steps[0]:
            cluster_mapping[frozenset(cluster['point_ids'])] = list(cluster['point_ids'])[0]

        step_distance = 1.0

        # === Verarbeitung der Merge-Schritte ===
        for step_index in range(1, len(self.algorithm_steps)):
            previous_clusters = {frozenset(c['point_ids']) for c in self.algorithm_steps[step_index - 1]}
            current_clusters = {frozenset(c['point_ids']) for c in self.algorithm_steps[step_index]}

            # === Finde alle neuen Cluster, die durch Merging entstanden sind ===
            new_clusters = current_clusters - previous_clusters

            for new_cluster in new_clusters:
                # === Finde genau die zwei vorherigen Cluster, die in diesem Schritt verschmolzen wurden ===
                merging_clusters = []
                for old_cluster in previous_clusters:
                    if old_cluster.issubset(new_cluster):
                        merging_clusters.append(old_cluster)

                if len(merging_clusters) != 2:
                    continue  # entweder Endschritt oder fehlerhafte Daten

                # === Hole ursprüngliche Indizes der beiden verschmolzenen Cluster ===
                idx1 = cluster_mapping[merging_clusters[0]]
                idx2 = cluster_mapping[merging_clusters[1]]

                # === Stelle sicher: kleinerer Index steht zuerst in der Linkage-Matrix ===
                if idx1 > idx2:
                    idx1, idx2 = idx2, idx1

                # === Trage Merging-Schritt in die Linkage-Matrix ein ===
                linkage.append([idx1, idx2, step_distance, len(new_cluster)])

                # === Vergib neue Cluster-ID für das entstandene Cluster ===
                cluster_mapping[new_cluster] = cluster_id_counter
                cluster_id_counter += 1
                step_distance += 1.0

        # === Erzeuge Matplotlib-Diagramm des Dendrogramms ===
        linkage_matrix = np.array(linkage)
        fig, ax = plt.subplots(figsize=(6, 4))
        dendrogram(linkage_matrix, ax=ax)
        ax.set_xlabel("Punkte")
        ax.set_ylabel("Schritte")

        # === Plot in PNG-Bild konvertieren und als Base64 kodieren ===
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("utf-8")

        # === Bild in HTML-Tag einbetten und zurückgeben ===
        html = f'''
        <div style="text-align: center;">
          <img src="data:image/png;base64,{encoded}" alt="Dendrogramm"/>
          <p style="font-size: 0.9em; color: #666;">
            Abb1: In dem Dendogramm sind alle Verschmelzungsschritte des Algorithmus dargestellt.
          </p>
        </div>
        '''
        return html