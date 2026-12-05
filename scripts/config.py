"""Constantes communes au projet (source unique) : cibles, unités, graine et découpage."""

# Deux cibles prédites à partir des seules données structurelles des bâtiments
CIBLES = {
    "energie": "SiteEnergyUse(kBtu)",
    "ges": "TotalGHGEmissions",
}
UNITES = {"energie": "kBtu", "ges": "tCO₂e"}
LIBELLES = {
    "energie": "consommation d'énergie",
    "ges": "émissions de CO₂",
}
# Variable qui sert à stratifier le découpage train/test : le même découpage est utilisé
# pour les deux cibles, afin que leurs modèles soient évalués sur les mêmes bâtiments.
CIBLE_STRATIFICATION = "energie"

TAILLE_TEST = 0.3
GRAINE = 42

# Carte des bâtiments : Latitude/Longitude sont converties en coordonnées planes X, Y (en km)
# par rapport à un point fixe (hôtel de ville de Seattle). Le point est fixé une fois pour toutes,
# sans rien apprendre sur les données : train et test partagent donc exactement la même carte.
CENTRE_LATITUDE = 47.6038
CENTRE_LONGITUDE = -122.3301
RAYON_TERRE_KM = 6371.0088
