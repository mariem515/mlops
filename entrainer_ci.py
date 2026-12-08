import shutil
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Préparer les données d'entraînement
df = pd.read_csv("churn_data.csv")
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# Entraîner le modèle avec une graine fixe
modele = RandomForestClassifier(n_estimators=100, random_state=42)
modele.fit(X, y)

# Remplacer le modèle local par celui qui vient d'être entraîné
dossier_modele = Path("model")
if dossier_modele.exists():
    shutil.rmtree(dossier_modele)

mlflow.sklearn.save_model(
    modele,
    str(dossier_modele),
    serialization_format="cloudpickle",
)
print("Modèle entraîné et enregistré dans model/")