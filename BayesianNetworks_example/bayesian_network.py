from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# 1. Estructura: las flechas del grafo
modelo = DiscreteBayesianNetwork([
    ("Lluvia", "Aspersor"),
    ("Lluvia", "PastoMojado"),
    ("Aspersor", "PastoMojado"),
])

# 2. Tablas de probabilidad
cpd_lluvia = TabularCPD("Lluvia", 2, [[0.8], [0.2]],
                        state_names={"Lluvia": ["no", "si"]})

# Columnas: Lluvia=no, Lluvia=si
cpd_aspersor = TabularCPD("Aspersor", 2,
                          [[0.6, 0.99],   # Aspersor = no
                           [0.4, 0.01]],  # Aspersor = si
                          evidence=["Lluvia"], evidence_card=[2],
                          state_names={"Aspersor": ["no", "si"],
                                       "Lluvia": ["no", "si"]})

# Columnas: (Asp no, Lluvia no), (Asp no, Lluvia si), (Asp si, Lluvia no), (Asp si, Lluvia si)
cpd_pasto = TabularCPD("PastoMojado", 2,
                       [[1.0, 0.2, 0.1, 0.01],   # PastoMojado = no
                        [0.0, 0.8, 0.9, 0.99]],  # PastoMojado = si
                       evidence=["Aspersor", "Lluvia"], evidence_card=[2, 2],
                       state_names={"PastoMojado": ["no", "si"],
                                    "Aspersor": ["no", "si"],
                                    "Lluvia": ["no", "si"]})

modelo.add_cpds(cpd_lluvia, cpd_aspersor, cpd_pasto)
print("Modelo válido:", modelo.check_model())

# 3. Inferencia
inferencia = VariableElimination(modelo)

# ¿Llovió, si veo el pasto mojado?
print(inferencia.query(["Lluvia"], evidence={"PastoMojado": "si"}))

# ¿Y si además sé que el aspersor estaba prendido?
print(inferencia.query(["Lluvia"], evidence={"PastoMojado": "si", "Aspersor": "si"}))