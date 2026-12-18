"""
==============================================================================
 app.py - Red Bayesiana de la Alarma con interfaz web (Flask)
 Diplomado en Inteligencia Artificial
==============================================================================

 Contenido:
   1. Importaciones
   2. Red bayesiana original (nodos, relaciones y tablas SIN modificar)
   3. Motor de inferencia (VariableElimination)
   4. Funciones auxiliares genéricas (estados, niveles, preguntas)
   5. Cálculo de probabilidades
   6. Aplicación Flask y rutas (API JSON)
   7. Punto de entrada

 Todas las funciones de las secciones 4 a 6 leen la información directamente
 del modelo, por lo que NO dependen de los nombres de los nodos ni de sus
 estados, ni de que las variables sean binarias.
==============================================================================
"""

# =============================================================================
# 1. IMPORTACIONES
# =============================================================================
import math
import warnings

import networkx as nx
from flask import Flask, jsonify, render_template, request
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Las advertencias internas de pgmpy (FutureWarning) no afectan los resultados.
warnings.filterwarnings("ignore", category=FutureWarning)


# =============================================================================
# 2. RED BAYESIANA ORIGINAL (sin cambios en nodos, estados ni probabilidades)
# =============================================================================

#Define structure of the Bayesian Network
modelo = DiscreteBayesianNetwork([
    ("Robo","Alarma"),
    ("Terremoto","Alarma"),
    ("Alarma","Juan"),
    ("Alarma","Maria")
])

#Probability tables for each variable, whiout parents
cpd_robo = TabularCPD(
    variable="Robo",
    variable_card=2,          # How many states the variable can take (Si / No)
    values=[[0.001],          # P(Robo = Si)
            [0.999]],         # P(Robo = No)
    state_names={"Robo": ["Si", "No"]}
)

cpd_terremoto = TabularCPD(
    variable="Terremoto",
    variable_card=2,           # How many states the variable can take (Si / No)
    values=[[0.002],
            [0.998]],
    state_names={"Terremoto": ["Si", "No"]}
)

# Scenary with parents, so we need to define the probability table with the parents states
# The img alarm-relations shown all the possible combinations of the parents states, and the probability of the child variable given those states.
cpd_alarma = TabularCPD(
    variable="Alarma",
    variable_card=2,
    values=[
        [0.95, 0.94, 0.29, 0.001],  # alarma SI
        [0.05, 0.06, 0.71, 0.999]   # alarma NO
    ],
    evidence=["Robo", "Terremoto"], # variable parents, in this case the alarm has two parents, the robbery and the earthquake
    evidence_card=[2, 2], # number of states of each parent variable, Robbery has 2 states (Si / No) and Earthquake has 2 states (Si / No)
    state_names={
        "Alarma": ["Si", "No"],
        "Robo": ["Si", "No"],
        "Terremoto": ["Si", "No"]
    }
)

# Probability tables for each variable, with parents - Neighbors
cpd_juan = TabularCPD(
    variable="Juan",
    variable_card=2,
    values=[
        [0.90, 0.05],
        [0.10, 0.95]
    ],
    evidence=["Alarma"],
    evidence_card=[2],
    state_names={
        "Juan": ["Si", "No"],
        "Alarma": ["Si", "No"]
    }
)

cpd_maria = TabularCPD(
    variable="Maria",
    variable_card=2,
    values=[
        [0.700, 0.010],
        [0.300, 0.990]
    ],
    evidence=["Alarma"],
    evidence_card=[2],
    state_names={
        "Maria": ["Si", "No"],
        "Alarma": ["Si", "No"]
    }
)

# Add the probability tables to the model
modelo.add_cpds(
    cpd_robo,
    cpd_terremoto,
    cpd_alarma,
    cpd_juan,
    cpd_maria
)

# Check if the model is valid - model quality check
# (Si el modelo no es válido, la aplicación se detiene con un mensaje claro.)
if not modelo.check_model():
    raise RuntimeError("El modelo bayesiano no es válido. Revisa las tablas de probabilidad.")


# =============================================================================
# 3. MOTOR DE INFERENCIA
# =============================================================================
# VariableElimination calcula P(variables | evidencias) eliminando (sumando)
# una a una las variables ocultas, en lugar de enumerar la distribución
# conjunta completa.
inferencia = VariableElimination(modelo)

# Textos del encabezado de la interfaz.
NOMBRE_RED = "Red Bayesiana de la Alarma"
SUBTITULO = "Diplomado en Inteligencia Artificial"


# =============================================================================
# 4. FUNCIONES AUXILIARES GENÉRICAS
# =============================================================================

def obtener_estados(nodo):
    """Devuelve la lista de estados de un nodo, en el orden de su CPD."""
    cpd = modelo.get_cpds(nodo)
    return list(cpd.state_names[nodo])


def calcular_niveles():
    """
    Organiza los nodos por jerarquía:
      - Nivel 0: nodos sin padres (causas raíz).
      - Nivel n: 1 + el nivel máximo de sus padres.
    Dentro de cada nivel, los nodos se ordenan según la posición promedio de
    sus padres (heurística del baricentro) para reducir cruces de flechas.
    """
    nivel_de = {}
    for nodo in nx.topological_sort(modelo):
        padres = list(modelo.get_parents(nodo))
        nivel_de[nodo] = 0 if not padres else 1 + max(nivel_de[p] for p in padres)

    total_niveles = max(nivel_de.values()) + 1 if nivel_de else 0
    niveles = [[] for _ in range(total_niveles)]

    # Nivel 0: se respeta el orden en que se definieron los nodos.
    niveles[0] = [n for n in modelo.nodes() if nivel_de[n] == 0]

    # Niveles siguientes: orden por baricentro de los padres.
    posicion = {n: i for i, n in enumerate(niveles[0])}
    for k in range(1, total_niveles):
        candidatos = [n for n in modelo.nodes() if nivel_de[n] == k]

        def baricentro(n):
            padres = list(modelo.get_parents(n))
            return sum(posicion.get(p, 0) for p in padres) / len(padres)

        niveles[k] = sorted(candidatos, key=baricentro)
        for i, n in enumerate(niveles[k]):
            posicion[n] = i

    return niveles, nivel_de


def unir_nombres(nombres):
    """Convierte ['A', 'B', 'C'] en '«A», «B» y «C»'."""
    citados = [f"«{n}»" for n in nombres]
    if len(citados) <= 1:
        return "".join(citados)
    return ", ".join(citados[:-1]) + " y " + citados[-1]


def generar_pregunta(nodo):
    """Genera automáticamente una pregunta comprensible para cada nodo."""
    estados = " / ".join(str(e) for e in obtener_estados(nodo))
    padres = list(modelo.get_parents(nodo))
    if padres:
        return (f"¿Cuál es la probabilidad de cada estado de «{nodo}» ({estados}), "
                f"considerando la influencia de {unir_nombres(padres)}?")
    return f"¿Cuál es la probabilidad de cada estado de «{nodo}» ({estados})?"


# Estructura de la red calculada una sola vez al iniciar.
NIVELES, NIVEL_DE = calcular_niveles()
NODOS_ORDENADOS = [n for nivel in NIVELES for n in nivel]


# =============================================================================
# 5. CÁLCULO DE PROBABILIDADES
# =============================================================================

def validar_evidencias(evidencia_json):
    """
    Convierte las evidencias recibidas en JSON ({"nodo": "estado"}) al formato
    que espera pgmpy, verificando que cada nodo y cada estado existan.
    Los valores vacíos o nulos significan «Sin evidencia».
    """
    if evidencia_json is None:
        return {}
    if not isinstance(evidencia_json, dict):
        raise ValueError("Las evidencias deben enviarse como un objeto JSON {nodo: estado}.")

    evidencia = {}
    for nodo, estado in evidencia_json.items():
        if estado is None or estado == "":
            continue  # «Sin evidencia»
        if nodo not in NODOS_ORDENADOS:
            raise ValueError(f"El nodo «{nodo}» no existe en la red bayesiana.")
        # Se compara como texto para admitir estados numéricos o de texto.
        coincidencias = [e for e in obtener_estados(nodo) if str(e) == str(estado)]
        if not coincidencias:
            raise ValueError(f"El estado «{estado}» no es válido para el nodo «{nodo}».")
        evidencia[nodo] = coincidencias[0]
    return evidencia


def calcular_probabilidades(evidencia):
    """
    Calcula la distribución individual de cada nodo.
      - Nodos con evidencia: 100 % al estado observado y 0 % a los demás.
      - Nodos sin evidencia: P(nodo | evidencias) con VariableElimination.
    Devuelve un diccionario {nodo: {"tipo": ..., "probabilidades": [...]}}.
    """
    resultados = {}

    # 5.1 Nodos con evidencia conocida.
    for nodo, estado_observado in evidencia.items():
        resultados[nodo] = {
            "tipo": "evidencia",
            "probabilidades": [
                {"estado": str(e), "porcentaje": 100.0 if e == estado_observado else 0.0}
                for e in obtener_estados(nodo)
            ],
        }

    # 5.2 Nodos sin evidencia: una sola llamada con joint=False devuelve
    #     una tabla independiente para cada variable consultada.
    consulta = [n for n in NODOS_ORDENADOS if n not in evidencia]
    if consulta:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # p. ej. divisiones entre cero
            factores = inferencia.query(
                variables=consulta,
                evidence=evidencia or None,
                joint=False,
                show_progress=False,
            )

        for nodo in consulta:
            factor = factores[nodo]
            estados_factor = factor.state_names[nodo]
            valores = [float(v) for v in factor.values]

            # Una combinación de evidencias con probabilidad 0 produce NaN.
            if any(not math.isfinite(v) for v in valores):
                raise ValueError(
                    "La combinación de evidencias seleccionada es imposible "
                    "(su probabilidad es 0). Cambia alguna de las evidencias."
                )

            # Se respeta el orden original de los estados del nodo.
            valor_de = dict(zip(estados_factor, valores))
            resultados[nodo] = {
                "tipo": "inferencia",
                "probabilidades": [
                    {"estado": str(e), "porcentaje": valor_de[e] * 100.0}
                    for e in obtener_estados(nodo)
                ],
            }

    return resultados


# =============================================================================
# 6. APLICACIÓN FLASK Y RUTAS
# =============================================================================
# template_folder="." -> index.html se encuentra en la misma carpeta que app.py
app = Flask(__name__, template_folder=".")
app.json.ensure_ascii = False  # Conserva acentos y «» en las respuestas JSON


@app.route("/")
def inicio():
    """Entrega la interfaz gráfica (index.html)."""
    return render_template("index.html")


@app.route("/api/red", methods=["GET"])
def api_red():
    """Describe la estructura de la red: nodos, estados, relaciones y niveles."""
    nodos = [
        {
            "nombre": nodo,
            "estados": [str(e) for e in obtener_estados(nodo)],
            "padres": list(modelo.get_parents(nodo)),
            "hijos": list(modelo.get_children(nodo)),
            "nivel": NIVEL_DE[nodo],
            "pregunta": generar_pregunta(nodo),
        }
        for nodo in NODOS_ORDENADOS
    ]
    return jsonify({
        "nombre": NOMBRE_RED,
        "subtitulo": SUBTITULO,
        "niveles": NIVELES,
        "nodos": nodos,
        "aristas": [[origen, destino] for origen, destino in modelo.edges()],
    })


@app.route("/api/inferencia", methods=["POST"])
def api_inferencia():
    """
    Recibe:   {"evidencia": {"Nodo": "Estado", ...}}
    Devuelve: {"evidencia": {...}, "resultados": {"Nodo": {"tipo", "probabilidades"}}}
    """
    datos = request.get_json(silent=True)
    if datos is None:
        return jsonify({"error": "La solicitud no contiene un JSON válido."}), 400

    try:
        evidencia = validar_evidencias(datos.get("evidencia", {}))
        resultados = calcular_probabilidades(evidencia)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:  # Error inesperado del motor de inferencia
        app.logger.exception("Error durante la inferencia")
        return jsonify({"error": f"Ocurrió un error inesperado al calcular: {error}"}), 500

    return jsonify({
        "evidencia": {n: str(e) for n, e in evidencia.items()},
        "resultados": resultados,
    })


@app.errorhandler(404)
def no_encontrado(_error):
    return jsonify({"error": "La ruta solicitada no existe."}), 404


@app.errorhandler(405)
def metodo_no_permitido(_error):
    return jsonify({"error": "Método HTTP no permitido para esta ruta."}), 405


# =============================================================================
# 7. PUNTO DE ENTRADA
# =============================================================================
if __name__ == "__main__":
    print(f"{NOMBRE_RED} - Modelo válido: {modelo.check_model()}")
    print("Abre en tu navegador: http://127.0.0.1:5000")
    # debug=True recarga el servidor al guardar cambios (solo para uso local).
    app.run(host="127.0.0.1", port=5000, debug=True)
