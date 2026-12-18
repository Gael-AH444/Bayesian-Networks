from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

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
print("Modelo valido: ", modelo.check_model())

# Define the inference method
inferencia = VariableElimination(modelo) # VariableElimination is a method for performing inference in Bayesian Networks.

#Inferencia de probabilidades
print("---UNA SOLA TABLA RESULTADO---")
resultado = inferencia.query(
    variables = ["Robo"],
    evidence = {
        "Juan": "Si",
        "Maria": "Si"
    },
)

print(resultado)

print("---DOS TABLA RESULTADO---")
resultado = inferencia.query(
    variables = ["Robo","Terremoto"],
    evidence = {
        "Juan": "Si",
        "Maria": "Si"
    },
    joint = False #Probabilidades individuales de cada evento.
)

print(resultado["Robo"], resultado["Terremoto"], sep="\n")

print("---CUALQUIER NÚMERO TABLA RESULTADO---")
resultado = inferencia.query(
    variables = ["Robo","Terremoto","Alarma"],
    evidence = {
        "Juan": "Si",
        "Maria": "Si"
    },
    joint = False
)
for nodo in resultado:
    print(resultado[nodo], sep="\n")