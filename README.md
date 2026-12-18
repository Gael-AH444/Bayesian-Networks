# Bayesian Networks: The Alarm Network

Project for the **Diplomado en Inteligencia Artificial** (Artificial Intelligence Diploma). It implements the classic alarm Bayesian network with [pgmpy](https://pgmpy.org/) and a Flask web interface that computes probabilities with `VariableElimination`.

```
  Robo      Terremoto
     \        /
      Alarma
     /      \
  Juan     Maria
```

The node and state names are in Spanish: *Robo* = Burglary, *Terremoto* = Earthquake, *Alarma* = Alarm, *Juan* and *María* = the neighbors who may call, *Si* / *No* = Yes / No.

## Project structure

```
BayesianNetwork_Course/
├── bayesianNetwork_alarm.py   # Bayesian network and example queries in the console
├── app.py                     # Network + Flask server + inference engine (JSON API)
├── index.html                 # Web interface (HTML, CSS and JavaScript)
├── alarm_diagram.png          # Network diagram
└── alarm-relation.png         # Alarm probability table
requirements.txt               # Python dependencies
```

## Installation

```bash
git clone https://github.com/Gael-AH444/Bayesian-Networks.git
cd Bayesian-Networks
python -m venv .venv
```

Activate the virtual environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Console queries

```bash
cd BayesianNetwork_Course
python bayesianNetwork_alarm.py
```

### Web application

```bash
cd BayesianNetwork_Course
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Keep the terminal open while you use the application.

The interface is in Spanish. In it you can:

- See the network structure, with directed arrows.
- Choose evidence for any node and click **Calcular probabilidades** (Calculate probabilities).
- Click **Limpiar evidencias** (Clear evidence) to return to the initial probabilities.
- Check the summary table with each state, its probability, and whether it is *Evidencia conocida* (known evidence) or *Inferencia* (inference).

## Inference examples

| Evidence | Result |
|---|---|
| None | P(Alarma = Si) = 0.2516 % |
| Juan = Si, María = Si | P(Robo = Si) = 28.4172 % |
| Juan = Si, María = Si, Terremoto = Si | P(Robo = Si) = 0.3262 % (*explaining away*) |

## API

| Method | Route | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/api/red` | The network's nodes, states, relationships and levels |
| POST | `/api/inferencia` | Receives `{"evidencia": {"Node": "State"}}` and returns the probabilities of every node |
