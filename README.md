# Redes Bayesianas: Red de la Alarma

Proyecto del **Diplomado en Inteligencia Artificial**. Implementa la red bayesiana clásica de la alarma con [pgmpy](https://pgmpy.org/) y una interfaz web en Flask para calcular probabilidades con `VariableElimination`.

```
  Robo      Terremoto
     \        /
      Alarma
     /      \
  Juan     Maria
```

## Estructura

```
BayesianNetwork_Course/
├── bayesianNetwork_alarm.py   # Red bayesiana y consultas de ejemplo en consola
├── app.py                     # Red + servidor Flask + motor de inferencia (API JSON)
├── index.html                 # Interfaz gráfica (HTML, CSS y JavaScript)
├── alarm_diagram.png          # Diagrama de la red
└── alarm-relation.png         # Tabla de probabilidades de la alarma
requirements.txt               # Dependencias de Python
```

## Instalación

```bash
git clone https://github.com/Gael-AH444/Bayesian-Networks.git
cd Bayesian-Networks
python -m venv .venv
```

Activa el entorno virtual:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS / Linux: `source .venv/bin/activate`

Instala las dependencias:

```bash
pip install -r requirements.txt
```

## Uso

### Consultas en consola

```bash
cd BayesianNetwork_Course
python bayesianNetwork_alarm.py
```

### Aplicación web

```bash
cd BayesianNetwork_Course
python app.py
```

Abre **http://127.0.0.1:5000** en el navegador. La terminal debe permanecer abierta mientras usas la aplicación.

En la interfaz puedes:

- Ver la estructura de la red, con flechas dirigidas.
- Seleccionar evidencias en cualquier nodo y pulsar **Calcular probabilidades**.
- Pulsar **Limpiar evidencias** para volver a las probabilidades iniciales.
- Consultar la tabla general con cada estado, su probabilidad y si es *Evidencia conocida* o *Inferencia*.

## Ejemplos de inferencia

| Evidencias | Resultado |
|---|---|
| Ninguna | P(Alarma = Si) = 0.2516 % |
| Juan = Si, María = Si | P(Robo = Si) = 28.4172 % |
| Juan = Si, María = Si, Terremoto = Si | P(Robo = Si) = 0.3262 % (*explaining away*) |

## API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Interfaz gráfica |
| GET | `/api/red` | Nodos, estados, relaciones y niveles de la red |
| POST | `/api/inferencia` | Recibe `{"evidencia": {"Nodo": "Estado"}}` y devuelve las probabilidades de todos los nodos |
