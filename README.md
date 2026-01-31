# Agente de Tres en Raya con Q-Learning 🧠🎮

Este proyecto implementa un agente autónomo que aprende a jugar **Tres en Raya (Tic-Tac-Toe)** utilizando Aprendizaje por Refuerzo (Reinforcement Learning), específicamente el algoritmo **Q-Learning**.

El agente "entrena" jugando miles de partidas contra sí mismo para construir una tabla de conocimiento (Q-Table) que le permite tomar decisiones óptimas contra un oponente humano.

---

## 📋 Requisitos Previos

*   **Python**: Versión 3.11.6 o superior.
*   **Dependencias**: El proyecto utiliza `pygame` (si aplica para GUI) o librerías estándar.

### Verificar versión de Python
```bash
python --version
# Debería mostrar Python 3.11.x
```

---

## 🚀 Instalación

1.  **Clonar o Descargar** este repositorio.
2.  (Opcional pero recomendado) **Crear un entorno virtual**:
    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate
    
    # macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  **Instalar dependencias**:
    ```bash
    pip install -r requirements.txt
    ```
    *Nota: Si el archivo `requirements.txt` está vacío o solo tiene `pygame`, asegúrate de tener instaladas las librerías necesarias. El código base usa librerías estándar como `pickle`, `random`, `json`, `os`.*

---

## 🏃‍♂️ Cómo Usar

### 1. Entrenar al Agente 🏋️
Antes de jugar, el agente necesita aprender. Ejecuta el script de entrenamiento:

```bash
python train.py
```
*   Te pedirá el número de episodios (por defecto 200,000).
*   Al finalizar, generará un archivo `tic_tac_toe_q_table_O.pkl` (el "cerebro" del agente).

### 2. Jugar contra el Agente 🎮
Una vez entrenado (y existiendo el archivo `.pkl`), ejecuta el juego principal:

```bash
python main.py
```
*   Tú eres **X** (Juegas primero).
*   El Agente es **O**.
*   Ingresa el número de la casilla (0-8) para mover.

---

## 📂 Estructura del Proyecto

*   **`main.py`**: Punto de entrada para jugar contra el humano.
*   **`train.py`**: Script para entrenar al agente (genera el archivo `.pkl`).
*   **`agent.py`**: Implementación de la clase `QLearningAgent` y la Ecuación de Bellman.
*   **`game.py`**: Lógica del Tres en Raya (tablero, ganadores, movimientos).
*   **`docs/`**: Documentación adicional (Reporte de cumplimiento, Defensa).

---

## 🤖 ¿Cómo funciona?
El agente utiliza **Q-Learning** con una estrategia **Epsilon-Greedy**:
*   **Aprendizaje**: Se premia con +10 por ganar y se castiga con -10 por perder.
*   **Exploración**: Al inicio explora movimientos aleatorios, y gradualmente explota su conocimiento almacenado en la Tabla Q.
