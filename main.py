from src.perceptron import Perceptron
from src.dataset import training_data

# Instanciar y entrenar el modelo
model = Perceptron()
model.train(training_data)

# Predecir para un nuevo cliente [Ingreso=9, Historial=1]
prediction = model.predict([9, 1])
print(f"Predicción para el cliente [9, 1]: {prediction}")