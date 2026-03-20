import random

########################################
###     Creación del perceptron      ###
########################################

class Perceptron:
    def __init__(self):
        self.w1 = random.uniform(-1, 1) 
        self.w2 = random.uniform(-1, 1)    
        self.bias = random.uniform(-1, 1)    

    def prediccion(self, x1, x2):
        resultado = self.w1 * x1 + self.w2 * x2 + self.bias
        if resultado >= 0:
            return 1
        else:
            return 0
        
########################################
###   Entrenamiento del perceptron   ###
########################################

def train(perceptron, tablaNand, rango_aprendizaje = 0.1, generaciones = 25):
    print ("Pesos iniciales: ")
    print ("w1: ", round(perceptron.w1,2), 
           "w2: ", round(perceptron.w2, 2),
           "bias: ", round(perceptron.bias, 2)
    )

    # Se realiza el entrenamiento generacion tras generacion
    for generacion in range(generaciones):
        for x1, x2, y_real in tablaNand:
            y_prediccion = perceptron.prediccion(x1, x2)
            error = y_real - y_prediccion

            perceptron.w1 += rango_aprendizaje * error * x1
            perceptron.w2 += rango_aprendizaje * error * x2
            perceptron.bias += rango_aprendizaje * error    

        print(f"Generación {generacion + 1}:"
                f"w1 = {round(perceptron.w1, 2)}"
                f"w2 = {round(perceptron.w2, 2)}"
                f"bias = {round(perceptron.bias, 2)}"
        )

########################################
###      Prueba del perceptron       ###
########################################
def prueba(perceptron, tablaNand):
    print("Resultados")
    
    for x1, x2, _ in tablaNand:
        resultado = perceptron.prediccion(x1, x2)
        print(f"{x1} NAND {x2} = {resultado}")

def main():
    tablaNand = [
        (0,0,1),
        (0,1,1),
        (1,0,1),
        (1,1,0)
    ]

    perceptron = Perceptron()

    train(perceptron, tablaNand, rango_aprendizaje=0.1, generaciones=25)

    prueba(perceptron, tablaNand)

if __name__ == "__main__":
    main()