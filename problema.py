import numpy as np
import random

# PARÂMETROS
num_cidades = 5               # Número de cidades
num_formigas = 10             # Número de formigas
num_iteracoes = 100           # Iterações
evaporacao = 0.5              # Taxa de evaporação do feromônio
alfa = 1.0                    # Influência do feromônio
beta = 5.0                    # Influência da distância heurística
Q = 100                       # Quantidade de feromônio depositado

# MATRIZ DE DISTÂNCIAS ENTRE CIDADES (aleatória para o exemplo)
np.random.seed(42)
distancias = np.random.randint(10, 100, size=(num_cidades, num_cidades))
np.fill_diagonal(distancias, 0)  # Distâncias das cidades a si mesmas são zero

# MATRIZ DE FEROMÔNIO INICIAL
feromonio = np.ones((num_cidades, num_cidades)) * 0.1

# Função para calcular a probabilidade de escolha da próxima cidade
def calcular_probabilidade(cidade_atual, nao_visitadas, feromonio, distancias, alfa, beta):
    probabilidades = []
    for cidade in nao_visitadas:
        numerador = (feromonio[cidade_atual][cidade] ** alfa) * ((1 / distancias[cidade_atual][cidade]) ** beta)
        probabilidades.append(numerador)
    soma = sum(probabilidades)
    return [p / soma for p in probabilidades]

# Função principal do ACO
def ant_colony_optimization(distancias, feromonio, num_formigas, num_iteracoes, evaporacao, alfa, beta, Q):
    num_cidades = len(distancias)
    melhor_caminho = None
    melhor_custo = float('inf')

    for iteracao in range(num_iteracoes):
        caminhos = []      # Armazena os caminhos de todas as formigas
        custos = []        # Armazena os custos de cada caminho

        # Cada formiga cria um caminho
        for _ in range(num_formigas):
            cidade_inicial = random.randint(0, num_cidades - 1)
            caminho = [cidade_inicial]
            nao_visitadas = set(range(num_cidades)) - {cidade_inicial}
            custo = 0

            cidade_atual = cidade_inicial
            while nao_visitadas:
                probabilidades = calcular_probabilidade(cidade_atual, list(nao_visitadas), feromonio, distancias, alfa, beta)
                prox_cidade = random.choices(list(nao_visitadas), weights=probabilidades)[0]
                caminho.append(prox_cidade)
                custo += distancias[cidade_atual][prox_cidade]
                cidade_atual = prox_cidade
                nao_visitadas.remove(prox_cidade)

            # Fechar o ciclo (voltar à cidade inicial)
            caminho.append(cidade_inicial)
            custo += distancias[cidade_atual][cidade_inicial]
            caminhos.append(caminho)
            custos.append(custo)

            # Atualizar o melhor caminho
            if custo < melhor_custo:
                melhor_caminho = caminho
                melhor_custo = custo

        # Atualização do feromônio
        feromonio *= (1 - evaporacao)  # Evaporação
        for i, caminho in enumerate(caminhos):
            for j in range(len(caminho) - 1):
                cidade1, cidade2 = caminho[j], caminho[j + 1]
                feromonio[cidade1][cidade2] += Q / custos[i]
                feromonio[cidade2][cidade1] += Q / custos[i]

        print(f"Iteração {iteracao + 1}: Melhor custo até agora = {melhor_custo}")

    return melhor_caminho, melhor_custo

# Executar o algoritmo
melhor_caminho, melhor_custo = ant_colony_optimization(
    distancias, feromonio, num_formigas, num_iteracoes, evaporacao, alfa, beta, Q
)

# Mostrar resultados
print("\nMatriz de distâncias:")
print(distancias)
print("\nMelhor caminho encontrado:")
print(melhor_caminho)
print("Custo do melhor caminho:")
print(melhor_custo)
