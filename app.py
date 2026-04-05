from flask import Flask, render_template, request, jsonify
import numpy as np
from scipy.optimize import linear_sum_assignment
import time
import webbrowser

app = Flask(__name__)

def solve_uzawa(n, C, D, b, lambdas_init, N_max=100, eps=1e-5):
    """Реализация алгоритма Удзавы из пособия [cite: 29-45]"""
    lambdas = np.array(lambdas_init, dtype=float)
    N = 0
    start_time = time.time()
    
    X_final = None
    while N < N_max:
        # Шаг 2: Формирование G и решение задачи о назначениях [cite: 32, 33]
        weighted_D = np.tensordot(lambdas, D, axes=([0], [0]))
        G = C + weighted_D
        row_ind, col_ind = linear_sum_assignment(G)
        
        X_N = np.zeros((n, n), dtype=int)
        X_N[row_ind, col_ind] = 1
        
        # Шаг 3: Вычисление субградиента 
        subgradient = np.sum(D * X_N, axis=(1, 2)) - b
        
        # Шаг 4: Проверка остановки [cite: 38-40]
        if np.sum(np.abs(subgradient)) <= eps:
            X_final = X_N
            break
            
        # Шаг 5: Обновление лямбда с проекцией [+] [cite: 42-44]
        psi_N = 1.0 / (N + 1)
        lambdas = np.maximum(0, lambdas + psi_N * subgradient)
        X_final = X_N
        N += 1
        
    end_time = time.time()
    optimal_value = np.sum(C * X_final)
    
    return {
        "x_matrix": X_final.tolist(),
        "optimal_value": float(optimal_value),
        "execution_time": round(end_time - start_time, 4),
        "lambdas": lambdas.tolist()
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/solve', methods=['POST'])
def solve():
    data = request.json
    try:
        n = int(data['n'])
        K = int(data['K'])
        N_max = int(data['N_max'])
        C = np.array(data['C'])
        D = np.array(data['D']) # Теперь это (K, n, n)
        b = np.array(data['b'])
        l_init = np.array(data['lambda_0'])
        
        # Вызываем алгоритм (функция solve_uzawa остается прежней)
        result = solve_uzawa(n, C, D, b, l_init, N_max=N_max)
        
        return jsonify({
            "x_matrix": result["x_matrix"],
            "lambdas": result["lambdas"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    webbrowser.open("http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000)