import numpy as np
from scipy.integrate import quad
from scipy.misc import derivative
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. Importar mittag_leffler desde mlmath
# ---------------------------------------------------------------------
try:
    from mlmath.mittag_leffler import ml
    def mittag_leffler(alpha, beta, z):
        return ml(z, alpha, beta)
    print("✓ Usando mlmath para Mittag-Leffler")
except ImportError:
    print("Instala mlmath: pip install mlmath")
    from scipy.special import gamma
    def mittag_leffler(alpha, beta, z, terms=150):
        result = 0.0
        for k in range(terms):
            try:
                denominator = gamma(alpha * k + beta)
                term = (z**k) / denominator
                result += term
                if abs(term) < 1e-16 * abs(result):
                    break
            except:
                break
        return result

# ---------------------------------------------------------------------
# 2. Función generalizada de Mittag-Leffler
# ---------------------------------------------------------------------
def E_general(mu, nu, k, z):
    if k == 0:
        return mittag_leffler(mu, nu, z)
    
    dx = max(1e-8, 1e-5 * abs(z)) if z != 0 else 1e-5
    try:
        return derivative(lambda x: mittag_leffler(mu, nu, x), z, dx=dx, n=k, order=3)
    except:
        if k == 1:
            return (mittag_leffler(mu, nu, z + dx) - mittag_leffler(mu, nu, z - dx)) / (2 * dx)
        else:
            return mittag_leffler(mu, nu, z)

# ---------------------------------------------------------------------
# 3. Heaviside
# ---------------------------------------------------------------------
def H(x):
    return 1.0 if x >= 0 else 0.0

# ---------------------------------------------------------------------
# 4. Función delta de Dirac (aproximación)
# ---------------------------------------------------------------------
def delta_dirac(t, epsilon=1e-4):
    """
    Aproximación de la función delta de Dirac
    Una Gaussiana muy estrecha normalizada
    """
    if abs(t) < epsilon:
        return 1.0 / (epsilon * np.sqrt(np.pi)) * np.exp(-(t/epsilon)**2)
    else:
        return 0.0

# ---------------------------------------------------------------------
# 5. Función integral con delta de Dirac
# ---------------------------------------------------------------------
def integral_term_delta(n, t, delta_val, alpha, K, F, epsilon=1e-4):
    """
    Integral especializada para f(t) = delta(t)
    """
    tau_max = t - n*delta_val
    if tau_max <= 1e-10:
        return 0.0

    # Para f(t) = delta(t), la integral se simplifica
    # ∫₀^{t-nδ} δ(t-nδ-τ) * τ^{(n+1)α-1} * E(...) dτ
    # = (t-nδ)^{(n+1)α-1} * E(...)|_{τ = t-nδ}
    
    tau_eval = tau_max  # Donde la delta es no nula (τ = t-nδ)
    
    if tau_eval > 0:
        try:
            # Evaluar el integrando en τ = t-nδ
            integrand_val = tau_eval**((n+1)*alpha - 1) * \
                          E_general(alpha/2, (n+1)*alpha, n+1, -2*K * tau_eval**(alpha/2))
            return F * integrand_val
        except:
            return 0.0
    else:
        return 0.0

# ---------------------------------------------------------------------
# 6. Solución U(t) con delta de Dirac
# ---------------------------------------------------------------------
def U_delta(t, alpha, delta_val, K, W, a, X, F, phi, N=5, epsilon=1e-4):
    """
    Solución U(t) con f(t) = delta(t) (función impulso)
    """
    total = 0.0

    # PRIMERA SUMATORIA
    for n in range(N):
        tn = t - n*delta_val
        if tn < 1e-10:
            continue

        try:
            arg = -2*K * tn**(alpha/2)
            
            if abs(arg) < 100:  # Limitar para estabilidad
                E1 = E_general(alpha/2, n*alpha + 1, n+1, arg)
                E2 = E_general(alpha/2, n*alpha + 2, n+1, arg)
                E3 = E_general(alpha/2, (n+0.5)*alpha + 1, n+1, arg)
                
                S1 = a * tn**(n*alpha) * E1
                S2 = X * tn**(n*alpha + 1) * E2
                S3 = 2*a*K * tn**((n+0.5)*alpha) * E3
                S4 = integral_term_delta(n, t, delta_val, alpha, K, F, epsilon)

                term_val = (-W**2)**n * (S1 + S2 + S3 + S4)
                
                if np.isfinite(term_val) and abs(term_val) < 1e10:
                    total += term_val
                    
        except Exception as e:
            continue

    # SEGUNDA SUMATORIA (con historia φ = 0)
    # Para φ(τ) = 0, esta suma es cero
    # for n in range(min(N, 2)):
    #     ... # φ(τ) = 0, así que omitimos

    return total

# ---------------------------------------------------------------------
# 7. EXPLORACIÓN SISTEMÁTICA
# ---------------------------------------------------------------------
def exploracion_sistematica():
    """
    Realiza la exploración sistemática con los parámetros dados
    """
    # Parámetros base
    W = 1.0
    K = 0.2
    a = 1.0  # Condición inicial u(0) = a
    X = 0.0  # Condición inicial u'(0) = X
    F = 1.0  # Amplitud del impulso
    
    # Valores a explorar
    deltas = [0.005, 0.1, 0.2, 0.5, 1.0]
    alphas = [1.0, 1.25, 1.5, 1.75, 2.0]
    
    # Tiempo de simulación
    T = np.linspace(0.01, 10, 400)
    
    # Función historia φ(τ) = 0
    def phi_cero(tau):
        return 0.0
    
    # Configuración de gráficas
    fig, axes = plt.subplots(len(deltas), len(alphas), figsize=(20, 15))
    fig.suptitle('Exploración Sistemática: Respuesta al Impulso δ(t)\n' +
                'Parámetros: W=1.0, K=0.2, φ(τ)=0', fontsize=16, y=0.95)
    
    # Realizar cálculos para cada combinación
    resultados = np.zeros((len(deltas), len(alphas), len(T)))
    
    for i, delta_val in enumerate(deltas):
        for j, alpha_val in enumerate(alphas):
            print(f"Calculando: δ={delta_val}, α={alpha_val}")
            
            U_vals = []
            for t in T:
                try:
                    val = U_delta(t, alpha_val, delta_val, K, W, a, X, F, phi_cero, N=4)
                    U_vals.append(val)
                except Exception as e:
                    U_vals.append(0.0)
            
            resultados[i, j, :] = U_vals
            
            # Graficar
            ax = axes[i, j]
            ax.plot(T, U_vals, 'b-', linewidth=1.5)
            ax.set_xlim(0, 10)
            ax.set_ylim(-2, 2)
            ax.grid(True, alpha=0.3)
            
            # Etiquetas solo en los bordes
            if i == len(deltas) - 1:
                ax.set_xlabel('Tiempo t')
            if j == 0:
                ax.set_ylabel(f'δ={delta_val}\nU(t)')
            if i == 0:
                ax.set_title(f'α={alpha_val}')
    
    plt.tight_layout()
    plt.show()
    
    return T, deltas, alphas, resultados

# ---------------------------------------------------------------------
# 8. ANÁLISIS COMPARATIVO por parámetro
# ---------------------------------------------------------------------
def analisis_comparativo(T, deltas, alphas, resultados):
    """
    Análisis comparativo de los resultados
    """
    
    # 8.1 Efecto del delta temporal (para α fijo)
    plt.figure(figsize=(15, 10))
    
    # Para α = 1.5 (caso intermedio)
    alpha_fijo = 1.5
    j_alpha = alphas.index(alpha_fijo)
    
    plt.subplot(2, 2, 1)
    for i, delta_val in enumerate(deltas):
        plt.plot(T, resultados[i, j_alpha, :], 
                label=f'δ={delta_val}', linewidth=2)
    plt.xlabel('Tiempo t')
    plt.ylabel('U(t)')
    plt.title(f'Efecto de δ (α={alpha_fijo})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8.2 Efecto de alpha (para δ fijo)
    delta_fijo = 0.1
    i_delta = deltas.index(delta_fijo)
    
    plt.subplot(2, 2, 2)
    for j, alpha_val in enumerate(alphas):
        plt.plot(T, resultados[i_delta, j, :], 
                label=f'α={alpha_val}', linewidth=2)
    plt.xlabel('Tiempo t')
    plt.ylabel('U(t)')
    plt.title(f'Efecto de α (δ={delta_fijo})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8.3 Comportamiento asintótico
    plt.subplot(2, 2, 3)
    # Calcular amplitud máxima en la cola (último 20% de datos)
    cola_inicio = int(0.8 * len(T))
    amplitudes = np.zeros((len(deltas), len(alphas)))
    
    for i in range(len(deltas)):
        for j in range(len(alphas)):
            cola = np.abs(resultados[i, j, cola_inicio:])
            amplitudes[i, j] = np.max(cola) if len(cola) > 0 else 0
    
    # Graficar amplitud vs alpha para diferentes deltas
    for i, delta_val in enumerate(deltas):
        plt.plot(alphas, amplitudes[i, :], 'o-', 
                label=f'δ={delta_val}', linewidth=2, markersize=6)
    
    plt.xlabel('Orden Fraccionario α')
    plt.ylabel('Amplitud en cola')
    plt.title('Amplitud Asintótica vs α')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8.4 Tiempo de decaimiento (donde amplitud < 0.1)
    plt.subplot(2, 2, 4)
    tiempos_decaimiento = np.zeros((len(deltas), len(alphas)))
    
    for i in range(len(deltas)):
        for j in range(len(alphas)):
            señal = np.abs(resultados[i, j, :])
            # Encontrar primer tiempo donde señal < 0.1
            mask = señal < 0.1
            if np.any(mask):
                idx = np.where(mask)[0]
                if len(idx) > 0:
                    tiempos_decaimiento[i, j] = T[idx[0]]
                else:
                    tiempos_decaimiento[i, j] = T[-1]
            else:
                tiempos_decaimiento[i, j] = T[-1]
    
    for i, delta_val in enumerate(deltas):
        plt.plot(alphas, tiempos_decaimiento[i, :], 's-', 
                label=f'δ={delta_val}', linewidth=2, markersize=6)
    
    plt.xlabel('Orden Fraccionario α')
    plt.ylabel('Tiempo de decaimiento')
    plt.title('Tiempo hasta |U(t)| < 0.1')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return amplitudes, tiempos_decaimiento

# ---------------------------------------------------------------------
# 9. CASOS ESPECIALES DESTACADOS
# ---------------------------------------------------------------------
def casos_especiales(T, deltas, alphas, resultados):
    """
    Análisis de casos especiales interesantes
    """
    
    # Configurar subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Casos Especiales Destacados', fontsize=16)
    
    # Caso 1: Comportamiento oscilatorio (α=2, δ pequeño)
    ax = axes[0, 0]
    i_delta = deltas.index(0.005)  # δ más pequeño
    j_alpha = alphas.index(2.0)    # α=2 (oscilador armónico)
    ax.plot(T, resultados[i_delta, j_alpha, :], 'b-', linewidth=2)
    ax.set_title('Caso casi-armónico\n(α=2.0, δ=0.005)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.grid(True, alpha=0.3)
    
    # Caso 2: Comportamiento fuertemente amortiguado (α=1.0)
    ax = axes[0, 1]
    i_delta = deltas.index(0.1)
    j_alpha = alphas.index(1.0)
    ax.plot(T, resultados[i_delta, j_alpha, :], 'r-', linewidth=2)
    ax.set_title('Caso fuertemente amortiguado\n(α=1.0, δ=0.1)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.grid(True, alpha=0.3)
    
    # Caso 3: Comportamiento intermedio (α=1.5)
    ax = axes[0, 2]
    i_delta = deltas.index(0.2)
    j_alpha = alphas.index(1.5)
    ax.plot(T, resultados[i_delta, j_alpha, :], 'g-', linewidth=2)
    ax.set_title('Caso intermedio\n(α=1.5, δ=0.2)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.grid(True, alpha=0.3)
    
    # Caso 4: Efecto de δ grande (α=1.75)
    ax = axes[1, 0]
    j_alpha = alphas.index(1.75)
    for i, delta_val in enumerate([0.005, 0.5, 1.0]):
        ax.plot(T, resultados[i, j_alpha, :], 
               label=f'δ={delta_val}', linewidth=2)
    ax.set_title('Efecto de δ grande\n(α=1.75)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Caso 5: Transición α=1.0 → α=2.0 (δ fijo)
    ax = axes[1, 1]
    i_delta = deltas.index(0.1)
    for j, alpha_val in enumerate([1.0, 1.5, 2.0]):
        ax.plot(T, resultados[i_delta, j, :], 
               label=f'α={alpha_val}', linewidth=2)
    ax.set_title('Transición fraccionaria\n(δ=0.1)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Caso 6: Respuesta inicial al impulso
    ax = axes[1, 2]
    i_delta = deltas.index(0.005)
    T_inicial = T[T <= 2]  # Primeros 2 segundos
    for j, alpha_val in enumerate([1.0, 1.5, 2.0]):
        idx = alphas.index(alpha_val)
        señal = resultados[i_delta, idx, :len(T_inicial)]
        ax.plot(T_inicial, señal, 
               label=f'α={alpha_val}', linewidth=2)
    ax.set_title('Respuesta inicial al impulso\n(δ=0.005)')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 10. EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("INICIANDO EXPLORACIÓN SISTEMÁTICA")
    print("="*50)
    print("Parámetros:")
    print("  f(t) = δ(t) (función impulso)")
    print("  φ(τ) = 0 (historia cero)")
    print("  W = 1.0, K = 0.2")
    print("  α = [1.0, 1.25, 1.5, 1.75, 2.0]")
    print("  δ = [0.005, 0.1, 0.2, 0.5, 1.0]")
    print("="*50)
    
    # Ejecutar exploración
    T, deltas, alphas, resultados = exploracion_sistematica()
    
    # Análisis comparativo
    amplitudes, tiempos_decaimiento = analisis_comparativo(T, deltas, alphas, resultados)
    
    # Casos especiales
    casos_especiales(T, deltas, alphas, resultados)
    
    print("\nEXPLORACIÓN COMPLETADA")
    print("="*50)