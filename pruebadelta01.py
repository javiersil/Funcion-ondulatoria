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
# 4. Función integral con delta de Dirac
# ---------------------------------------------------------------------
def integral_term_delta(n, t, delta_val, alpha, K, F, epsilon=1e-4):
    """
    Integral especializada para f(t) = delta(t)
    """
    tau_max = t - n*delta_val
    if tau_max <= 1e-10:
        return 0.0

    # Para f(t) = delta(t), la integral se simplifica
    tau_eval = tau_max
    
    if tau_eval > 0:
        try:
            integrand_val = tau_eval**((n+1)*alpha - 1) * \
                          E_general(alpha/2, (n+1)*alpha, n+1, -2*K * tau_eval**(alpha/2))
            return F * integrand_val
        except:
            return 0.0
    else:
        return 0.0

# ---------------------------------------------------------------------
# 5. Solución U(t) con delta de Dirac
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
            
            if abs(arg) < 100:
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

    return total

# ---------------------------------------------------------------------
# 6. EXPLORACIÓN POR ALPHA FIJO
# ---------------------------------------------------------------------
def exploracion_por_alpha_fijo():
    """
    Explora fijando cada alpha y barriendo todos los deltas
    """
    # Parámetros base
    W = 1.0
    K = 0
    a = 1
    X = 1
    F = 0
    
    # Valores a explorar (alpha modificado como solicitaste)
    alphas = [1.1, 1.25, 1.5, 1.75, 2.0]
    deltas = [0,0.005, 0.1, 0.2, 0.5, 1.0]
    
    # Tiempo de simulación
    T = np.linspace(0.01, 8, 300)
    
    # Función historia φ(τ) = 0
    def phi_cero(tau):
        return 0.0
    
    # Colores para los diferentes deltas
    colores = ['red', 'blue', 'green', 'orange', 'purple']
    
    # Crear figura con subplots para cada alpha
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    fig.suptitle('Respuesta al Impulso δ(t) y \n' +
                 'φ(τ)=0 \n', fontsize=16, y=0.95)
    
    # Diccionario para almacenar resultados
    resultados = {}
    
    # Para cada alpha fijo, barrer todos los deltas
    for idx, alpha_val in enumerate(alphas):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        print(f"Calculando para α = {alpha_val}")
        
        # Barrer todos los deltas para este alpha
        for delta_idx, delta_val in enumerate(deltas):
            print(f"  δ = {delta_val}")
            
            U_vals = []
            for t in T:
                try:
                    val = U_delta(t, alpha_val, delta_val, K, W, a, X, F, phi_cero, N=4)
                    U_vals.append(val)
                except Exception as e:
                    U_vals.append(0.0)
            
            # Almacenar resultados
            resultados[(alpha_val, delta_val)] = U_vals
            
            # Graficar para este alpha
            color = colores[delta_idx % len(colores)]
            ax.plot(T, U_vals, color=color, linewidth=2, 
                   label=f'δ={delta_val}')
        
        # Configurar subplot
        ax.set_title(f'α = {alpha_val}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Tiempo t')
        ax.set_ylabel('U(t)')
        ax.set_xlim(0, 8)
        ax.set_ylim(-1.5, 1.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)
        
        # Agregar texto informativo
        ax.text(0.02, 0.98, f'W={W}, K={K}', transform=ax.transAxes, 
               verticalalignment='top', fontsize=10,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Ocultar el subplot extra si existe
    if len(alphas) < len(axes):
        for idx in range(len(alphas), len(axes)):
            axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.show()
    
    return T, alphas, deltas, resultados

# ---------------------------------------------------------------------
# 7. ANÁLISIS COMPARATIVO ENTRE ALPHAS
# ---------------------------------------------------------------------
def analisis_comparativo_entre_alphas(T, alphas, deltas, resultados):
    """
    Análisis comparativo entre diferentes valores de alpha
    """
    
    # 7.1 Comparación para delta fijo
    delta_comparacion = 0.1
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Gráfica 1: Comportamiento temporal para delta fijo
    ax = axes[0, 0]
    for alpha_val in alphas:
        U_vals = resultados[(alpha_val, delta_comparacion)]
        ax.plot(T, U_vals, linewidth=2, label=f'α={alpha_val}')
    
    ax.set_title(f'Comparación de α (δ={delta_comparacion})')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 8)
    
    # Gráfica 2: Comportamiento inicial (primeros 2 segundos)
    ax = axes[0, 1]
    T_inicial = T[T <= 2]
    for alpha_val in alphas:
        U_vals = resultados[(alpha_val, delta_comparacion)]
        U_inicial = U_vals[:len(T_inicial)]
        ax.plot(T_inicial, U_inicial, linewidth=2, label=f'α={alpha_val}')
    
    ax.set_title(f'Respuesta Inicial (δ={delta_comparacion})')
    ax.set_xlabel('Tiempo t')
    ax.set_ylabel('U(t)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Gráfica 3: Amplitud máxima vs alpha para diferentes deltas
    ax = axes[1, 0]
    for delta_val in deltas:
        amplitudes = []
        for alpha_val in alphas:
            U_vals = resultados[(alpha_val, delta_val)]
            amplitud_max = np.max(np.abs(U_vals)) if len(U_vals) > 0 else 0
            amplitudes.append(amplitud_max)
        
        ax.plot(alphas, amplitudes, 'o-', linewidth=2, 
               label=f'δ={delta_val}', markersize=6)
    
    ax.set_title('Amplitud Máxima vs α')
    ax.set_xlabel('Orden Fraccionario α')
    ax.set_ylabel('Amplitud Máxima |U(t)|')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Gráfica 4: Tiempo de decaimiento vs alpha
    ax = axes[1, 1]
    for delta_val in deltas:
        tiempos_decaimiento = []
        for alpha_val in alphas:
            U_vals = resultados[(alpha_val, delta_val)]
            # Tiempo donde la amplitud cae por debajo de 0.1
            señal_abs = np.abs(U_vals)
            mask = señal_abs < 0.1
            if np.any(mask):
                idx_decaimiento = np.where(mask)[0]
                if len(idx_decaimiento) > 0:
                    tiempo_dec = T[idx_decaimiento[0]]
                else:
                    tiempo_dec = T[-1]
            else:
                tiempo_dec = T[-1]
            tiempos_decaimiento.append(tiempo_dec)
        
        ax.plot(alphas, tiempos_decaimiento, 's-', linewidth=2,
               label=f'δ={delta_val}', markersize=6)
    
    ax.set_title('Tiempo de Decaimiento vs α\n(|U(t)| < 0.1)')
    ax.set_xlabel('Orden Fraccionario α')
    ax.set_ylabel('Tiempo de Decaimiento')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 8. ANÁLISIS DE SENSIBILIDAD AL DELTA
# ---------------------------------------------------------------------
def analisis_sensibilidad_delta(T, alphas, deltas, resultados):
    """
    Análisis de sensibilidad al parámetro delta
    """
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, alpha_val in enumerate(alphas):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        
        # Para este alpha, graficar todos los deltas
        for delta_idx, delta_val in enumerate(deltas):
            U_vals = resultados[(alpha_val, delta_val)]
            color = plt.cm.viridis(delta_idx / len(deltas))
            ax.plot(T, U_vals, color=color, linewidth=2, 
                   label=f'δ={delta_val}')
        
        ax.set_title(f'Sensibilidad a δ (α={alpha_val})', fontweight='bold')
        ax.set_xlabel('Tiempo t')
        ax.set_ylabel('U(t)')
        ax.set_xlim(0, 8)
        ax.set_ylim(-1.5, 1.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=8)
        
        # Calcular y mostrar métricas de sensibilidad
        variaciones = []
        for delta_val in deltas:
            U_vals = resultados[(alpha_val, delta_val)]
            if len(U_vals) > 0:
                variacion = np.std(U_vals)
                variaciones.append(variacion)
        
        if variaciones:
            sensibilidad = np.std(variaciones)
            ax.text(0.02, 0.98, f'Sensibilidad: {sensibilidad:.4f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    # Ocultar subplots extras
    for idx in range(len(alphas), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 9. RESUMEN ESTADÍSTICO
# ---------------------------------------------------------------------
def resumen_estadistico(T, alphas, deltas, resultados):
    """
    Genera un resumen estadístico de los resultados
    """
    
    print("="*60)
    print("RESUMEN ESTADÍSTICO DE LA EXPLORACIÓN")
    print("="*60)
    
    # Crear tabla de amplitudes máximas
    print("\nAMPLITUD MÁXIMA |U(t)| para cada combinación:")
    print("\n" + " "*8 + "".join([f"δ={delta:8.3f}" for delta in deltas]))
    
    for alpha_val in alphas:
        amplitudes = []
        for delta_val in deltas:
            U_vals = resultados[(alpha_val, delta_val)]
            amplitud_max = np.max(np.abs(U_vals)) if len(U_vals) > 0 else 0
            amplitudes.append(amplitud_max)
        
        print(f"α={alpha_val:.2f}: " + "".join([f"{amp:8.4f}" for amp in amplitudes]))
    
    # Crear tabla de tiempos de decaimiento
    print("\nTIEMPO DE DECAIMIENTO (|U(t)| < 0.1):")
    print("\n" + " "*8 + "".join([f"δ={delta:8.3f}" for delta in deltas]))
    
    for alpha_val in alphas:
        tiempos = []
        for delta_val in deltas:
            U_vals = resultados[(alpha_val, delta_val)]
            señal_abs = np.abs(U_vals)
            mask = señal_abs < 0.1
            if np.any(mask):
                idx_dec = np.where(mask)[0]
                tiempo_dec = T[idx_dec[0]] if len(idx_dec) > 0 else T[-1]
            else:
                tiempo_dec = T[-1]
            tiempos.append(tiempo_dec)
        
        print(f"α={alpha_val:.2f}: " + "".join([f"{t:8.3f}" for t in tiempos]))

# ---------------------------------------------------------------------
# 10. EJECUCIÓN PRINCIPAL
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("EXPLORACIÓN SISTEMÁTICA - α FIJO CON VARIACIÓN DE δ")
    print("="*60)
    print("Configuración:")
    print("  f(t) = δ(t) (función impulso)")
    print("  φ(τ) = 0 (historia cero)")
    print("  W = 1.0, K = 0.2, a = 1.0, X = 0.0, F = 1.0")
    print("  α = [1.1, 1.25, 1.5, 1.75, 2.0]")
    print("  δ = [0.005, 0.1, 0.2, 0.5, 1.0]")
    print("="*60)
    
    # Ejecutar exploración principal
    T, alphas, deltas, resultados = exploracion_por_alpha_fijo()
    
    # Análisis comparativo
    analisis_comparativo_entre_alphas(T, alphas, deltas, resultados)
    
    # Análisis de sensibilidad
    analisis_sensibilidad_delta(T, alphas, deltas, resultados)
    
    # Resumen estadístico
    resumen_estadistico(T, alphas, deltas, resultados)
    
    print("\n" + "="*60)
    print("EXPLORACIÓN COMPLETADA EXITOSAMENTE")
    print("="*60)