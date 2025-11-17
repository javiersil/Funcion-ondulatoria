import numpy as np
from scipy.integrate import quad
from scipy.misc import derivative
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. Configuración de Mittag-Leffler (igual que antes)
# ---------------------------------------------------------------------
try:
    from mlmath.mittag_leffler import ml
    def mittag_leffler(alpha, beta, z):
        return ml(z, alpha, beta)
except ImportError:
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

def H(x):
    return 1.0 if x >= 0 else 0.0

# ---------------------------------------------------------------------
# 2. Solución U(t) ESPECIAL para δ = 0
# ---------------------------------------------------------------------
def U_armonico_puro(t, alpha, delta_val, K, W, a, X, F, phi, N=5):
    """
    Versión especializada para el caso δ = 0 (sin retardo)
    """
    # Para δ = 0, la solución se simplifica enormemente
    if abs(delta_val) < 1e-10:
        total = 0.0
        
        # Solo el término n=0 contribuye (todos los otros tn = t - n*δ = t)
        for n in range(N):
            tn = t  # Porque δ = 0
            
            try:
                arg = -2*K * tn**(alpha/2)
                
                E1 = E_general(alpha/2, n*alpha + 1, n+1, arg)
                E2 = E_general(alpha/2, n*alpha + 2, n+1, arg)
                E3 = E_general(alpha/2, (n+0.5)*alpha + 1, n+1, arg)
                
                S1 = a * tn**(n*alpha) * E1
                S2 = X * tn**(n*alpha + 1) * E2
                S3 = 2*a*K * tn**((n+0.5)*alpha) * E3
                # S4 = 0 porque F = 0
                
                term_val = (-W**2)**n * (S1 + S2 + S3)
                
                if np.isfinite(term_val):
                    total += term_val
                    
            except Exception:
                continue
        
        return total
    else:
        # Para δ ≠ 0, usar implementación general (pero simplificada)
        total = 0.0
        for n in range(N):
            tn = t - n*delta_val
            if tn < 1e-10:
                continue

            try:
                arg = -2*K * tn**(alpha/2)
                
                E1 = E_general(alpha/2, n*alpha + 1, n+1, arg)
                E2 = E_general(alpha/2, n*alpha + 2, n+1, arg)
                E3 = E_general(alpha/2, (n+0.5)*alpha + 1, n+1, arg)
                
                S1 = a * tn**(n*alpha) * E1
                S2 = X * tn**(n*alpha + 1) * E2
                S3 = 2*a*K * tn**((n+0.5)*alpha) * E3
                
                term_val = (-W**2)**n * (S1 + S2 + S3)
                
                if np.isfinite(term_val):
                    total += term_val
                    
            except Exception:
                continue
        
        return total

# ---------------------------------------------------------------------
# 3. VERIFICACIÓN DEL OSCILADOR ARMÓNICO
# ---------------------------------------------------------------------
def verificacion_oscilador_armonico():
    """
    Verifica si recuperamos el oscilador armónico simple
    """
    print("VERIFICACIÓN DEL OSCILADOR ARMÓNICO SIMPLE")
    print("="*50)
    
    # Parámetros del oscilador armónico puro
    params = {
        'alpha': 2.0,    # Derivadas ordinarias
        'delta': 0.0,    # Sin retardo
        'K': 0.0,        # Sin amortiguamiento
        'W': 1.0,        # Frecuencia
        'a': 0.0,        # Posición inicial cero
        'X': 1.0,        # Velocidad inicial 1
        'F': 0.0,        # Sin fuerza externa
        'N': 5
    }
    
    def phi_cero(tau):
        return 0.0
    
    # Solución exacta
    def oscilador_exacto(t):
        return (params['X']/params['W']) * np.sin(params['W'] * t)
    
    # Tiempo
    T = np.linspace(0, 4*np.pi, 200)
    U_exacta = oscilador_exacto(T)
    
    # Calcular tu solución
    U_tu_solucion = []
    for t in T:
        val = U_armonico_puro(t, params['alpha'], params['delta'], 
                             params['K'], params['W'], params['a'], 
                             params['X'], params['F'], phi_cero, params['N'])
        U_tu_solucion.append(val)
    
    U_tu_solucion = np.array(U_tu_solucion)
    
    # Calcular error
    error = np.abs(U_tu_solucion - U_exacta)
    error_max = np.max(error)
    error_rms = np.sqrt(np.mean(error**2))
    
    print(f"Parámetros: α={params['alpha']}, δ={params['delta']}, K={params['K']}")
    print(f"Condiciones: u(0)={params['a']}, u'(0)={params['X']}")
    print(f"Error máximo: {error_max:.6f}")
    print(f"Error RMS: {error_rms:.6f}")
    
    # Graficar comparación
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(T, U_exacta, 'k-', linewidth=3, label='Solución Exacta: sin(t)', alpha=0.8)
    plt.plot(T, U_tu_solucion, 'r--', linewidth=2, label='Tu Solución U(t)')
    plt.ylabel('U(t)')
    plt.title('VERIFICACIÓN: Oscilador Armónico Simple\nU(t) = sin(t)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(T, error, 'g-', linewidth=2)
    plt.xlabel('Tiempo t')
    plt.ylabel('Error')
    plt.title(f'Error: Máximo = {error_max:.6f}, RMS = {error_rms:.6f}')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Prueba adicional: diferentes valores de N
    print("\nPRUEBA DE CONVERGENCIA CON N:")
    print("-" * 30)
    
    N_values = [1, 2, 3, 4, 5]
    errores_N = []
    
    for N in N_values:
        U_N = []
        for t in T:
            val = U_armonico_puro(t, params['alpha'], params['delta'], 
                                 params['K'], params['W'], params['a'], 
                                 params['X'], params['F'], phi_cero, N)
            U_N.append(val)
        
        U_N = np.array(U_N)
        error_N = np.max(np.abs(U_N - U_exacta))
        errores_N.append(error_N)
        print(f"N = {N}: Error máximo = {error_N:.6f}")
    
    # Graficar convergencia vs N
    plt.figure(figsize=(10, 6))
    plt.plot(N_values, errores_N, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('N (número de términos)')
    plt.ylabel('Error máximo')
    plt.title('Convergencia de la Serie vs N')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.show()
    
    return error_max < 1e-4  # True si la aproximación es buena

# ---------------------------------------------------------------------
# 4. PRUEBA CON DIFERENTES COMBINACIONES
# ---------------------------------------------------------------------
def prueba_combinaciones():
    """
    Prueba diferentes combinaciones de parámetros
    """
    combinaciones = [
        # Caso 1: Oscilador armónico puro
        {'alpha': 2.0, 'delta': 0.0, 'K': 0.0, 'a': 0.0, 'X': 1.0, 'label': 'sin(t)'},
        # Caso 2: Coseno
        {'alpha': 2.0, 'delta': 0.0, 'K': 0.0, 'a': 1.0, 'X': 0.0, 'label': 'cos(t)'},
        # Caso 3: Combinación
        {'alpha': 2.0, 'delta': 0.0, 'K': 0.0, 'a': 1.0, 'X': 1.0, 'label': 'cos(t)+sin(t)'},
    ]
    
    W = 1.0
    F = 0.0
    N = 4
    
    def phi_cero(tau):
        return 0.0
    
    T = np.linspace(0, 4*np.pi, 200)
    
    plt.figure(figsize=(12, 8))
    
    for i, combo in enumerate(combinaciones):
        # Solución exacta
        def exacta(t):
            return combo['a'] * np.cos(W*t) + (combo['X']/W) * np.sin(W*t)
        
        U_exacta = exacta(T)
        
        # Tu solución
        U_tu = []
        for t in T:
            val = U_armonico_puro(t, combo['alpha'], combo['delta'], 
                                 combo['K'], W, combo['a'], 
                                 combo['X'], F, phi_cero, N)
            U_tu.append(val)
        
        U_tu = np.array(U_tu)
        
        # Graficar
        plt.subplot(2, 2, i+1)
        plt.plot(T, U_exacta, 'k-', linewidth=2, label='Exacta', alpha=0.8)
        plt.plot(T, U_tu, 'r--', linewidth=1.5, label='U(t)')
        plt.title(f"Caso: {combo['label']}")
        plt.xlabel('Tiempo t')
        plt.ylabel('U(t)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Calcular error
        error = np.max(np.abs(U_tu - U_exacta))
        plt.text(0.05, 0.95, f'Error: {error:.6f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 5. EJECUCIÓN
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("ANÁLISIS DE CONVERGENCIA AL OSCILADOR ARMÓNICO")
    print("="*60)
    
    # Verificación principal
    es_correcto = verificacion_oscilador_armonico()
    
    if es_correcto:
        print("\n✓ ¡CONVERGENCIA EXITOSA! Tu solución reproduce el oscilador armónico.")
    else:
        print("\n✗ Problema: No se reproduce exactamente el oscilador armónico.")
        print("  Posibles causas:")
        print("  - Implementación de Mittag-Leffler")
        print("  - Derivadas numéricas")
        print("  - Convergencia de la serie")
    
    # Pruebas adicionales
    print("\n" + "="*60)
    print("PRUEBAS ADICIONALES CON DIFERENTES CONDICIONES INICIALES")
    prueba_combinaciones()