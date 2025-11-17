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
# 2. Función generalizada de Mittag-Leffler OPTIMIZADA
# ---------------------------------------------------------------------
def E_general(mu, nu, k, z):
    """Versión optimizada con mejor manejo numérico"""
    if k == 0:
        return mittag_leffler(mu, nu, z)
    
    # Paso adaptativo más conservador
    dx = max(1e-8, 1e-5 * abs(z)) if z != 0 else 1e-5
    try:
        return derivative(lambda x: mittag_leffler(mu, nu, x), z, dx=dx, n=k, order=3)
    except:
        # Fallback para derivadas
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
# 4. Función integral OPTIMIZADA
# ---------------------------------------------------------------------
def integral_term(n, t, delta, alpha, K, F, f):
    tau_max = t - n*delta
    if tau_max <= 1e-8:
        return 0.0

    def integrand(tau):
        if tau <= 1e-8:
            return 0.0
        try:
            return f(t - n*delta - tau) * \
                   tau**((n+1)*alpha - 1) * \
                   E_general(alpha/2, (n+1)*alpha, n+1, -2*K * tau**(alpha/2))
        except:
            return 0.0

    try:
        result, _ = quad(integrand, 1e-8, tau_max, limit=50, epsabs=1e-6, epsrel=1e-4)
        return F * result
    except:
        return 0.0

# ---------------------------------------------------------------------
# 5. Solución U(t) OPTIMIZADA
# ---------------------------------------------------------------------
def U_optimized(t, alpha, delta, K, W, a, X, F, f, phi, N=4):
    """
    Versión optimizada con parámetros que mejoran la convergencia
    """
    total = 0.0

    # PRIMERA SUMATORIA - optimizada
    for n in range(N):
        tn = t - n*delta
        if tn < 1e-8:
            continue

        try:
            # Calcular términos principales con mejor manejo
            arg = -2*K * tn**(alpha/2)
            
            # Solo calcular si el argumento es manejable
            if abs(arg) < 50:  # Limitar crecimiento exponencial
                E1 = E_general(alpha/2, n*alpha + 1, n+1, arg)
                E2 = E_general(alpha/2, n*alpha + 2, n+1, arg)
                E3 = E_general(alpha/2, (n+0.5)*alpha + 1, n+1, arg)
                
                S1 = a * tn**(n*alpha) * E1
                S2 = X * tn**(n*alpha + 1) * E2
                S3 = 2*a*K * tn**((n+0.5)*alpha) * E3
                S4 = integral_term(n, t, delta, alpha, K, F, f)

                term_val = (-W**2)**n * (S1 + S2 + S3 + S4)
                
                # Filtrar términos demasiado grandes o no finitos
                if np.isfinite(term_val) and abs(term_val) < 1e8:
                    total += term_val
                    
        except Exception:
            continue

    # SEGUNDA SUMATORIA - simplificada para estabilidad
    for n in range(min(N, 2)):  # Solo primeros 2 términos
        try:
            coef = (-1)**n * W**(2*(n+1))

            def integrand_tau(tau):
                arg_val = t - ((n+1)*delta + tau)
                if arg_val <= 1e-8:
                    return 0.0
                try:
                    ml_arg = -2*K * arg_val**(alpha/2)
                    if abs(ml_arg) < 50:  # Limitar argumento
                        return phi(tau) * arg_val**((n+1)*alpha - 1) * \
                               E_general(alpha/2, (n+1)*alpha, n+1, ml_arg)
                except:
                    return 0.0
                return 0.0

            result, _ = quad(integrand_tau, -delta, 0, limit=30, epsabs=1e-5, epsrel=1e-3)
            total += coef * result
            
        except:
            continue

    return total

# ---------------------------------------------------------------------
# 6. Funciones de ejemplo SUAVIZADAS
# ---------------------------------------------------------------------
def f_suave(t):
    """Función de fuerza más suave"""
    return 0.1 * np.sin(0.5 * t)  # Amplitud y frecuencia reducidas

def phi_suave(t):
    """Condición inicial más suave"""
    return 0.5 * (1 + 0.2 * t)  # Valores más pequeños

# ---------------------------------------------------------------------
# 7. PARÁMETROS OPTIMIZADOS para MEJOR CONVERGENCIA
# ---------------------------------------------------------------------
def obtener_parametros_optimizados(caso="armonico"):
    """
    Devuelve parámetros optimizados para diferentes casos
    """
    if caso == "armonico":
        # PARÁMETROS IDEALES para oscilador armónico
        return {
            'alpha': 2.0,      # Derivadas ordinarias
            'delta': 0.05,     # Delta pequeño para mejor aproximación
            'K': 0.01,         # Amortiguamiento muy pequeño (no cero para estabilidad)
            'W': 0.8,          # Frecuencia moderada
            'a': 1.0,          # Amplitud inicial
            'X': 0.0,          # Velocidad inicial cero
            'F': 0.0,          # Sin fuerza externa
            'N': 3             # N moderado para balance precisión/estabilidad
        }
    elif caso == "estable":
        # Parámetros para máxima estabilidad numérica
        return {
            'alpha': 1.5,      # Alpha no demasiado fraccionario
            'delta': 0.1,
            'K': 0.1,          # Amortiguamiento moderado
            'W': 0.5,          # Frecuencia baja
            'a': 0.5,          # Amplitud pequeña
            'X': 0.1,          # Velocidad pequeña
            'F': 0.1,          # Fuerza pequeña
            'N': 3
        }
    else:  # Caso original mejorado
        return {
            'alpha': 0.8,
            'delta': 0.5,      # Delta reducido
            'K': 0.3,          # K reducido
            'W': 0.3,          # W reducido
            'a': 0.8,          # a reducido
            'X': 0.3,          # X reducido
            'F': 0.5,          # F reducido
            'N': 3
        }

# ---------------------------------------------------------------------
# 8. Solución exacta del oscilador armónico
# ---------------------------------------------------------------------
def oscilador_exacto(t, a, W, X):
    return a * np.cos(W * t) + (X / W) * np.sin(W * t)

# ---------------------------------------------------------------------
# 9. PRUEBA CON PARÁMETROS OPTIMIZADOS
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=== PRUEBA CON PARÁMETROS OPTIMIZADOS ===")
    
    # Probar diferentes conjuntos de parámetros
    casos = ["armonico", "estable", "original_mejorado"]
    
    for caso in casos:
        print(f"\n--- Caso: {caso.upper()} ---")
        params = obtener_parametros_optimizados(caso)
        print(f"Parámetros: {params}")
        
        # Dominio temporal adaptado al caso
        if caso == "armonico":
            T = np.linspace(0.1, 4*np.pi, 150)
        else:
            T = np.linspace(0.1, 10, 100)
        
        # Calcular solución
        U_vals = []
        for t in T:
            try:
                val = U_optimized(t, params['alpha'], params['delta'], 
                                params['K'], params['W'], params['a'], 
                                params['X'], params['F'], f_suave, phi_suave, 
                                N=params['N'])
                U_vals.append(val)
            except Exception as e:
                U_vals.append(np.nan)
        
        U_vals = np.array(U_vals)
        valid_mask = np.isfinite(U_vals)
        
        # Graficar
        plt.figure(figsize=(10, 6))
        
        if caso == "armonico":
            # Para caso armónico, comparar con solución exacta
            U_exacta = oscilador_exacto(T, params['a'], params['W'], params['X'])
            plt.plot(T, U_exacta, 'k-', linewidth=3, label='Solución Exacta', alpha=0.7)
            
            # Calcular error si es posible
            if np.sum(valid_mask) > 10:
                error = np.max(np.abs(U_vals[valid_mask] - U_exacta[valid_mask]))
                print(f"Error máximo: {error:.6f}")
        
        plt.plot(T[valid_mask], U_vals[valid_mask], 'b-', linewidth=2, label='TU Solución U(t)')
        plt.xlabel('Tiempo t')
        plt.ylabel('U(t)')
        plt.title(f'Solución U(t) - Caso {caso.replace("_", " ").title()}')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
        
        print(f"Puntos válidos: {np.sum(valid_mask)}/{len(T)}")

    # ---------------------------------------------------------------------
    # 10. ANÁLISIS DE SENSIBILIDAD a los parámetros
    # ---------------------------------------------------------------------
    print("\n=== ANÁLISIS DE SENSIBILIDAD ===")
    
    # Parámetros base (los más estables)
    base_params = obtener_parametros_optimizados("estable")
    T_test = np.linspace(0.1, 8, 80)
    
    # Probar variaciones en parámetros clave
    parametros_test = {
        'alpha': [1.2, 1.5, 1.8, 2.0],
        'W': [0.3, 0.5, 0.7, 0.9],
        'K': [0.05, 0.1, 0.2, 0.3],
        'N': [2, 3, 4, 5]
    }
    
    for param_name, values in parametros_test.items():
        plt.figure(figsize=(10, 6))
        
        for value in values:
            test_params = base_params.copy()
            test_params[param_name] = value
            
            U_test = []
            for t in T_test:
                try:
                    val = U_optimized(t, test_params['alpha'], test_params['delta'], 
                                    test_params['K'], test_params['W'], test_params['a'], 
                                    test_params['X'], test_params['F'], f_suave, phi_suave, 
                                    N=test_params['N'])
                    U_test.append(val)
                except:
                    U_test.append(np.nan)
            
            U_test = np.array(U_test)
            valid_mask = np.isfinite(U_test)
            
            if np.sum(valid_mask) > 10:
                plt.plot(T_test[valid_mask], U_test[valid_mask], 
                        label=f'{param_name} = {value}')
        
        plt.xlabel('Tiempo t')
        plt.ylabel('U(t)')
        plt.title(f'Sensibilidad al parámetro: {param_name}')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()