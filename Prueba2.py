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
    # Fallback a implementación manual
    from scipy.special import gamma
    def mittag_leffler(alpha, beta, z, terms=200):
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
# 2. Función generalizada de Mittag-Leffler E_{mu,nu}^{(k)}(z)
# ---------------------------------------------------------------------
def E_general(mu, nu, k, z):
    """
    Aproxima E_{mu,nu}^{(k)}(z) derivando numéricamente respecto a z.
    Para k=0 devuelve la función estándar de Mittag-Leffler.
    """
    if k == 0:
        return mittag_leffler(mu, nu, z)
    return derivative(lambda x: mittag_leffler(mu, nu, x), z, dx=1e-6, n=k)

# ---------------------------------------------------------------------
# 3. Heaviside
# ---------------------------------------------------------------------
def H(x):
    return 1.0 if x >= 0 else 0.0

# ---------------------------------------------------------------------
# 4. Función integral del primer sumando
# ---------------------------------------------------------------------
def integral_term(n, t, delta, alpha, K, F, f):
    tau_max = t - n*delta
    if tau_max <= 0:
        return 0.0

    integrand = lambda tau: f(t - n*delta - tau) * \
        tau**((n+1)*alpha - 1) * \
        E_general(alpha/2, (n+1)*alpha, n+1, -2*K * tau**(alpha/2))

    result, _ = quad(integrand, 0, tau_max, limit=100)
    return F * result

# ---------------------------------------------------------------------
# 5. Solución completa U(t)
# ---------------------------------------------------------------------
def U(t, alpha, delta, K, W, a, X, F, f, phi, N=5):
    total = 0.0

    # Primera sumatoria
    for n in range(N):
        tn = t - n*delta
        if tn < 0:
            continue

        S1 = a * tn**(n*alpha) * \
            E_general(alpha/2, n*alpha + 1, n+1, -2*K * tn**(alpha/2))

        S2 = X * tn**(n*alpha + 1) * \
            E_general(alpha/2, n*alpha + 2, n+1, -2*K * tn**(alpha/2))

        S3 = 2*a*K * tn**((n+0.5)*alpha) * \
            E_general(alpha/2, (n+0.5)*alpha + 1, n+1, -2*K * tn**(alpha/2))

        S4 = integral_term(n, t, delta, alpha, K, F, f)

        total += (-W**2)**n * (S1 + S2 + S3 + S4) * H(tn)

    # Segunda sumatoria (con φ)
    for n in range(N):
        coef = (-1)**n * W**(2*(n+1))

        def integrand_tau(tau):
            arg = t - ((n+1)*delta + tau)
            if arg <= 0:
                return 0.0
            return phi(tau) * arg**((n+1)*alpha - 1) * \
                E_general(alpha/2, (n+1)*alpha, n+1, -2*K * arg**(alpha/2)) * H(arg)

        result, _ = quad(integrand_tau, -delta, 0, limit=100)
        total += coef * result

    return total

# ---------------------------------------------------------------------
# 6. Funciones f(t) y φ(t) de ejemplo
# ---------------------------------------------------------------------
def f(t):
    return np.sin(t)

def phi(t):
    return 1 + t

# ---------------------------------------------------------------------
# 7. PRUEBA DEL OSCILADOR ARMÓNICO
# ---------------------------------------------------------------------
def oscilador_armonico_exacto(t, a, W, X):
    """Solución exacta del oscilador armónico simple"""
    return a * np.cos(W * t) + (X / W) * np.sin(W * t)

if __name__ == "__main__":
    print("=== PRUEBA DE CONVERGENCIA AL OSCILADOR ARMÓNICO ===")
    
    # Parámetros del oscilador armónico (α=2, K=0)
    alpha = 2.0
    delta = 0.1
    K = 0.0
    W = 1.0
    a = 1.0
    X = 0.0
    F = 0.0

    T = np.linspace(0, 4*np.pi, 100)
    
    # Solución exacta
    U_exacta = oscilador_armonico_exacto(T, a, W, X)
    
    # Tu solución con diferentes valores de N
    N_values = [1, 2, 3, 4]
    colors = ['red', 'orange', 'green', 'blue']
    
    plt.figure(figsize=(12, 10))
    
    # Gráfica 1: Comparación de soluciones
    plt.subplot(2, 1, 1)
    plt.plot(T, U_exacta, 'k-', linewidth=4, label='Solución Exacta: cos(t)', alpha=0.7)
    
    for i, N in enumerate(N_values):
        U_approx = []
        for t in T:
            try:
                val = U(t, alpha, delta, K, W, a, X, F, f, phi, N=N)
                U_approx.append(val)
            except:
                U_approx.append(np.nan)
        
        U_approx = np.array(U_approx)
        valid_mask = np.isfinite(U_approx)
        
        if np.any(valid_mask):
            plt.plot(T[valid_mask], U_approx[valid_mask], '--', 
                    color=colors[i], linewidth=2, label=f'TU Solución (N={N})')
    
    plt.ylabel('U(t)')
    plt.title('Convergencia al Oscilador Armónico (α=2.0, K=0.0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfica 2: Errores
    plt.subplot(2, 1, 2)
    for i, N in enumerate(N_values):
        U_approx = []
        for t in T:
            try:
                val = U(t, alpha, delta, K, W, a, X, F, f, phi, N=N)
                U_approx.append(val)
            except:
                U_approx.append(np.nan)
        
        U_approx = np.array(U_approx)
        valid_mask = np.isfinite(U_approx)
        
        if np.any(valid_mask):
            error = U_approx[valid_mask] - U_exacta[valid_mask]
            plt.plot(T[valid_mask], error, '-', 
                    color=colors[i], linewidth=1.5, label=f'Error N={N}')
    
    plt.xlabel('Tiempo t')
    plt.ylabel('Error')
    plt.title('Error vs Número de Términos N')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Análisis numérico de errores
    print("\n=== ANÁLISIS DE ERRORES ===")
    for N in N_values:
        try:
            U_approx = [U(t, alpha, delta, K, W, a, X, F, f, phi, N=N) for t in T]
            error_max = np.max(np.abs(np.array(U_approx) - U_exacta))
            error_rms = np.sqrt(np.mean((np.array(U_approx) - U_exacta)**2))
            print(f"N = {N}: Error máximo = {error_max:.6f}, Error RMS = {error_rms:.6f}")
        except Exception as e:
            print(f"N = {N}: Error en cálculo - {e}")
    
    # Tu caso original
    print("\n=== TU CASO ORIGINAL ===")
    alpha_orig = 0.8
    delta_orig = 1.0
    K_orig = 0.5
    W_orig = 0.4
    a_orig = 1.0
    X_orig = 0.5
    F_orig = 1.0

    T_orig = np.linspace(0.1, 10, 100)
    U_orig = [U(t, alpha_orig, delta_orig, K_orig, W_orig, a_orig, X_orig, F_orig, f, phi, N=3) 
              for t in T_orig]

    plt.figure(figsize=(10, 6))
    plt.plot(T_orig, U_orig, 'b-', linewidth=2, label="U(t)")
    plt.xlabel("t")
    plt.ylabel("U(t)")
    plt.title("Solución Analítica U(t) - Tu Caso Original")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()