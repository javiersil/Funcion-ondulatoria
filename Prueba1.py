# ESTE CÓDIGO DEBERÍA FUNCIONAR EN PYTHON 3.10
import numpy as np
from scipy.special import mittag_leffler  # ¡Esta función SÍ existe!
from scipy.integrate import quad
from scipy.misc import derivative  # ¡Y esta también!
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. Función generalizada de Mittag-Leffler E_{mu,nu}^{(k)}(z)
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
# 2. Heaviside
# ---------------------------------------------------------------------
def H(x):
    return 1.0 if x >= 0 else 0.0

# ---------------------------------------------------------------------
# 3. Función integral del primer sumando
# ---------------------------------------------------------------------
def integral_term(n, t, delta, alpha, K, F, f):
    tau_max = t - n*delta
    if tau_max <= 0:
        return 0.0

    integrand = lambda tau: f(t - n*delta - tau) * \
        tau**((n+1)*alpha - 1) * \
        E_general(alpha/2, (n+1)*alpha, n+1, -2*K * tau**(alpha/2))

    result, _ = quad(integrand, 0, tau_max)
    return F * result

# ---------------------------------------------------------------------
# 4. Solución completa U(t)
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

        result, _ = quad(integrand_tau, -delta, 0)
        total += coef * result

    return total

# ---------------------------------------------------------------------
# 5. Funciones f(t) y φ(t) de ejemplo
# ---------------------------------------------------------------------
def f(t):
    return np.sin(t)

def phi(t):
    return 1 + t

# ---------------------------------------------------------------------
# 6. Graficar U(t) - CON VERIFICACIÓN DEL OSCILADOR ARMÓNICO
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # PRUEBA 1: Oscilador armónico (α=2, K=0)
    print("=== PRUEBA: Oscilador Armónico (α=2, K=0) ===")
    
    alpha = 2.0    # Derivadas ordinarias
    delta = 0.1
    K = 0.0        # Sin amortiguamiento  
    W = 1.0        # Frecuencia
    a = 1.0        # u(0) = 1
    X = 0.0        # u'(0) = 0
    F = 0.0        # Sin fuerza externa

    T = np.linspace(0, 4*np.pi, 200)
    
    # Solución exacta del oscilador armónico
    U_exacta = a * np.cos(W * T)
    
    # Tu solución U(t)
    U_vals = [U(t, alpha, delta, K, W, a, X, F, f, phi, N=4) for t in T]
    
    # Calcular error
    error = np.max(np.abs(U_vals - U_exacta))
    print(f"Error máximo con α=2: {error:.6f}")
    
    # Graficar comparación
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(T, U_exacta, 'k-', linewidth=3, label='Oscilador Armónico Exacto: cos(t)')
    plt.plot(T, U_vals, 'r--', linewidth=2, label='Tu Solución U(t)')
    plt.ylabel('U(t)')
    plt.title('COMPARACIÓN: Tu Solución vs Oscilador Armónico Exacto (α=2, K=0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(T, U_vals - U_exacta, 'g-', linewidth=2)
    plt.xlabel('Tiempo t')
    plt.ylabel('Error')
    plt.title(f'ERROR: Máximo = {error:.6f}')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # PRUEBA 2: Tu caso original
    print("\n=== PRUEBA: Tu Caso Original ===")
    alpha = 0.8
    delta = 1.0
    K = 0.5
    W = 0.4
    a = 1.0
    X = 0.5
    F = 1.0

    T_original = np.linspace(0, 10, 200)
    U_original = [U(t, alpha, delta, K, W, a, X, F, f, phi, N=4) for t in T_original]

    plt.figure(figsize=(10, 6))
    plt.plot(T_original, U_original, 'b-', linewidth=2, label="U(t)")
    plt.xlabel("t")
    plt.ylabel("U(t)")
    plt.title("Solución Analítica U(t) - Tu Caso Original")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()