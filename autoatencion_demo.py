import argparse
import numpy as np

def atencion(x, causal=True):
    wq = np.eye(2)
    wk = np.eye(2)
    wv = np.array([[1., 2.], [2., 0.]])
    q, k, v = x @ wq, x @ wk, x @ wv
    productos = q @ k.T
    scores = productos / np.sqrt(k.shape[1])
    if causal:
        futuro = np.triu(np.ones(scores.shape, dtype=bool), k=1)
        scores = np.where(futuro, -np.inf, scores)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    a = exp / exp.sum(axis=1, keepdims=True)
    return q, k, v, productos, scores, a, a @ v

def verificar():
    x = np.array([[1., 0.], [0., 1.], [1., 1.]])
    *_, a, o = atencion(x)
    assert np.allclose(a.sum(axis=1), 1)
    assert np.all(a >= 0) and np.all(np.triu(a, 1) == 0)
    assert np.allclose(o[0], [1, 2])
    p = 1 / (1 + np.exp(-1 / np.sqrt(2)))
    assert np.allclose(o[1], [1 + p, 2 * (1 - p)])
    x[2] = [2, 1]
    assert np.allclose(atencion(x)[-1][:2], o[:2])
    assert not np.allclose(atencion(x)[-1][2], o[2])
    a_libre = atencion(x, causal=False)[-2]
    assert np.allclose(a_libre.sum(axis=1), 1)
    assert a_libre[0, 2] > 0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sin-mascara", action="store_true")
    parser.add_argument("--cambiar-ultimo", action="store_true")
    args = parser.parse_args()
    verificar()
    np.set_printoptions(precision=4, suppress=True)
    x = np.array([[1., 0.], [0., 1.], [1., 1.]])
    if args.cambiar_ultimo:
        x[2] = [2, 1]
    print("Tokens ilustrativos: La | IA | aprende")
    print("Pesos artificiales. No se predice la siguiente palabra.")
    print("Mascara causal:", not args.sin_mascara)
    print("X =\n", x)
    nombres = ["Q", "K", "V", "Q @ K.T", "S (mascara segun opcion)",
               "A (pesos de atencion)", "O = A @ V"]
    for nombre, matriz in zip(nombres, atencion(x, not args.sin_mascara)):
        print(f"\n{nombre} =\n{matriz}")
    print("\nVerificaciones numericas y causales: correctas.")

if __name__ == "__main__":
    main()
