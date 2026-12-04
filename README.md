# Autoatención causal en Transformers

Demostración didáctica de una cabeza de autoatención causal usando solo
operaciones matriciales con NumPy. Proyecto de investigación de
Álgebra Matricial.

Autor: Carlos Antonio Batista Rodriguez (inFAMOUSK1)

## Qué hace

Con tres tokens ilustrativos (La, IA, aprende) calcula paso a paso:
Q, K, V, el producto Q·Kᵀ, el escalamiento, la máscara causal,
softmax por filas y la salida O = A·V. Los valores son artificiales;
no es un modelo entrenado y no predice texto.

## Cómo ejecutarlo

    python -m pip install -r requirements.txt
    python autoatencion_demo.py

Experimentos:

    python autoatencion_demo.py --cambiar-ultimo
    python autoatencion_demo.py --sin-mascara

## Video explicativo

[Pega aquí el enlace de YouTube]
