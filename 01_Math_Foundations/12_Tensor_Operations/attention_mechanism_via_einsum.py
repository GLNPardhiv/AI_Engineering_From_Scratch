import numpy as np


def softmax(x, axis=None):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

B, H, T, D = 2, 4, 8, 16
E = H * D

X = np.random.randn(B, T, E)
W_q = np.random.randn(E, E) * 0.02

Q = np.einsum("bte,ek->btk", X, W_q)
Q = Q.reshape(B, T, H, D).transpose(0, 2, 1, 3)

scores = np.einsum("bhtd,bhsd->bhts", Q, K) / np.sqrt(D) # type: ignore  # noqa: F821
weights = softmax(scores, axis=-1)
attn_output = np.einsum("bhts,bhsd->bhtd", weights, V) # type: ignore  # noqa: F821

concat = attn_output.transpose(0, 2, 1, 3).reshape(B, T, E)
output = np.einsum("bte,ek->btk", concat, W_o)  # type: ignore  # noqa: F821


# Group 1: The Input Data (Changes with every sentence)
# These variables hold the actual text information you are trying to process. They change every time you feed a new sentence into the AI.
# • X: This is your input text. It comes from converting raw words (like "The bank of the river") into lists of numbers using a lookup dictionary (called an embedding layer).

# Group 2: The Weights / The AI's Brain (Learned through training)
# These are the fixed grids of numbers that make up the AI's "knowledge." They are created when the model is built, initialized with random numbers, and then fine-tuned over months of training.
# • W_q (Query Weights): Used to transform X into Questions (Q).
# • W_k (Key Weights): Used to transform X into Barcodes/Labels (K).
# • W_v (Value Weights): Used to transform X into Content/Meanings (V).
# • W_o (Output Weights): Used at the very end to blend the attention heads together.

# Group 3: The Intermediate Tensors (Calculated on the fly)
# These variables are just temporary calculations. They are created by combining Group 1 (Data) and Group 2 (Weights) using the math operations inside your script.
# • Q (Queries): Calculated by multiplying your text X by the query weights W_q. (Q = X @ W_q)
# • K (Keys): Calculated by multiplying your text X by the key weights W_k. (K = X @ W_k)
# • V (Values): Calculated by multiplying your text X by the value weights W_v. (V = X @ W_v)
# • scores: Calculated by matching your questions Q against your barcodes K.
# • weights: Calculated by turning those raw scores into clean percentages using softmax.
# • attn_output: Calculated by using those percentages to pull data out of the content box V.
# • concat: Calculated by gluing the attn_output head pieces back together.
# • output: Calculated by running concat through the final W_o brain filter.
