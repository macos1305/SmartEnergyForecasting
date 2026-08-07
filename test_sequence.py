import numpy as np
from utils.sequence import create_sequences

dummy = np.random.rand(100, 68)

X = create_sequences(dummy)

print(X.shape)