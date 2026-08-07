import numpy as np

SEQUENCE_LENGTH = 24


def create_sequences(data, sequence_length=SEQUENCE_LENGTH):
    """
    Convert tabular data into sequences for CNN-BiLSTM.
    """

    sequences = []

    for i in range(len(data) - sequence_length + 1):
        sequences.append(
            data[i:i + sequence_length]
        )

    return np.array(sequences)