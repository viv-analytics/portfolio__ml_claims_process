"""Out-of-fold predictions of the neural challenger: python -m claims.run_challenger"""

import numpy as np

from claims.challenger import cross_predict
from claims.data import build_policies, clean, load_tables
from claims.plots import RESULTS

if __name__ == "__main__":
    np.save(RESULTS / "cann_predictions.npy", cross_predict(clean(build_policies(*load_tables()))).astype("float32"))
