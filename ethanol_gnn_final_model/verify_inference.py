
import numpy as np
from model import load_model, predict_energy_forces, MODEL_DIR

model, metadata = load_model()

with np.load(MODEL_DIR / "inference_reference.npz") as data:

    R = data["R"]
    E_reference = data["E"]
    F_reference = data["F"]

E_pred, F_pred = predict_energy_forces(
    model, R, metadata
)

E_error = E_pred - E_reference
F_error = F_pred - F_reference

print("===== STANDALONE INFERENCE =====")
print("Selected epoch:", metadata["selected_epoch"])
print("Configurations:", len(R))
print("Energy shape:", E_pred.shape)
print("Force shape:", F_pred.shape)

print("\n===== REPRODUCIBILITY =====")
print("Energy RMSE:", np.sqrt(np.mean(E_error**2)))
print("Force RMSE:", np.sqrt(np.mean(F_error**2)))
print("Maximum energy difference:", np.max(np.abs(E_error)))
print("Maximum force difference:", np.max(np.abs(F_error)))

np.testing.assert_allclose(
    E_pred, E_reference,
    atol=1e-4, rtol=1e-5
)

np.testing.assert_allclose(
    F_pred, F_reference,
    atol=1e-4, rtol=1e-5
)

print("\nStandalone inference verification PASSED.")
