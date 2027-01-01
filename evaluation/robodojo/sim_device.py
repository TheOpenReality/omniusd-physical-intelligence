"""Map one visible device to the RoboDojo client process."""
import os


def simulator_gpu(index):
    # The native tiled camera allocates on cuda:0. Expose only the requested
    # device to the simulator, preserving any scheduler-assigned mask or UUID.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if index < 0:
        raise ValueError("Expected a nonnegative simulation device index")
    if mask is None:
        return str(index)
    visible = mask.split(",")
    if index >= len(visible) or visible[index].strip() in ("", "-1"):
        raise ValueError("Simulator device is outside the visible CUDA devices")
    return visible[index].strip()
