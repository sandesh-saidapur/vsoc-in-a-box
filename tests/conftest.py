import os

# XGBoost and PyTorch each ship an OpenMP runtime on macOS. When both run thread pools in the
# same process, the ONNX export deadlocks (seen in torch.jit trace). Pin OpenMP to one thread
# for the test suite; the training CLIs are not affected.
os.environ.setdefault("OMP_NUM_THREADS", "1")
