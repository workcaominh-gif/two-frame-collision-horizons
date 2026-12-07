"""Load a Core ML package and run blank inputs through it (macOS, pip install coremltools pillow).
  python scripts/check_coreml.py path/to/model.mlpackage
Prints the inputs, outputs and the output values for all-zero inputs; it checks that the package loads and runs, not accuracy."""
import sys
import numpy as np
import coremltools as ct
from PIL import Image

m = ct.models.MLModel(sys.argv[1]); spec = m.get_spec(); feed = {}
for i in spec.description.input:
    kind = i.type.WhichOneof("Type")
    if kind == "imageType":
        mode = "L" if i.type.imageType.colorSpace == ct.proto.FeatureTypes_pb2.ImageFeatureType.GRAYSCALE else "RGB"
        feed[i.name] = Image.new(mode, (i.type.imageType.width, i.type.imageType.height))
        print("input", i.name, "image", mode, i.type.imageType.width, "x", i.type.imageType.height)
    else:
        shape = list(i.type.multiArrayType.shape); feed[i.name] = np.zeros(shape, np.float32); print("input", i.name, "array", shape)
out = m.predict(feed)
for k, v in out.items():
    v = np.asarray(v); print("output", k, v.shape, "first values", v.reshape(-1)[:4].round(4))
print("core ml load + predict OK")
