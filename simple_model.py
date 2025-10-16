from models.modeling import VisionTransformer, CONFIGS
import torch
from torchviz import make_dot

# Load the base configuration for ViT-B_16
config = CONFIGS["ViT-B_16"]

# Modify the number of Transformer blocks to 1
config.transformer["num_layers"] = 2

# Create the Vision Transformer model with the modified configuration
model = VisionTransformer(config, num_classes=1000, zero_head=False, img_size=224, vis=True)

# Print the model to verify the structure
print(model)


# Generate a dummy input tensor
dummy_input = torch.randn(1, 3, 224, 224)

# Forward pass through the model to get the output
logits, _ = model(dummy_input)

# Visualize the model
# dot = make_dot(logits, params=dict(model.named_parameters()))
# dot.format = 'png'  # Save as PNG
# dot.render("model_visualization")  # Save the visualization as 'model_visualization.png'

# print("Model visualization saved as 'model_visualization.png'")

# Export the model to ONNX format
onnx_file_path = "vit_model_simple_17_2.onnx"
torch.onnx.export(
    model,                          # The model to export
    dummy_input,                    # The input tensor
    onnx_file_path,                 # The file path to save the ONNX model
    export_params=True,             # Store the trained parameter weights inside the model file
    opset_version=17,               # The ONNX version to export to
    do_constant_folding=True,       # Optimize the model by folding constant nodes
    input_names=["input"],          # The model's input names
    output_names=["output"],        # The model's output names
    dynamic_axes={                  # Allow for dynamic axes (e.g., batch size)
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

print(f"Model has been saved in ONNX format at '{onnx_file_path}'")




