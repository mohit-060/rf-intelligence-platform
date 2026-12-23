
"""
RF Intelligence Platform
CNN Architecture Verification
"""

import torch

from src.machine_learning.cnn_model import (
    RFModulationCNN,
    count_parameters,
)


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - CNN ARCHITECTURE TEST")
    print("======================================\n")

    # Use CPU.
    device = torch.device("cpu")

    # Create CNN.
    model = RFModulationCNN(
        num_classes=4
    ).to(device)

    model.train()

    print("1. CNN model creation: PASS")

    # Generate a test batch.
    dummy_input = torch.randn(
        8,
        2,
        256,
        device=device
    )

    print("2. Input tensor shape:", tuple(dummy_input.shape))

    # Run forward propagation.
    output = model(dummy_input)

    print("3. Output tensor shape:", tuple(output.shape))

    assert output.shape == (8, 4), (
        "Unexpected CNN output dimensions."
    )

    assert torch.isfinite(output).all(), (
        "CNN output contains invalid values."
    )

    print("4. Forward propagation: PASS")

    # Calculate classification loss.
    labels = torch.randint(
        low=0,
        high=4,
        size=(8,),
        device=device
    )

    criterion = torch.nn.CrossEntropyLoss()

    loss = criterion(
        output,
        labels
    )

    assert torch.isfinite(loss), (
        "CNN loss is not finite."
    )

    print("5. Loss calculation: PASS")

    # Test backpropagation.
    model.zero_grad()

    loss.backward()

    gradient_exists = any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert gradient_exists, (
        "CNN gradients were not calculated."
    )

    print("6. Backpropagation: PASS")

    print(
        "7. Trainable parameters:",
        count_parameters(model)
    )

    print("\nDEVICE:", device)

    print("\n======================================")
    print(" ALL CNN ARCHITECTURE TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
